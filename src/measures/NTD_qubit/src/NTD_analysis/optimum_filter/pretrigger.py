"""Pre-trigger: find candidate pulses in the raw stream.

It is deliberately simple and loose. Its only jobs are to say WHERE the pulses are, so that
  * the noise layout can avoid them, and
  * the peak layout can cut them out to build the template.
The amplitudes that matter come later, from the optimum filter.

Method, per chunk of the stream:
  1. local baseline: median of short blocks, interpolated (follows the slow drift, ignores the pulses);
  2. residual = signal - baseline, so one threshold works everywhere;
  3. peaks above k * sigma (height and prominence), at least `distance_s` apart;
  4. peak_widths on the residual gives each pulse's width and its left/right edges;
  5. the same search on -residual counts false alarms (pulses go up, so anything found going down is noise).

The stream is processed in chunks (default 5 minutes) so memory stays bounded whatever the length of the file.
Each chunk is read with some extra samples on both sides (padding) so that a pulse on a chunk boundary is seen whole;
only the peaks inside the chunk itself are kept, so nothing is counted twice.

The chunks are independent, so `n_workers` of them are processed at the same time, in threads. Threads (not
processes) because the heavy calls (median, find_peaks, peak_widths) are compiled code that releases Python's lock, so
they really run in parallel, and all threads share the same memory-mapped file: nothing is copied between them.
Measured on a 4-performance-core Mac: 1 h of data in 1.8 s with 1 worker, 0.6 s with 4. Memory grows with n_workers
(each worker holds one chunk).
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, overload

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, peak_widths

from .parallel import n_threads, thread_map
from .recording import Recording, Segment, SegmentLike, as_segment
from .report import Step, log


WHO = "PreTrigger"


def local_baseline(x: np.ndarray, rate: float, window_s: float = 0.5) -> np.ndarray:
    """Median of each window_s block, interpolated between block centres: follows the drift, ignores pulses.

    The median of a block is not moved by a pulse much shorter than the block, which is why this works.
    window_s should be long compared with a pulse and short compared with the drift.
    """
    w = int(window_s * rate)                          # samples per block
    n = len(x) // w                                   # whole blocks only; the last partial block uses the flat end
    if n < 2:
        return np.full(len(x), np.median(x))
    med = np.median(x[:n * w].reshape(n, w), axis=1)  # one median per block
    centres = (np.arange(n) + 0.5) * w                # the middle sample of each block
    return np.interp(np.arange(len(x)), centres, med) # a line through the medians, one value per sample


def local_sigma(r: np.ndarray, rate: float, window_s: float, method: str = "std",
                block_s: Optional[float] = 0.5) -> np.ndarray:
    """Noise sigma that follows the noise in time, one value per sample of r (the baseline-subtracted signal).
    During a noisy burst the threshold k * sigma rises with the noise instead of letting the burst trigger.

    block_s (default 0.5 s): sigma of short blocks of block_s, then the RUNNING MEDIAN of those block sigmas over
        window_s (e.g. 5 s = 11 blocks), interpolated between block centres. A pulse raises the sigma of only its
        own short block, which the median ignores: no pulse raises its own threshold. A burst lasts many blocks, so
        it survives the median and the threshold rises over it.
    block_s=None: the sigma of blocks of window_s, interpolated (simpler; a pulse raises its own block's sigma,
        by ~x1.6 for a large pulse in 5 s blocks, x4 in 0.5 s blocks).

    method "std": the std of each block: counts the spikes of a burst. "mad": 1.4826 * MAD: only sees the CORE of
    the noise, too small for spiky, heavy-tailed noise (many more noise triggers)."""
    def block_sigma(b: np.ndarray) -> np.ndarray:
        if method == "std":
            return b.std(axis=1)
        return 1.4826 * np.median(np.abs(b - np.median(b, axis=1, keepdims=True)), axis=1)

    w = max(1, int((block_s or window_s) * rate))
    n = len(r) // w
    if n < 2:
        return np.full(len(r), float(block_sigma(r[None, :])[0]))
    sig = block_sigma(r[:n * w].reshape(n, w))
    if block_s:                                                     # running median over window_s
        m = max(1, int(round(window_s / block_s)))
        sig = median_filter(sig, size=m + (m % 2 == 0), mode="nearest")
    return np.interp(np.arange(len(r)), (np.arange(n) + 0.5) * w, sig)


@dataclass
class Events:
    """What the pre-trigger found. All positions are sample indices in the Segment; heights are in codes."""
    peaks: np.ndarray            # sample of the maximum of each pulse
    heights: np.ndarray          # height above the local baseline [codes]
    widths: np.ndarray           # width at rel_height of the prominence [samples]
    left: np.ndarray             # left edge at that height [samples, fractional]
    right: np.ndarray            # right edge at that height [samples, fractional]
    sigma: np.ndarray            # noise sigma at the pulse [codes]: of its chunk, or local (sigma_window_s)
    rate: float
    n_false: int = 0             # false alarms counted on the mirrored signal
    params: Dict[str, Any] = field(default_factory=dict)
    false_peaks: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))   # mirror triggers [sample]
    false_heights: np.ndarray = field(default_factory=lambda: np.zeros(0))   # their depth BELOW the baseline [codes]
    chunks: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))     # one row per chunk: start, stop, sigma
                                                                             # (sigma of the whole chunk)

    def __len__(self) -> int:
        return len(self.peaks)

    @property
    def times_s(self) -> np.ndarray:
        return self.peaks / self.rate

    def select(self, mask: np.ndarray) -> Events:
        """A new Events with only the pulses where mask is True (e.g. events.select(events.heights > 1000))."""
        m = np.asarray(mask)
        return Events(self.peaks[m], self.heights[m], self.widths[m], self.left[m], self.right[m], self.sigma[m],
                      self.rate, self.n_false, dict(self.params), self.false_peaks, self.false_heights, self.chunks)

    @classmethod
    def join(cls, events: Sequence[Events], n_samples: Sequence[int]) -> Events:
        """The events of several consecutive segments as one Events, for histograms and statistics.
        n_samples: the length of each segment (e.g. [seg.n_samples for seg in segs]); positions are shifted so they
        count from the start of the first segment. The result has no single segment to view() on."""
        if not events:
            raise ValueError("nothing to join")
        off = np.r_[0, np.cumsum(np.asarray(n_samples, dtype=np.int64))[:-1]]
        cat = lambda k, shift: np.concatenate([np.asarray(getattr(e, k)) + (o if shift else 0)
                                               for e, o in zip(events, off)])
        chunks = np.concatenate([np.asarray(e.chunks) + np.array([o, o, 0]) for e, o in zip(events, off)]) \
            if all(len(e.chunks) for e in events) else np.zeros((0, 3))
        params = dict(events[0].params, joined=len(events))
        return cls(cat("peaks", True).astype(np.int64), cat("heights", False), cat("widths", False),
                   cat("left", True), cat("right", True), cat("sigma", False), events[0].rate,
                   sum(e.n_false for e in events), params, cat("false_peaks", True).astype(np.int64),
                   cat("false_heights", False), chunks)

    # ------------------------------------------------------------------------------------------- what it saw
    def view(self, rec: SegmentLike, start: int, n: int) -> Dict[str, np.ndarray]:
        """What the pre-trigger saw on samples [start, start + n): the raw codes, the local baseline it used, and
        its thresholds (baseline +- k * sigma: of the chunk, or the local sigma if sigma_window_s was set). Recomputed exactly as in the search: each chunk's
        baseline is rebuilt from the same samples (chunk + padding), so it is the SAME curve, not an approximation.
        Returns {"sample", "raw", "baseline", "threshold", "mirror"} (codes; NaN outside the searched range)."""
        rec = as_segment(rec)
        if not len(self.chunks):
            raise ValueError("these events carry no chunk information (made by an older version): run the "
                             "pre-trigger again")
        k, window_s = float(self.params["k"]), float(self.params["window_s"])
        pad = int(self.params.get("pad", rec.s2n(max(2 * window_s, 2 * self.params["distance_s"], 1.0))))
        stop = min(rec.n_samples, start + n)
        out = {key: np.full(stop - start, np.nan) for key in ("baseline", "threshold", "mirror")}
        out["sample"] = np.arange(start, stop)
        out["raw"] = rec.window(start, stop - start)
        for c0, c1, sigma in self.chunks:
            c0, c1 = int(c0), int(c1)
            a, b = max(start, c0), min(stop, c1)
            if a >= b:
                continue
            lo, hi = max(0, c0 - pad), min(rec.n_samples, c1 + pad)
            x = rec.window(lo, hi - lo)
            full = local_baseline(x, rec.rate, window_s)
            sw = self.params.get("sigma_window_s")
            sig = (local_sigma(x - full, rec.rate, float(sw), str(self.params.get("sigma", "std")),
                               self.params.get("sigma_block_s"))[a - lo:b - lo] if sw else sigma)
            base = full[a - lo:b - lo]
            out["baseline"][a - start:b - start] = base
            out["threshold"][a - start:b - start] = base + k * sig
            out["mirror"][a - start:b - start] = base - k * sig
        return out

    # ------------------------------------------------------------------------------------------- files
    def save(self, path: Union[str, Path], csv_copy: bool = False) -> Path:
        """Write the events to `path` (.npz): everything needed to load them back, and the only pre-trigger result
        worth storing (the noise layout and the pulse windows are rebuilt from it). csv_copy=True also writes a .csv
        next to it, one row per event, to read in another program. Returns the .npz path."""
        path = Path(path).with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, peaks=self.peaks, heights=self.heights, widths=self.widths, left=self.left, right=self.right,
                 sigma=self.sigma, rate=self.rate, n_false=self.n_false, params=json.dumps(self.params),
                 false_peaks=self.false_peaks, false_heights=self.false_heights, chunks=self.chunks)
        if csv_copy:
            ms = 1e3 / self.rate
            with open(path.with_suffix(".csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["peak_sample", "time_s", "height_codes", "width_ms", "left_sample", "right_sample",
                            "sigma_codes"])
                for i in range(len(self)):
                    w.writerow([int(self.peaks[i]), f"{self.peaks[i] / self.rate:.6f}", f"{self.heights[i]:.2f}",
                                f"{self.widths[i] * ms:.4f}", f"{self.left[i]:.2f}", f"{self.right[i]:.2f}",
                                f"{self.sigma[i]:.3f}"])
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> Events:
        """Events saved with save() (also reads the events.npz written by `optimum_filter build`)."""
        d = np.load(Path(path).with_suffix(".npz"))
        params = json.loads(str(d["params"])) if "params" in d else {}
        extra = {k: d[k] for k in ("false_peaks", "false_heights", "chunks") if k in d}      # older files lack them
        return cls(d["peaks"].astype(np.int64), d["heights"], d["widths"], d["left"], d["right"], d["sigma"],
                   float(d["rate"]), int(d["n_false"]) if "n_false" in d else 0, params, **extra)

    def report(self, verbose: bool = True) -> None:
        ms = 1e3 / self.rate
        log(WHO, f"---------- {len(self)} events ----------", verbose)
        if len(self) == 0:
            return
        log(WHO, f"  height above baseline: median {np.median(self.heights):,.0f} codes, "
                 f"range {self.heights.min():,.0f}..{self.heights.max():,.0f}", verbose)
        log(WHO, f"  width: median {np.median(self.widths) * ms:.2f} ms "
                 f"(range {self.widths.min() * ms:.2f}..{self.widths.max() * ms:.2f} ms)", verbose)
        log(WHO, f"  noise sigma: median {np.median(self.sigma):.1f} codes; threshold k = {self.params.get('k')}", verbose)
        log(WHO, f"  false alarms expected (mirror test): {self.n_false}  "
                 f"({100 * self.n_false / max(len(self), 1):.0f}% of the events)", verbose)
        if self.n_false > 0.5 * len(self):
            log(WHO, "  WARNING: many downward excursions as large as the pulses. The signal is not symmetric "
                     "(negative glitches or steps), so the mirror count is NOT a pure noise estimate here.", verbose)


class SegmentEvents(List[Events]):
    """The Events of several segments of one Recording: a list (one Events per segment, positions in samples of
    THAT segment) that also knows which segments they are. PreTrigger.run(rec) returns it, and everything that
    works on a whole recording takes it as it is (fit_segments, PeakLayout.from_segments, NoiseLayout.of_recording,
    OptimumFilter.apply, plot_heights): no need to say again which segments.

        events = pretrigger.run(rec)          # all the segments; pretrigger.run(rec, segments=[0, 1]) for some
        events[3]                             # the Events of the 4th segment in the list
        events.of(7)                          # the Events of segment 7
        events.segments                       # [0, 1, ..., 23]
    """

    def __init__(self, events: Sequence[Events], segments: Sequence[int]):
        super().__init__(events)
        if len(segments) != len(events):
            raise ValueError(f"{len(events)} Events for {len(segments)} segments")
        self.segments: List[int] = [int(i) for i in segments]

    def of(self, segment: int) -> Events:
        """The Events of segment number `segment`."""
        return self[self.segments.index(int(segment))]

    @property
    def n_events(self) -> int:
        return sum(len(e) for e in self)

    def largest(self, n: int = 10) -> List[Tuple[int, int]]:
        """The n highest events of all the segments: [(segment, peak sample), ...], highest first."""
        rows = [(float(h), s, int(p)) for s, e in zip(self.segments, self) for h, p in zip(e.heights, e.peaks)]
        rows.sort(key=lambda r: -r[0])
        return [(s, p) for _, s, p in rows[:n]]

    def save(self, path: Union[str, Path]) -> Path:
        """All the segments' events in ONE file (.npz): each Events as Events.save stores it, its arrays prefixed by
        its segment ("s7_peaks", ...), and the list of segments. Load it back with SegmentEvents.load(path)."""
        path = Path(path).with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: Dict[str, Any] = {"segments": np.array(self.segments, dtype=np.int64)}
        for s, e in zip(self.segments, self):
            for k in ("peaks", "heights", "widths", "left", "right", "sigma", "false_peaks", "false_heights", "chunks"):
                arrays[f"s{s}_{k}"] = getattr(e, k)
            arrays[f"s{s}_rate"], arrays[f"s{s}_n_false"] = e.rate, e.n_false
            arrays[f"s{s}_params"] = json.dumps(e.params)
        np.savez(path, **arrays)
        print(f"[{WHO}] saved {path.name}: {self.n_events} events of {len(self)} segments")
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> SegmentEvents:
        """The events written by SegmentEvents.save."""
        d = np.load(Path(path).with_suffix(".npz"))
        segs = [int(s) for s in d["segments"]]
        out = []
        for s in segs:
            g = lambda k: d[f"s{s}_{k}"]
            out.append(Events(g("peaks").astype(np.int64), g("heights"), g("widths"), g("left"), g("right"),
                              g("sigma"), float(g("rate")), int(g("n_false")), json.loads(str(g("params"))),
                              g("false_peaks").astype(np.int64), g("false_heights"), g("chunks")))
        ev = cls(out, segs)
        print(f"[{WHO}] loaded {Path(path).name}: {ev.n_events} events of {len(ev)} segments")
        return ev

    def report(self) -> None:
        print(f"[{WHO}] {self.n_events} events in {len(self)} segments; per segment: "
              + ", ".join(f"{s}: {len(e)}" for s, e in zip(self.segments, self)))

    def __repr__(self) -> str:
        return f"SegmentEvents({self.n_events} events in segments {self.segments})"


def segments_of(rec: Recording, events: Sequence[Events], segments: Optional[Sequence[int]] = None) -> List[int]:
    """Which segments `events` belong to: `segments` if given, else the ones a SegmentEvents carries, else the
    first len(events) segments of the recording."""
    if segments is not None:
        out = [int(i) for i in segments]
    elif isinstance(events, SegmentEvents):
        out = list(events.segments)
    else:
        out = list(rec.segments)[:len(events)]
    if len(out) != len(events):
        raise ValueError(f"{len(events)} Events for {len(out)} segments: one Events per segment")
    return out


def _by_distance(peaks: np.ndarray, heights: np.ndarray, distance: int) -> np.ndarray:
    """Which peaks to keep so that none is closer than `distance` samples to a higher kept one (scipy find_peaks'
    distance rule, applied after other cuts). peaks sorted."""
    keep = np.ones(len(peaks), dtype=bool)
    if distance <= 1:
        return keep
    for i in np.argsort(-heights, kind="stable"):
        if keep[i]:
            j0, j1 = np.searchsorted(peaks, [peaks[i] - distance + 1, peaks[i] + distance])
            keep[j0:j1] = False
            keep[i] = True
    return keep


class PreTrigger:
    """Find pulses in a Segment (or a Recording with one segment).

    k           threshold in units of the noise sigma (used for both height and prominence)
    distance_s  minimum time between two triggers [s]; of two closer pulses only the larger is kept
    window_s    block length of the local baseline [s]
    rel_height  where peak_widths measures the width, as a fraction of the prominence below the top
    sigma       "std" (simple) or "mad" (robust: the pulses do not inflate it)
    chunk_s     length of the chunks the stream is processed in [s]; sets the memory used
    sigma_window_s  LOCAL sigma over this span (default 5 s), so the threshold k * sigma follows the noise: it
                rises during noisy bursts instead of letting them trigger. None: one sigma per chunk (of the whole
                chunk), the older behaviour.
    sigma_block_s   with sigma_window_s: sigma (std or mad, as `sigma`) of short blocks of this length, then the
                running median over sigma_window_s (see local_sigma): pulses do not raise their own threshold.
                None: the sigma of sigma_window_s blocks directly.
    max_width_ms    drop triggers wider than this (width at rel_height of the prominence) [ms], default 15. NTD pulses rise in
                ~1 ms and are ~7 ms wide; slow symmetric humps of noise are 20-60 ms wide. None: no cut. The same
                cut is applied to the mirror triggers, so the false-alarm estimate stays comparable.
    n_workers   chunks processed in parallel (threads); None = all the CPU cores. Memory ~ n_workers * one chunk
    """

    def __init__(self, k: float = 5, distance_s: float = 0.2, window_s: float = 0.5, rel_height: float = 1 / np.sqrt(2), sigma: str = "std", chunk_s: float = 100, n_workers: Optional[int] = 4, sigma_window_s: Optional[float] = 5.0, sigma_block_s: Optional[float] = 0.5, max_width_ms: Optional[float] = 15.0, verbose: bool = True) -> None:
        if sigma not in ("std", "mad"):
            raise ValueError("sigma must be 'std' or 'mad'")
        self.k, self.distance_s, self.window_s = k, distance_s, window_s
        self.rel_height, self.sigma_method, self.chunk_s = rel_height, sigma, chunk_s
        self.sigma_window_s, self.sigma_block_s = sigma_window_s, sigma_block_s
        self.max_width_ms = max_width_ms
        self.n_workers = n_threads(n_workers)
        self.verbose = verbose

    def _sigma(self, r: np.ndarray) -> float:
        if self.sigma_method == "mad":
            return 1.4826 * float(np.median(np.abs(r - np.median(r))))
        return float(r.std())

    def _chunk(self, rec: Segment, c0: int, c1: int, pad: int, distance: int) -> Tuple[Dict[str, np.ndarray], float]:
        """Search one chunk [c0, c1) (read with `pad` extra samples on each side). Returns its events and mirror
        triggers (false_peaks, false_heights) and its sigma. Runs in a worker thread: it only reads `rec`."""
        lo, hi = self._bounds_read(rec, c0, c1, pad)
        x = rec.window(lo, hi - lo)                                       # codes, float64
        r = x - local_baseline(x, rec.rate, self.window_s)
        del x
        sigma = self._sigma(r)                                            # of the whole chunk (kept in Events.chunks)
        sig = (local_sigma(r, rec.rate, self.sigma_window_s, self.sigma_method, self.sigma_block_s) if self.sigma_window_s    # per sample, or one value
               else np.full(len(r), sigma))
        ks = self.k * sig
        del sig                                                           # ~7 chunk-size float64 arrays at the peak
        max_w = None if self.max_width_ms is None else self.max_width_ms * 1e-3 * rec.rate

        def search(y: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
            """peaks of y above k sigma, the width cut BEFORE the minimum distance: a wide hump must not hide a
            real pulse next to it by winning the distance contest and then failing the width cut"""
            p, _ = find_peaks(y, height=ks, prominence=ks)
            wd = peak_widths(y, p, rel_height=self.rel_height) if len(p) else (np.zeros(0),) * 4
            if max_w is not None and len(p):                              # shape cut: slow humps are not pulses
                wide = wd[0] > max_w
                ok = ~wide                                                # and the noise riding on a hump is the hump
                for a, b in zip(wd[2][wide], wd[3][wide]):
                    ok &= (p < a) | (p > b)
                p, wd = p[ok], tuple(a[ok] for a in wd)
            ok = _by_distance(p, y[p], distance)
            p, wd = p[ok], tuple(a[ok] for a in wd)
            own = (p + lo >= c0) & (p + lo < c1)                          # keep only this chunk's own peaks
            return p[own], tuple(a[own] for a in wd)

        pk, (w, _, left, right) = search(r)
        found = dict(peaks=pk + lo, heights=r[pk], widths=w, left=left + lo, right=right + lo,
                     sigma=ks[pk] / self.k)

        neg, _ = search(-r)                                               # mirror: pure noise triggers, same cuts
        found["false_peaks"], found["false_heights"] = neg + lo, -r[neg]
        return found, sigma

    @overload
    def run(self, rec: Segment, start_s: float = 0, stop_s: Optional[float] = None,
            segments: Optional[Sequence[int]] = None, report: bool = True) -> Events: ...

    @overload
    def run(self, rec: Recording, start_s: float = 0, stop_s: Optional[float] = None,
            segments: Optional[Sequence[int]] = None, report: bool = True) -> SegmentEvents: ...

    def run(self, rec: SegmentLike, start_s: float = 0, stop_s: Optional[float] = None,
            segments: Optional[Sequence[int]] = None, report: bool = True) -> Union[Events, SegmentEvents]:
        """Search between start_s and stop_s of each segment (default: all of it).
        rec: a Segment -> its Events;
             a Recording -> a SegmentEvents: one Events per segment (`segments`: which ones, default all), each
             searched on its own (a file boundary is not continuous).
        report: print the summary at the end (events per segment) even with verbose=False (verbose is for the
        step-by-step messages of the search)."""
        if isinstance(rec, Recording):
            idx = list(rec.segments) if segments is None else [int(i) for i in segments]
            out = SegmentEvents([self._run_one(rec.segment(i), start_s, stop_s) for i in idx], idx)
            if report:
                out.report()
            return out
        return self._run_one(rec, start_s, stop_s)

    @staticmethod
    def _bounds_read(rec: Segment, c0: int, c1: int, pad: int) -> Tuple[int, int]:
        """The samples read for chunk [c0, c1): the chunk with `pad` on each side, inside the segment."""
        return max(0, c0 - pad), min(rec.n_samples, c1 + pad)

    def _plan(self, rec: Segment, start_s: float, stop_s: Optional[float]) -> Tuple[List[Tuple[int, int]], int, int]:
        """The chunks [(c0, c1), ...] of the search, the padding and the minimum distance, in samples."""
        start = rec.s2n(start_s)
        stop = rec.n_samples if stop_s is None else min(rec.n_samples, rec.s2n(stop_s))
        chunk = rec.s2n(self.chunk_s)
        pad = rec.s2n(max(2 * self.window_s, 2 * self.distance_s, 1.0))     # context read on each side of a chunk
        distance = max(1, rec.s2n(self.distance_s))
        return [(c0, min(c0 + chunk, stop)) for c0 in range(start, stop, chunk)], pad, distance

    def _run_one(self, rec: Segment, start_s: float, stop_s: Optional[float]) -> Events:
        rate = rec.rate
        bounds, pad, distance = self._plan(rec, start_s, stop_s)
        start, stop = (bounds[0][0], bounds[-1][1]) if bounds else (0, 0)
        chunk = rec.s2n(self.chunk_s)
        workers = min(self.n_workers, len(bounds))

        log(WHO, f"{rec.name}: searching {(stop - start) / rate / 60:.1f} min in {len(bounds)} chunks of "
                 f"{self.chunk_s:g} s on {workers} thread(s) (k = {self.k}, sigma = {self.sigma_method}, "
                 f"baseline blocks {self.window_s:g} s, min distance {self.distance_s:g} s)", self.verbose)
        log(WHO, f"  each chunk needs ~{(chunk + 2 * pad) * 8 * 7 / 1e6:.0f} MB at its peak (float64 signal, "
                 f"baseline, residual, sigma, peak search; measured); {workers} at a time", self.verbose)

        with Step(WHO, "pre-trigger over the whole range", self.verbose):
            results = thread_map(lambda b: self._chunk(rec, b[0], b[1], pad, distance), bounds, workers)
        return self._events(rec, bounds, results, pad)

    def _events(self, rec: Segment, bounds: Sequence[Tuple[int, int]],
                results: Sequence[Tuple[Dict[str, np.ndarray], float]], pad: int) -> Events:
        """The Events of a segment from the results of its chunks."""
        rate = rec.rate
        keys = ("peaks", "heights", "widths", "left", "right", "sigma", "false_peaks", "false_heights")
        cat = {k: np.concatenate([f[k] for f, _ in results]) if results else np.zeros(0) for k in keys}
        chunks = np.array([(c0, c1, sg) for (c0, c1), (_, sg) in zip(bounds, results)], dtype=np.float64).reshape(-1, 3)
        events = Events(cat["peaks"].astype(np.int64), cat["heights"], cat["widths"], cat["left"], cat["right"],
                        cat["sigma"], rate, len(cat["false_peaks"]),
                        dict(k=self.k, distance_s=self.distance_s, window_s=self.window_s,
                             rel_height=self.rel_height, sigma=self.sigma_method, chunk_s=self.chunk_s, pad=pad,
                             sigma_window_s=self.sigma_window_s, sigma_block_s=self.sigma_block_s,
                             max_width_ms=self.max_width_ms),
                        cat["false_peaks"].astype(np.int64), cat["false_heights"], chunks)
        events.report(self.verbose)
        return events
