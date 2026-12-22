"""The data: a Recording (the whole measurement) made of Segments (one continuous stretch each, e.g. one file).

    rec = Recording("configs/manel_source.jsonc")       # all the files of a config (or a Config object)
    rec = Recording(codes, rate, volts_per_code)        # one array you already have -> one segment
    rec = Recording([codes0, codes1], rate, vpc)        # several arrays -> several segments
    rec = Recording(raw_bytes, rate, vpc, datatype="<u4")   # bytes as read from the instrument -> one segment

    rec.segments          {0: Segment, 1: Segment, ...}   keys = index in recording.files (= analysis.segments)
    seg = rec.segment(0)  one Segment (also rec[0]); `for seg in rec:` goes through them in time order
    rec.report()          one line per segment; rec.report(stats=True) adds mean / std / median of each

    seg.codes             the raw codes: a numpy memmap for files (nothing loaded; the OS reads the pages you touch)
    seg.stats()           mean, std, min, max, median, percentiles of the whole segment, read in chunks (exact)
    seg.report()          what it is (+ the statistics once computed)
    seg.window(start, n)  n samples as float64 codes (volts=True: voltage differences)

Every analysis step (PreTrigger, NoiseLayout, PeakLayout, the plots) works on ONE Segment: a segment is continuous,
while two files are not guaranteed to be. They also accept a Recording that has a single segment.

Statistics without loading: integer codes (the DAQ files) give EXACT mean, std, median and percentiles, from a count
of how many times each code value occurs (2^18 entries for 18-bit data, ~2 MB); float data give exact
mean/std/min/max and percentiles from a subsample. Data stay raw codes; volts only where a result needs them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from .config import Config, PathLike, RecordingConfig
from .parallel import thread_map
from .report import Step, fmt_bytes, log

WHO = "Recording"

#: raw data of one segment: a numpy array (memmap included) or bytes as read from an instrument
RawData = Union[np.ndarray, bytes, bytearray, memoryview]
#: what Recording() accepts
Source = Union[Config, RecordingConfig, PathLike, RawData, Sequence[RawData]]


# ======================================================================================================= Segment
@dataclass
class Segment:
    """One continuous stretch of raw codes.

    codes           1-D array of raw codes (any integer or float dtype; a memmap is fine)
    rate            samples per second
    volts_per_code  volts = offset_v + code * volts_per_code   (1.0 and 0.0 if the data is already in volts)
    offset_v        volts of code 0
    name            label for printouts and plots (the Recording's name)
    index           which segment of its Recording
    file            the file it was read from, if any
    """
    codes: np.ndarray
    rate: float
    volts_per_code: float = 1.0
    offset_v: float = 0.0
    name: str = "recording"
    index: int = 0
    file: Optional[str] = None
    verbose: bool = field(default=True, repr=False)
    _stats: Optional[Dict[str, Any]] = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.codes = self.codes if isinstance(self.codes, np.ndarray) else np.asarray(self.codes)
        if self.codes.ndim != 1:
            raise ValueError("codes must be 1-D (one channel)")
        self.rate, self.volts_per_code, self.offset_v = float(self.rate), float(self.volts_per_code), float(self.offset_v)

    # -------------------------------------------------------------------------------------------- numbers
    @property
    def n_samples(self) -> int:
        return len(self.codes)

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.rate

    def s2n(self, seconds: float) -> int:
        """Seconds -> number of samples."""
        return int(round(seconds * self.rate))

    # -------------------------------------------------------------------------------------------- conversions
    def to_volts(self, codes: Union[np.ndarray, int, float]) -> np.ndarray:
        """Absolute voltage of raw codes (float64)."""
        return self.offset_v + np.asarray(codes, dtype=np.float64) * self.volts_per_code

    def window(self, start: int, n: int, volts: bool = False) -> np.ndarray:
        """n samples from `start`, as codes (float64) or as voltage differences (without offset_v: baselines are
        removed anyway, and a pure scale keeps spectra and amplitudes simple). Reads only those samples."""
        w = np.asarray(self.codes[start:start + n], dtype=np.float64)
        return w * self.volts_per_code if volts else w

    # -------------------------------------------------------------------------------------------- statistics
    def _chunks(self, chunk_s: float) -> List[Tuple[int, int]]:
        step = max(1, self.s2n(chunk_s))
        return [(i, min(i + step, self.n_samples)) for i in range(0, self.n_samples, step)]

    def stats(self, percentiles: Sequence[float] = (1, 5, 25, 50, 75, 95, 99), chunk_s: float = 60.0,
              n_workers: Optional[int] = 4, refresh: bool = False) -> Dict[str, Any]:
        """Statistics of the whole segment, in CODES, read chunk by chunk (never the whole file at once):
        n, mean, std, min, max, median, percentiles {p: value}, exact (bool).

        Integer data: one pass for min/max, one pass counting each code value (np.bincount), then everything comes
        exactly from those counts; the median and percentiles equal np.percentile on the whole array. Float data:
        mean/std/min/max exact (combined chunk by chunk), percentiles from a regular subsample of <= 5 M samples.
        The result is cached: the second call is free (refresh=True recomputes). Volts: seg.to_volts(value)."""
        if self._stats is not None and not refresh and tuple(self._stats["percentiles"]) == tuple(percentiles):
            return self._stats
        chunks = self._chunks(chunk_s)
        integer = np.issubdtype(self.codes.dtype, np.integer)
        with Step("Segment", f"statistics of segment {self.index}: {self.n_samples:,} samples ({len(chunks)} chunks)",
                  self.verbose):
            mm = thread_map(lambda c: (int(self.codes[c[0]:c[1]].min()), int(self.codes[c[0]:c[1]].max()))
                            if integer else (float(self.codes[c[0]:c[1]].min()), float(self.codes[c[0]:c[1]].max())),
                            chunks, n_workers)
            lo, hi = min(m[0] for m in mm), max(m[1] for m in mm)
            if integer and hi - lo < 2 ** 25:                             # exact, from the counts of every code
                size = int(hi - lo + 1)
                counts = np.zeros(size, dtype=np.int64)
                for part in thread_map(lambda c: np.bincount(
                        (np.asarray(self.codes[c[0]:c[1]], dtype=np.int64) - lo), minlength=size), chunks, n_workers):
                    counts += part
                values = lo + np.arange(size, dtype=np.float64)
                n = int(counts.sum())
                mean = float((values * counts).sum() / n)
                std = float(np.sqrt((counts * (values - mean) ** 2).sum() / n))
                cum = np.cumsum(counts)

                def pct(q: float) -> float:                               # same as np.percentile (linear)
                    pos = (n - 1) * q / 100
                    i0, i1 = int(np.floor(pos)), int(np.ceil(pos))
                    v0 = values[np.searchsorted(cum, i0 + 1)]
                    v1 = values[np.searchsorted(cum, i1 + 1)]
                    return float(v0 + (v1 - v0) * (pos - i0))
                exact = True
            else:                                                         # floats: combine chunk means and variances
                parts = thread_map(lambda c: (c[1] - c[0], float(np.mean(self.codes[c[0]:c[1]], dtype=np.float64)),
                                              float(np.var(self.codes[c[0]:c[1]], dtype=np.float64))), chunks, n_workers)
                n = sum(p[0] for p in parts)
                mean = sum(p[0] * p[1] for p in parts) / n
                std = float(np.sqrt(sum(p[0] * (p[2] + (p[1] - mean) ** 2) for p in parts) / n))
                sub = np.asarray(self.codes[::max(1, n // 5_000_000)], dtype=np.float64)

                def pct(q: float) -> float:
                    return float(np.percentile(sub, q))
                exact = False
        self._stats = dict(n=n, mean=mean, std=std, min=lo, max=hi, median=pct(50),
                           percentiles={q: pct(q) for q in percentiles}, exact=exact)
        return self._stats

    def sample_stats(self, max_samples: int = 2_000_000) -> Dict[str, float]:
        """Quick statistics from a regular subsample (every step-th sample, about max_samples of them), in CODES.
        Seconds instead of the minutes of stats(); mean, std, min, max and median are approximate. Not cached."""
        step = max(1, self.n_samples // max_samples)
        x = np.asarray(self.codes[::step], dtype=np.float64)
        return dict(n=self.n_samples, mean=float(x.mean()), std=float(x.std()), min=float(x.min()),
                    max=float(x.max()), median=float(np.median(x)), step=step)

    def baseline(self, block_s: float = 10.0, n_workers: Optional[int] = 4) -> Tuple[np.ndarray, np.ndarray]:
        """The baseline level over time: the MEDIAN of every block_s block (pulses do not move a median), read block
        by block. Returns (t [s, block centres from the start of the segment], median [codes]).
        Volts: seg.to_volts(median)."""
        w = max(1, self.s2n(block_s))
        starts = list(range(0, self.n_samples - w + 1, w)) or [0]
        med = thread_map(lambda a: float(np.median(self.codes[a:a + w])), starts, n_workers)
        return (np.array(starts) + min(w, self.n_samples) / 2) / self.rate, np.array(med)

    # -------------------------------------------------------------------------------------------- printout
    def report(self, stats: bool = False) -> None:
        """What the segment is; with stats=True (or once stats() has run) also its statistics in codes and mV."""
        where = "memory-mapped, not loaded" if isinstance(self.codes, np.memmap) else "in RAM"
        print(f"[Segment] {self.name}, segment {self.index}: {self.n_samples:,} samples = {self.duration_s / 60:.1f} "
              f"min at {self.rate:,.1f} S/s" + (f"  ({Path(self.file).name})" if self.file else ""))
        print(f"[Segment]   {self.codes.dtype.str}, 1 code = {self.volts_per_code * 1e6:.3f} uV, code 0 = "
              f"{self.offset_v:+g} V, {fmt_bytes(self.codes.nbytes)} ({where})")
        if stats or self._stats is not None:
            st = self.stats()
            mv = self.volts_per_code * 1e3
            print(f"[Segment]   statistics ({'exact' if st['exact'] else 'percentiles approximate'}), codes  [mV]:")
            print(f"[Segment]     mean {st['mean']:12,.2f}  [{self.to_volts(st['mean']) * 1e3:10.3f}]   "
                  f"std {st['std']:9,.2f}  [{st['std'] * mv:8.3f}]")
            print(f"[Segment]     min  {st['min']:12,.0f}  [{self.to_volts(st['min']) * 1e3:10.3f}]   "
                  f"max {st['max']:9,.0f}  [{self.to_volts(st['max']) * 1e3:8.1f}]")
            print("[Segment]     percentiles: " + ", ".join(f"p{q:g} {v:,.0f}" for q, v in st["percentiles"].items())
                  + f"   (median {st['median']:,.1f})")

    def __repr__(self) -> str:
        return f"Segment({self.name!r}, #{self.index}, {self.n_samples:,} samples, {self.rate:,.1f} S/s)"


# ======================================================================================================= Recording
class Recording:
    """The whole measurement: its Segments plus what they share (rate, code -> volt scale, name).

    source          a Config / RecordingConfig / path to a .jsonc  -> one segment per file (memory-mapped)
                    a numpy array or raw bytes                    -> one segment
                    a list of arrays or bytes                     -> one segment each, in that order
    rate, volts_per_code, offset_v, name, datatype
                    needed for arrays and bytes (datatype for bytes, e.g. "<u4"); taken from the config otherwise
    """

    def __init__(self, source: Source, rate: Optional[float] = None, volts_per_code: float = 1.0,
                 offset_v: float = 0.0, name: Optional[str] = None, datatype: Optional[str] = None,
                 verbose: bool = True) -> None:
        self.config: Optional[Config] = None
        self.verbose = verbose
        if isinstance(source, (str, Path, Config, RecordingConfig)):
            cfg = Config.load(source) if isinstance(source, (str, Path)) else source
            if isinstance(cfg, Config):
                cfg.validate()
                self.config, rc, offset, header = cfg, cfg.recording, cfg.offset_v, cfg.header_bytes
            else:
                rc, offset, header = cfg, 0.0, 0
            self.rate, self.volts_per_code, self.offset_v = float(rc.rate), float(rc.volts_per_code), float(offset)
            self.name = name or rc.name
            self.segments: Dict[int, Segment] = {
                i: Segment(np.memmap(f, dtype=rc.datatype, mode="r", offset=header), self.rate, self.volts_per_code,
                           self.offset_v, self.name, i, str(f), verbose)
                for i, f in enumerate(rc.files)}
        else:
            if rate is None:
                raise ValueError("Recording(array or bytes, rate, ...): the sampling rate is needed")
            self.rate, self.volts_per_code, self.offset_v = float(rate), float(volts_per_code), float(offset_v)
            self.name = name or "recording"
            parts = [source] if isinstance(source, (np.ndarray, bytes, bytearray, memoryview)) else list(source)
            arrays = []
            for p in parts:
                if isinstance(p, (bytes, bytearray, memoryview)):
                    if datatype is None:
                        raise ValueError("raw bytes need datatype=, e.g. '<u4'")
                    arrays.append(np.frombuffer(p, dtype=datatype))       # no copy: a read-only view of the bytes
                else:
                    arrays.append(p if isinstance(p, np.ndarray) else np.asarray(p))
            self.segments = {i: Segment(a, self.rate, self.volts_per_code, self.offset_v, self.name, i, None, verbose)
                             for i, a in enumerate(arrays)}
        if not self.segments:
            raise ValueError("a Recording needs at least one segment")
        if verbose:
            self.report()

    @classmethod
    def merge(cls, recordings: Sequence["Recording"], name: Optional[str] = None, verbose: bool = True) -> "Recording":
        """Several recordings as ONE: all their segments one after the other, renumbered 0, 1, 2, ... (the 24 h of
        run A are segments 0-23, run B's 24-47, ...). Nothing is copied: the segments stay memory-mapped. The runs
        must share the sampling rate, the code -> volt scale and the data type, else the heights would not compare.

            free = Recording.merge([rec_a, rec_b, rec_c], name="free")
            events = pretrigger.run(free)                 # one SegmentEvents for the 72 h"""
        recs = list(recordings)
        if not recs:
            raise ValueError("Recording.merge: no recordings")
        ref = recs[0]
        for r in recs[1:]:
            if not (np.isclose(r.rate, ref.rate) and np.isclose(r.volts_per_code, ref.volts_per_code)
                    and np.isclose(r.offset_v, ref.offset_v) and r.dtype == ref.dtype):
                raise ValueError(f"cannot merge {r.name} ({r.rate:,.1f} S/s, {r.volts_per_code * 1e6:.3f} uV/code, "
                                 f"{r.offset_v:+g} V, {r.dtype.str}) with {ref.name} ({ref.rate:,.1f} S/s, "
                                 f"{ref.volts_per_code * 1e6:.3f} uV/code, {ref.offset_v:+g} V, {ref.dtype.str})")
        old = [s for r in recs for s in r]
        merged = cls([s.codes for s in old], rate=ref.rate, volts_per_code=ref.volts_per_code, offset_v=ref.offset_v,
                     name=name or " + ".join(r.name for r in recs), verbose=False)
        for new, o in zip(merged, old):
            new.file = o.file                                             # keep the file names for the report
        merged.verbose = verbose
        if verbose:
            first = 0
            for r in recs:
                print(f"[{WHO}] merge: segments {first}-{first + len(r) - 1} = {r.name}")
                first += len(r)
            merged.report()
        return merged

    # -------------------------------------------------------------------------------------------- segments
    def segment(self, i: int) -> Segment:
        """Segment i (its key in self.segments)."""
        if i not in self.segments:
            raise IndexError(f"segment {i}: this recording has segments {list(self.segments)}")
        return self.segments[i]

    def __getitem__(self, i: int) -> Segment:
        return self.segment(i)

    def __len__(self) -> int:
        return len(self.segments)

    def __iter__(self) -> Iterator[Segment]:
        return iter(self.segments.values())

    # -------------------------------------------------------------------------------------------- numbers
    @property
    def n_samples(self) -> int:
        return sum(s.n_samples for s in self)

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.rate

    @property
    def dtype(self) -> np.dtype:
        return next(iter(self)).codes.dtype

    def s2n(self, seconds: float) -> int:
        return int(round(seconds * self.rate))

    def to_volts(self, codes: Union[np.ndarray, int, float]) -> np.ndarray:
        return self.offset_v + np.asarray(codes, dtype=np.float64) * self.volts_per_code

    def stats(self) -> Dict[str, Any]:
        """Statistics of ALL the segments together (codes): n, mean, std, min, max (exact, combined from the
        segments' own statistics). Median and percentiles: per segment, seg.stats()."""
        sts = [s.stats() for s in self]
        n = sum(s["n"] for s in sts)
        mean = sum(s["n"] * s["mean"] for s in sts) / n
        std = float(np.sqrt(sum(s["n"] * (s["std"] ** 2 + (s["mean"] - mean) ** 2) for s in sts) / n))
        return dict(n=n, mean=mean, std=std, min=min(s["min"] for s in sts), max=max(s["max"] for s in sts))

    def baseline(self, block_s: float = 10.0, segments: Optional[Sequence[int]] = None
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The baseline over the whole run (or the given segments), one after the other: the median of every
        block_s block. Returns (t [s from the start of the first segment], median [codes], segment of each block)."""
        idx = list(self.segments) if segments is None else list(segments)
        ts, ms, ss, t0 = [], [], [], 0.0
        for i in idx:
            seg = self.segment(i)
            t, m = seg.baseline(block_s)
            ts.append(t + t0); ms.append(m); ss.append(np.full(len(t), i)); t0 += seg.duration_s
        return np.concatenate(ts), np.concatenate(ms), np.concatenate(ss)

    # -------------------------------------------------------------------------------------------- printout
    def report(self, stats: bool = False) -> None:
        """One line per segment: file, samples, duration (and with stats=True: mean / std / median in codes, and the
        median (= the baseline level) and std in mV; the last line gives the mean and std of the whole recording)."""
        print(f"[{WHO}] {self.name}: {len(self)} segment(s), {self.n_samples:,} samples = {self.duration_s / 3600:.2f} h "
              f"at {self.rate:,.2f} S/s, {self.dtype.str}, 1 code = {self.volts_per_code * 1e6:.3f} uV, "
              f"code 0 = {self.offset_v:+g} V")
        hours = self.config.metadata.get("daq_segment_index") if self.config is not None else None
        head = f"  {'seg':>4} {'DAQ hour':>8} {'file':<40} {'samples':>12} {'minutes':>8}"
        print(head + (f" {'mean':>11} {'std':>8} {'median':>10} {'median [mV]':>12} {'std [mV]':>9}" if stats else ""))
        if stats:
            print("  statistics from a subsample of every segment (about 2 million samples each): approximate")
        sub = {i: seg.sample_stats() for i, seg in self.segments.items()} if stats else {}
        for i, seg in self.segments.items():
            hour = hours[i] if hours and i < len(hours) else ""
            where = Path(seg.file).name[:40] if seg.file else ("in RAM" if not isinstance(seg.codes, np.memmap) else "")
            line = f"  {i:>4} {hour!s:>8} {where:<40} {seg.n_samples:>12,} {seg.duration_s / 60:>8.1f}"
            if stats:
                st = sub[i]
                line += (f" {st['mean']:>11,.1f} {st['std']:>8.1f} {st['median']:>10,.1f}"
                         f" {seg.to_volts(st['median']) * 1e3:>12.2f} {st['std'] * seg.volts_per_code * 1e3:>9.3f}")
            print(line)
        if stats and len(self) > 1:
            n = sum(s["n"] for s in sub.values())
            mean = sum(s["n"] * s["mean"] for s in sub.values()) / n
            std = float(np.sqrt(sum(s["n"] * (s["std"] ** 2 + (s["mean"] - mean) ** 2) for s in sub.values()) / n))
            print(f"  {'all':>4} {'':>8} {'':<40} {n:>12,} {self.duration_s / 60:>8.1f} "
                  f"{mean:>11,.1f} {std:>8.1f} {'':>10} {'':>12} {std * self.volts_per_code * 1e3:>9.3f}")

    def __repr__(self) -> str:
        return f"Recording({self.name!r}, {len(self)} segment(s), {self.duration_s / 3600:.2f} h)"


# ======================================================================================================= helper
#: what the analysis steps accept: a Segment, or a Recording with exactly one segment
SegmentLike = Union[Segment, Recording]


def as_segment(x: SegmentLike) -> Segment:
    """The Segment to analyse: x itself, or the only segment of a one-segment Recording."""
    if isinstance(x, Segment):
        return x
    if isinstance(x, Recording):
        if len(x) == 1:
            return next(iter(x))
        raise TypeError(f"{x!r} has {len(x)} segments: pass one of them, e.g. rec.segment(0)")
    raise TypeError(f"expected a Segment or a Recording, got {type(x).__name__}")
