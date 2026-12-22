"""Noise layout: pulse-free windows of the stream, and their power spectrum.

The optimum filter needs the noise power spectrum P(f). It is estimated from windows that contain NO pulse:

  1. gaps:      the stretches between neighbouring events, minus a margin on each side of every pulse. The margins
                are in units of THAT pulse's width (from the pre-trigger): a wide pulse gets a wide margin. The margin
                after is longer, because the tail decays exponentially. Measured from the pulse's left/right edges.
  2. tiles:     each gap is cut into non-overlapping windows of `nsl` samples.
  3. selection: keep the TYPICAL windows, those whose std lies in the band  mean +- n_std * std  of all the window
                stds (two_sided=True). Windows above it still contain something (a small pulse the pre-trigger missed,
                a glitch); windows below it are unusually quiet ones. With two_sided=False only the upper limit is
                applied (std < mean + n_std * std), so the quiet windows are kept too.
  4. spectrum:  one periodogram per window, averaged. Averaging SPECTRA keeps the noise power; averaging the
                windows in time would make the noise cancel. Three versions from the same windows (compute_psd):
                Hann (to look at the noise), rectangular (the noise as the filter sees it) and TUKEY, the recipe
                of the thesis (Ferreiro Iachellini, 4.2.3 "Building the Noise Power Spectrum", Eq. 4.12, r = 0.5):
                apply the window to every empty baseline, take its DFT, N(w_k) = <n_i(w_k) n_i*(w_k)>_i.

`nsl` must equal the length of the template, because the filter combines the two frequency by frequency.

Memory: with keep_traces=True (default) every candidate window is kept in memory, in the file's own data type
(uint32 = 4 bytes per sample, half of float64): 1 h of data is ~360 MB. `traces_all` holds them all; `traces_kept`
gives the selected ones from it (a copy made when asked, nothing stored twice). With keep_traces=False only the start
sample of each window is stored (a few hundred kB) and the windows are read from the file in batches (about
`batch_mb` MB each) when the std or the spectrum is computed, so the peak memory is one batch per worker.

Files: only what cannot be recomputed is stored. The layout is fully determined by the recording, the events and
five parameters, and rebuilding it takes < 1 s (the PSD ~0.5 s), so save(folder) writes the RECIPE, not the windows:
    noise_layout.json   nsl, margins, n_std, two_sided, references + a check (number of windows, sum of their starts)
    noise_lines.csv     (lines=True) the spectral-lines report: frequency, step df, height, x above, rms, % power,
                        harmonic of a reference, modulation. A readable summary; read_lines() loads it.
NoiseLayout.load(folder, seg, events) rebuilds the layout from the json, checks it gives the same windows (it refuses
if not: other events, other recording, or a changed selection rule), and recomputes the PSD if it had been computed.

Parallel: the batches are independent, so `n_workers` threads process them at the same time (see parallel.py). The
results are combined in batch order, so they are identical to one worker. Measured on 1 h of data (39k windows):
PSD 0.36 s -> 0.17 s with 4 workers; the std pass (0.08 s) is limited by reading the file and barely changes.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.signal import find_peaks, welch

from .parallel import n_threads, thread_map
from .spectral_lines import (REFERENCES, LineModulation, find_lines, harmonic_of,
                             line_modulation)
from .report import Step, fmt_bytes, log

from .pretrigger import Events
from .recording import Recording, SegmentLike, as_segment


WHO = "NoiseLayout"


def window_samples(rate: float, window_ms: float) -> int:
    """Samples for a window of window_ms at `rate`: the nearest EVEN number of samples (within one sample of the
    time asked). Even: the filter needs N // 2 + 1 frequency bins to come back to exactly N. Any N is fine for the
    FFT here (scipy's FFT is fast for any length; the long filtering runs in chunks of its own size)."""
    return max(2, 2 * int(round(window_ms * 1e-3 * rate / 2)))


def window_message(rate: float, window_ms: float, n: int) -> str:
    return (f"noise window: asked {window_ms:g} ms -> N = {n} samples = {n / rate * 1e3:.2f} ms at {rate:,.2f} S/s "
            f"(nearest even number of samples; frequency step {rate / n:.3f} Hz)")


def tile(start: np.ndarray, stop: np.ndarray, nsl: int) -> np.ndarray:
    """Start sample of every non-overlapping window of nsl samples that fits in each gap [start, stop)."""
    n = np.maximum((stop - start) // nsl, 0)                       # windows per gap
    gap = np.repeat(np.arange(len(n)), n)                          # which gap each window belongs to
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)        # 0, 1, 2, ... inside each gap
    return start[gap] + k * nsl


class NoiseLayout:
    """Pulse-free windows of a Segment.

    seg               the Segment (or a Recording with one segment)
    events            the Events from the PreTrigger (only their left/right edges are used)
    nsl               window length [samples]; or give window_ms instead
    window_ms         window length [ms]: turned into N samples (window_samples: the nearest even, FFT-friendly
                      length), and the N and the real window are printed (a rate rarely fits a round time exactly)
    margin_before     kept clear before each pulse's left edge, in units of that pulse's width (the rise is fast)
    margin_after      kept clear after each pulse's right edge, in units of that pulse's width (the tail is slow)
    n_std             selection: keep windows with std in  mean +- n_std * std  of the window stds
    two_sided         True: keep the band mean +- n_std * std;  False: only std < mean + n_std * std
    keep_traces       keep every candidate window in memory (traces_all, traces_kept), in the file's data type
    plot              draw the figures as the steps finish: the histogram of the window rms with the selection band
                      (end of build) and the noise PSD (end of compute_psd)
    batch_mb          memory for one batch of windows (float64) [MB]; the windows are read batch by batch
    n_workers         batches processed in parallel (threads); None = all cores. Memory ~ n_workers * batch_mb
    references        known source frequencies [Hz] to name the spectral lines, default {"mains": 50, "pulse tube": 1.4}
                      (see spectral_lines.py; check the pulse-tube frequency on its controller)
    tukey_r           shape of the Tukey window of psd_tukey: the fraction of the window that is a cosine taper
                      (r = 0 rectangular, r = 1 Hann). The thesis uses 0.5 (Eq. 4.12)
    """

    def __init__(self, seg: SegmentLike, events: Events, nsl: Optional[int] = None, margin_before: float = 1.0, margin_after: float = 5.0, n_std: float = 1.0, two_sided: bool = True, keep_traces: bool = True, plot: bool = True, batch_mb: float = 64, n_workers: Optional[int] = 4, references: Optional[Dict[str, float]] = None, verbose: bool = True, window_ms: Optional[float] = None, tukey_r: float = 0.5) -> None:
        seg = as_segment(seg)
        if (nsl is None) == (window_ms is None):
            raise ValueError("give the window either as window_ms (time) or as nsl (samples)")
        if window_ms is not None:
            nsl = window_samples(seg.rate, window_ms)
            log(WHO, window_message(seg.rate, window_ms, nsl), verbose)
        assert nsl is not None
        self.seg, self.events, self.nsl = seg, events, int(nsl)
        self.window_ms = self.nsl / seg.rate * 1e3                          # the real window [ms]
        self.margin_before, self.margin_after = margin_before, margin_after
        self.n_std, self.two_sided, self.verbose = n_std, two_sided, verbose
        self.keep_traces, self.plot = keep_traces, plot
        self.traces_all: np.ndarray = np.empty((0, int(nsl)), dtype=seg.codes.dtype)   # filled by build()
        self.n_workers = n_threads(n_workers)
        self.references = dict(REFERENCES if references is None else references)
        self._mods: Dict[Tuple[float, float], LineModulation] = {}     # line modulations already measured
        self.batch = max(1, int(batch_mb * 1e6 // (8 * self.nsl)))        # windows per batch, from the memory budget
        self.freq: np.ndarray = np.empty(0)            # filled by compute_psd()
        self.psd: np.ndarray = np.empty(0)              # Hann window: to look at the noise (compute_psd)
        self.psd_filter: np.ndarray = np.empty(0)       # rectangular window: for the optimum filter (compute_psd)
        self.psd_tukey: np.ndarray = np.empty(0)        # Tukey window (r = tukey_r): the thesis recipe (compute_psd)
        self.tukey_r = float(tukey_r)
        self.n_psd: int = 0
        self._psd_n: Optional[int] = None       # the n given to compute_psd (to rebuild it)
        self.build()

    # ------------------------------------------------------------------------------------------------ windows
    def _gaps(self) -> Tuple[np.ndarray, np.ndarray]:
        """(start, stop) of every pulse-free stretch, including before the first and after the last pulse."""
        seg, ev = self.seg, self.events
        order = np.argsort(ev.peaks)                                            # time order: neighbours are neighbours
        left, right, width = ev.left[order], ev.right[order], ev.widths[order]
        before, after = self.margin_before * width, self.margin_after * width     # samples, one per pulse
        # only where the pre-trigger searched (start_s / stop_s): an unsearched stretch is not known to be pulse-free
        lo, hi = (0, seg.n_samples) if len(ev.chunks) == 0 else (int(ev.chunks[0, 0]), int(ev.chunks[-1, 1]))
        start = np.concatenate([[lo], np.ceil(right + after)]).astype(np.int64)
        stop = np.concatenate([np.floor(left - before), [hi]]).astype(np.int64)
        return start, np.minimum(stop, hi)

    def _read(self, starts: np.ndarray) -> np.ndarray:
        """The windows at these starts, shape (len(starts), nsl), float64 codes."""
        return np.asarray(self._read_raw(starts), dtype=np.float64)

    def _read_raw(self, starts: np.ndarray) -> np.ndarray:
        """The windows at these starts, in the file's own data type (no conversion)."""
        view = np.lib.stride_tricks.sliding_window_view(self.seg.codes, self.nsl)   # a view: nothing copied yet
        return view[starts]

    def _batches(self, starts: np.ndarray) -> List[np.ndarray]:
        """starts split into batches of self.batch windows."""
        return [starts[i:i + self.batch] for i in range(0, len(starts), self.batch)]

    def build(self) -> None:
        """Find the windows and select the typical ones. Stores starts_all, stds and starts (the kept ones)."""
        seg = self.seg
        with Step(WHO, "gaps between events -> windows", self.verbose) as st:
            start, stop = self._gaps()
            self.starts_all = tile(start, stop, self.nsl)
            st.arrays(self.starts_all)
        free = (stop - start).clip(0).sum() / seg.rate
        log(WHO, f"{seg.name}: {len(self.events)} events, {free / 60:.1f} of {seg.duration_s / 60:.1f} min pulse-free "
                 f"-> {len(self.starts_all):,} windows of {self.nsl} samples ({self.nsl / seg.rate * 1e3:.0f} ms)",
            self.verbose)
        ms = 1e3 / seg.rate
        w = float(np.median(self.events.widths)) if len(self.events) else 0.0
        log(WHO, f"  margins: {self.margin_before:g} x width before / {self.margin_after:g} x width after each pulse "
                 f"(median width {w * ms:.1f} ms -> {self.margin_before * w * ms:.0f} / {self.margin_after * w * ms:.0f} ms); "
                 f"all windows together would be {fmt_bytes(len(self.starts_all) * self.nsl * 8)} "
                 f"as float64, read in batches of {self.batch} windows "
                 f"(~{fmt_bytes(self.batch * self.nsl * 8)}), {self.n_workers} at a time", self.verbose)

        if self.keep_traces:
            with Step(WHO, f"reading all {len(self.starts_all):,} windows (kept in memory)", self.verbose) as st:
                self.traces_all = np.empty((len(self.starts_all), self.nsl), dtype=self.seg.codes.dtype)
                pieces = [(i, self.starts_all[i:i + self.batch]) for i in range(0, len(self.starts_all), self.batch)]

                def fill(piece: Tuple[int, np.ndarray]) -> None:                 # each thread fills its own rows
                    i, s = piece
                    self.traces_all[i:i + len(s)] = self._read_raw(s)
                thread_map(fill, pieces, self.n_workers)
                st.arrays(self.traces_all)

        with Step(WHO, f"std of {len(self.starts_all):,} windows", self.verbose) as st:
            if self.keep_traces:                                                  # from memory, batch by batch
                rows = [slice(i, i + self.batch) for i in range(0, len(self.starts_all), self.batch)]
                parts = thread_map(lambda r: self.traces_all[r].astype(np.float64).std(axis=1), rows, self.n_workers)
            else:                                                                 # from the file
                parts = thread_map(lambda s: self._read(s).std(axis=1), self._batches(self.starts_all), self.n_workers)
            self.stds = np.concatenate(parts) if parts else np.zeros(0)
            st.arrays(self.stds)

        mean, spread = float(self.stds.mean()), float(self.stds.std())
        self.limit = mean + self.n_std * spread                                  # upper limit of the band [codes]
        self.limit_low = mean - self.n_std * spread if self.two_sided else -np.inf   # lower limit (or none)
        self.keep = (self.stds < self.limit) & (self.stds > self.limit_low)
        self.starts = self.starts_all[self.keep]
        log(WHO, f"  window std: mean {self.stds.mean():.1f}, median {np.median(self.stds):.1f}, "
                 f"spread {self.stds.std():.1f} codes", self.verbose)
        if self.stds.mean() > 1.2 * np.median(self.stds):
            log(WHO, f"  WARNING: the window stds have a heavy tail (mean {self.stds.mean():.0f} > 1.2 x median "
                     f"{np.median(self.stds):.0f}): many windows hold more than noise, and mean + n_std * std lets "
                     f"some of them in. Lower n_std or raise the pre-trigger sensitivity.", self.verbose)
        rule = (f"{self.limit_low:.1f} < std < {self.limit:.1f} codes (mean +- {self.n_std:g} std)" if self.two_sided
                else f"std < {self.limit:.1f} codes (mean + {self.n_std:g} std)")
        log(WHO, f"  kept {len(self.starts):,} windows with {rule}; dropped {(self.stds >= self.limit).sum():,} above"
                 + (f", {(self.stds <= self.limit_low).sum():,} below" if self.two_sided else ""), self.verbose)
        if self.plot:
            import matplotlib.pyplot as plt
            from .plots import plot_noise_selection                               # here: plots imports this module
            plot_noise_selection(self)
            plt.tight_layout()
            plt.show()

    @property
    def traces_kept(self) -> np.ndarray:
        """The selected windows, shape (n_kept, nsl), in the file's data type (a copy of those rows of traces_all).
        Codes; multiply by seg.volts_per_code for volts."""
        if not self.keep_traces:
            raise RuntimeError("built with keep_traces=False: use traces() to read the windows from the file")
        return self.traces_all[self.keep]

    def traces(self, n: Optional[int] = None, volts: bool = False) -> np.ndarray:
        """The kept windows, shape (n, nsl). n=None: all of them; otherwise n windows spread evenly over the record
        (not the first n, which would all come from the first minutes)."""
        idx = np.arange(len(self.starts)) if n is None or n >= len(self.starts) \
            else np.linspace(0, len(self.starts) - 1, n).astype(int)
        with Step(WHO, f"reading {len(idx):,} windows", self.verbose) as st:
            w = self._read(self.starts[idx])
            if volts:
                w *= self.seg.volts_per_code
            st.arrays(w)
        return w

    # ------------------------------------------------------------------------------------------------ spectrum
    def compute_psd(self, n: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Mean power spectral density of the kept windows, one-sided, in V^2/Hz. Stores and returns (freq, psd).

        One periodogram per window (welch with nperseg = window length and no overlap), then the average. Each
        window's mean is removed (detrend), so baseline differences between windows do not matter. Three versions, from
        the same windows in the same pass:
          psd         HANN window: little leakage, so lines are narrow and the floor between them is the true floor.
                      For looking at the noise: plots, lines(), line_table().
          psd_filter  RECTANGULAR window (no window): the noise as the optimum filter sees it, since the filter is
                      applied to unwindowed data. Strong lines and the 1/f leak into the pulse band (here +10..35 %
                      at 30-400 Hz); built with `psd` the filter expects that band quieter than it is, and both its
                      resolution and its expected sigma come out wrong (measured 1.135 mV vs 0.948 expected, with
                      psd_filter 1.075 vs 1.083). USED BY the CLI (python -m optimum_filter) and the quickstart:
                      OptimumFilter(template, noise.psd_filter, rate).
          psd_tukey   TUKEY window with r = tukey_r (0.5), the recipe of the thesis (4.2.3, Eq. 4.12): the taper takes
                      each empty baseline smoothly to zero at both ends, so the periodic extension of the DFT has no
                      jump (the convolution theorem then applies), then N(w_k) = <n_i(w_k) n_i*(w_k)>_i. Normalised by
                      the window power, so it is a true PSD in V^2/Hz like the others and can be compared with them.
                      It is a compromise between the two: less leakage than rectangular, more power kept than Hann.
                      Not for the filter: it is applied to unwindowed data, so a filter built on psd_tukey expects
                      less noise than there is. Measured (calibration 2 h, segment 0, same windows): psd_tukey
                      sigma_theory 1088 uV, measured 1473; psd_filter 1301 uV, measured 1334 (10 % better).
        """
        self._psd_n = n
        idx = np.arange(len(self.starts)) if n is None or n >= len(self.starts) \
            else np.linspace(0, len(self.starts) - 1, n).astype(int)
        vpc, rate = self.seg.volts_per_code, self.seg.rate

        windows = ("hann", "boxcar", ("tukey", self.tukey_r))                  # psd, psd_filter, psd_tukey

        def batch_psd(starts: np.ndarray) -> np.ndarray:                       # sums of the periodograms of one batch
            w = self._read(starts) * vpc
            return np.array([welch(w, fs=rate, window=win, nperseg=self.nsl, noverlap=0, axis=1,
                                   detrend="constant")[1].sum(axis=0) for win in windows])

        with Step(WHO, f"PSD from {len(idx):,} windows ({self.n_workers} threads)", self.verbose) as st:
            sums = thread_map(batch_psd, self._batches(self.starts[idx]), self.n_workers)
            acc = np.zeros((len(windows), self.nsl // 2 + 1))
            for s in sums:                                                      # in batch order: same as one worker
                acc = acc + s
            count = len(idx)
            if count == 0:                                                  # a short segment: NaN, skipped by the averages
                log(WHO, f"segment {self.seg.index}: no noise window, its PSD is NaN", True)
                count = np.nan
            self.freq, self.psd = np.fft.rfftfreq(self.nsl, 1 / rate), acc[0] / count
            self.psd_filter = acc[1] / count
            self.psd_tukey = acc[2] / count
            st.arrays(self.freq, self.psd, self.psd_filter, self.psd_tukey)
        self.n_psd = 0 if not np.isfinite(count) else int(count)
        self.report_psd()
        if self.plot:
            import matplotlib.pyplot as plt
            from .plots import plot_noise_psd                                     # here: plots imports this module
            ax = plot_noise_psd(self, peaks=True)
            ax.set_title(f"{self.seg.name}: noise PSD, {self.nsl / self.seg.rate * 1e3:.0f} ms windows")
            plt.tight_layout()
            plt.show()
        return self.freq, self.psd

    def lines(self, prominence: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """Spectral lines of the noise PSD: (frequencies [Hz], PSD there [V^2/Hz]), strongest first.

        find_peaks on log10(PSD), so `prominence` is in DECADES of power: 1.0 = the line stands 10x above its
        surroundings in power (~3x in V/sqrt(Hz)). Measured in log, one number works for any noise level."""
        if self.n_psd == 0:
            raise RuntimeError("call compute_psd() first")
        f, p = self.freq[1:], self.psd[1:]                                     # the DC bin is not a line
        pk, _ = find_peaks(np.log10(p), prominence=prominence)
        pk = pk[np.argsort(p[pk])[::-1]]
        return f[pk], p[pk]

    def line_table(self, prominence: float = 1.0, modulation: Optional[int] = 10,
                   duration_s: float = 300.0) -> List[Dict[str, Any]]:
        """The spectral lines with their magnitude and their likely source, strongest first. One dict per line:

          freq_Hz        frequency of the peak bin
          df_Hz          frequency step = rate / nsl, set by the noise WINDOW length: the true frequency of the
                         line is only known to +- df/2 (300 ms windows -> 3.33 Hz; longer windows, finer step)
          asd_uV         height of the peak, uV/sqrt(Hz)
          above          how many times the peak stands above its surroundings, in amplitude
                         (prominence of find_peaks on log10 PSD, converted: 10 ** (prominence / 2))
          rms_uV         rms voltage the line carries: sqrt(sum over the peak +- 3 bins of (PSD - floor) * df). A Hann
                         window spreads a sine over ~3 bins; `floor` is the local noise under the line (median of
                         the 18 nearest bins 4..30 away that belong to NO line, so a strong neighbour is not taken
                         as floor). Bins between two close lines go to the nearer one: none is counted twice.
                         Amplitude of the sine = rms * sqrt(2)
          share_pct      that power as a % of the total noise power
          harmonic       'mains x 2' if the line is within one step of a multiple of a reference, else ''. Only for
                         references >= 20 df, where a chance match is < 10% (see spectral_lines.harmonic_of)
          mod_Hz         the frequency at which the line's amplitude varies most (envelope spectrum, 0.1..10 Hz)
          mod_depth_pct  how much it varies: std / mean of the envelope, %
          modulated_by   'pulse tube (12x)' if the envelope has a sharp peak at a slow reference (or its 2nd/3rd
                         harmonic) standing that many times above its surroundings (>= 3x), else ''
        The mod_* columns are measured for the `modulation` strongest lines (None = all, 0 = none) on `duration_s`
        of continuous data from the middle of the recording; the others get NaN / ''.
        """
        if self.n_psd == 0:
            raise RuntimeError("call compute_psd() first")
        f, p = self.freq, self.psd
        df = float(f[1] - f[0])
        pk, prom = find_lines(f, p, prominence)
        total = p[1:].sum() * df                                                # total noise power [V^2]
        n_mod = len(pk) if modulation is None else min(modulation, len(pk))
        todo = [float(f[k]) for k in pk[:n_mod] if (float(f[k]), duration_s) not in self._mods]
        if todo:
            with Step(WHO, f"modulation of {len(todo)} lines ({duration_s:g} s of data)", self.verbose):
                found = thread_map(lambda f0: line_modulation(self.seg, f0, self.references, None, duration_s),
                                   todo, self.n_workers)
                self._mods.update({(m.f0, duration_s): m for m in found})
        # bins that belong to a line (peak +- 3): they are not noise floor for the NEIGHBOURING lines
        in_line = np.zeros(len(p), dtype=bool)
        for k in pk:
            in_line[max(1, k - 3):k + 4] = True
        rows = []
        for j, (k, pr) in enumerate(zip(pk, prom)):
            # floor: median of the 18 nearest bins 4..30 away that belong to no line (a strong neighbour within a
            # few bins used to be taken as "floor", and the weaker line came out with rms 0)
            near = np.r_[np.arange(k - 30, k - 3), np.arange(k + 4, k + 31)]
            near = near[(near >= 1) & (near < len(p))]
            near = near[~in_line[near]]
            side = near[np.argsort(np.abs(near - k), kind="stable")[:18]]
            floor = float(np.median(p[side])) if len(side) else float(np.min(p[max(1, k - 3):k + 4]))
            # power: the bins peak +- 3 that are closer to THIS line than to any other (no bin counted twice)
            own = np.arange(max(1, k - 3), min(len(p), k + 4))
            others = pk[pk != k]
            if len(others):
                own = own[np.abs(own - k) <= np.min(np.abs(own[:, None] - others[None, :]), axis=1)]
            power = max(0.0, float((p[own] - floor).sum()) * df)
            mod = self._mods.get((float(f[k]), duration_s)) if j < n_mod else None
            rows.append(dict(freq_Hz=float(f[k]), df_Hz=df, asd_uV=float(np.sqrt(p[k]) * 1e6),
                             above=float(10 ** (pr / 2)), rms_uV=float(np.sqrt(power) * 1e6),
                             share_pct=float(100 * power / total),
                             harmonic=harmonic_of(float(f[k]), df, self.references),
                             mod_Hz=mod.strongest_Hz if mod else float("nan"),
                             mod_depth_pct=100 * mod.depth if mod else float("nan"),
                             modulated_by=mod.match() if mod else ""))
        return rows

    def report_lines(self, prominence: float = 1.0, n: Optional[int] = 20, modulation: Optional[int] = 10,
                     duration_s: float = 300.0) -> List[Dict[str, Any]]:
        """Print the table of spectral lines (the n strongest; None = all) and return all rows (see line_table)."""
        rows = self.line_table(prominence, modulation, duration_s)
        df = float(self.freq[1] - self.freq[0])
        if not rows:
            print(f"[{WHO}] {self.seg.name}: no spectral line > {prominence:g} decade above its surroundings")
            return rows
        shown = rows if n is None else rows[:n]
        share = sum(r["share_pct"] for r in rows)
        refs = ", ".join(f"{k} {v:g} Hz" for k, v in self.references.items())
        print(f"[{WHO}] {self.seg.name}: {len(rows)} spectral lines (> {prominence:g} decade of power above their "
              f"surroundings); together {share:.1f}% of the noise power. "
              + (f"The {len(shown)} strongest:" if len(shown) < len(rows) else ""))
        print(f"    frequency step df = rate / N = {self.seg.rate:,.1f} / {self.nsl} = {df:.3f} Hz "
              f"({self.nsl / self.seg.rate * 1e3:.0f} ms windows): every frequency is +- {df / 2:.2f} Hz")
        print(f"    references: {refs}; modulation measured for the {min(modulation or len(rows), len(rows))} "
              f"strongest on {duration_s:g} s of data")
        print(f"    {'#':>3} {'freq [Hz]':>15} {'ASD [uV/rtHz]':>14} {'x above':>8} {'rms [uV]':>9} {'% power':>8}"
              f"  {'harmonic':<12} {'mod [Hz]':>8} {'depth %':>8}  modulated by")
        for j, r in enumerate(shown, 1):
            fr = f"{r['freq_Hz']:.1f} +- {df / 2:.1f}"
            mod = (f"{r['mod_Hz']:>8.2f} {r['mod_depth_pct']:>8.0f}" if np.isfinite(r["mod_Hz"]) else f"{'':>8} {'':>8}")
            print(f"    {j:>3} {fr:>15} {r['asd_uV']:>14.1f} {r['above']:>8.1f} {r['rms_uV']:>9.1f} "
                  f"{r['share_pct']:>8.2f}  {r['harmonic']:<12} {mod}  {r['modulated_by']}")
        return rows

    @property
    def asd(self) -> np.ndarray:
        """Amplitude spectral density, V/sqrt(Hz)."""
        return np.sqrt(self.psd)

    def report_psd(self) -> None:
        f, p = self.freq, self.psd
        df = f[1] - f[0]
        rms = np.sqrt(p[1:].sum() * df)                                        # Parseval: total noise in the band
        floor = np.sqrt(np.median(p[f > min(1000, f[-1] / 2)]))
        log(WHO, f"  resolution {df:.2f} Hz, averaged {self.n_psd:,} windows; "
                 f"noise rms {rms * 1e3:.2f} mV, floor above 1 kHz {floor * 1e9:.0f} nV/sqrt(Hz)", self.verbose)
        if self.verbose:
            self.report_lines()

    # ------------------------------------------------------------------------------------------------ files
    def _check(self) -> Dict[str, int]:
        """A fingerprint of the selection: a rebuild must give exactly the same windows."""
        return dict(n_windows=int(len(self.starts_all)), n_kept=int(len(self.starts)),
                    sum_kept_starts=int(self.starts.astype(np.int64).sum()), n_psd=int(self.n_psd))

    def save(self, folder: Union[str, Path], prefix: str = "noise", lines: bool = True) -> Dict[str, Path]:
        """Write <prefix>_layout.json (the recipe: parameters + check) and, if lines and the PSD was computed,
        <prefix>_lines.csv (the spectral-lines report). Returns {"layout": ..., "lines": ...} paths."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        out = {"layout": folder / f"{prefix}_layout.json"}
        recipe = dict(nsl=self.nsl, margin_before=self.margin_before, margin_after=self.margin_after,
                      n_std=self.n_std, two_sided=self.two_sided, references=self.references,
                      tukey_r=self.tukey_r, psd_windows=self._psd_n, recording=dict(name=self.seg.name, rate=self.seg.rate,
                                                              n_samples=int(self.seg.n_samples)),
                      check=self._check())
        out["layout"].write_text(json.dumps(recipe, indent=2) + "\n")
        if lines and self.n_psd:
            out["lines"] = folder / f"{prefix}_lines.csv"
            rows = self.line_table()
            with open(out["lines"], "w", newline="") as fh:
                dw = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["freq_Hz"])
                dw.writeheader()
                for r in rows:
                    dw.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
        log(WHO, f"saved {', '.join(p.name for p in out.values())} in {folder}", self.verbose)
        return out

    @classmethod
    def load(cls, folder: Union[str, Path], seg: SegmentLike, events: Events, prefix: str = "noise",
             keep_traces: bool = True, plot: bool = False, n_workers: Optional[int] = 4,
             verbose: bool = True) -> NoiseLayout:
        """Rebuild the layout saved with save(): same recording + same events + the saved parameters. Refuses if the
        rebuild does not give the same windows. Recomputes the PSD if it had been computed."""
        seg = as_segment(seg)
        path = Path(folder)
        path = path if path.suffix == ".json" else path / f"{prefix}_layout.json"
        r = json.loads(path.read_text())
        if r["recording"]["n_samples"] != seg.n_samples or r["recording"]["rate"] != seg.rate:
            raise ValueError(f"{path.name} was made from a recording of {r['recording']['n_samples']:,} samples at "
                             f"{r['recording']['rate']:g} S/s; this one has {seg.n_samples:,} at {seg.rate:g}")
        nl = cls(seg, events, r["nsl"], r["margin_before"], r["margin_after"], r["n_std"], r["two_sided"],
                 keep_traces=keep_traces, plot=False, n_workers=n_workers, references=r["references"],
                 verbose=verbose, tukey_r=r.get("tukey_r", 0.5))               # older files have no tukey_r
        if r["check"]["n_psd"]:
            nl.compute_psd(r["psd_windows"])
        got, want = nl._check(), r["check"]
        if got != want:
            raise ValueError(f"{path.name}: the rebuilt layout differs from the saved one ({got} != {want}). "
                             f"Other events, or the selection code changed since it was saved.")
        nl.plot = plot
        log(WHO, f"rebuilt from {path.name}: {len(nl.starts):,} of {len(nl.starts_all):,} windows, identical to the "
                 f"saved layout", verbose)
        return nl

    @classmethod
    def of_recording(cls, rec: Recording, events: Sequence[Events], window_ms: Optional[float] = None,
                     nsl: Optional[int] = None, segments: Optional[Sequence[int]] = None,
                     **kw: Any) -> SegmentNoise:
        """A NoiseLayout for every segment, PSDs computed: the noise of a whole recording (SegmentNoise).
        events: pretrigger.run(rec) (it knows its segments). kw: as NoiseLayout; here keep_traces=False, plot=False
        and verbose=False by default (24 hours of 328 ms windows kept in memory would be several GB).

            noise = NoiseLayout.of_recording(rec, events, window_ms=330)   # prints N and the real window
            noise.psd_filter          # the day's PSD for the filter (the hours weighted by their windows)
            noise.stability()         # each segment's noise / the day's, per segment
            noise.of(0)               # the NoiseLayout of segment 0: plots, lines, traces..."""
        from .pretrigger import segments_of
        idx = segments_of(rec, events, segments)
        if (nsl is None) == (window_ms is None):
            raise ValueError("give the window either as window_ms (time) or as nsl (samples)")
        if window_ms is not None:
            nsl = window_samples(rec.rate, window_ms)
            print(f"[{WHO}] " + window_message(rec.rate, window_ms, nsl))
        kw = {"keep_traces": False, "plot": False, "verbose": False, **kw}
        out = []
        for i, ev in zip(idx, events):
            nz = cls(rec.segment(i), ev, nsl, **kw)
            nz.compute_psd()
            out.append(nz)
        return SegmentNoise(out, idx)

    def __repr__(self) -> str:
        return f"NoiseLayout({self.seg.name!r}, nsl={self.nsl}, {len(self.starts)} windows kept)"


class SegmentNoise(List[NoiseLayout]):
    """The NoiseLayouts of several segments of one Recording (NoiseLayout.of_recording), and their average: the
    PSDs of the segments weighted by how many windows each one has."""

    def __init__(self, layouts: Sequence[NoiseLayout], segments: Sequence[int]):
        super().__init__(layouts)
        self.segments: List[int] = [int(i) for i in segments]

    def of(self, segment: int) -> NoiseLayout:
        return self[self.segments.index(int(segment))]

    @property
    def freq(self) -> np.ndarray:
        return self[0].freq

    @property
    def n_windows(self) -> np.ndarray:
        """Noise windows averaged in every segment."""
        return np.array([nz.n_psd for nz in self])

    def _average(self, name: str) -> np.ndarray:
        """the window-weighted average over the segments that have noise windows (one without any is NaN)"""
        use = [nz for nz in self if nz.n_psd > 0]
        if not use:
            raise ValueError("no segment has a noise window: no noise spectrum")
        return np.average([getattr(nz, name) for nz in use], axis=0, weights=[nz.n_psd for nz in use])

    @property
    def psd(self) -> np.ndarray:
        """Average PSD (Hann window: to look at the noise) [V^2/Hz]."""
        return self._average("psd")

    @property
    def psd_filter(self) -> np.ndarray:
        """Average PSD as the filter sees it (no window) [V^2/Hz]: the one to build the filter with."""
        return self._average("psd_filter")

    @property
    def psd_tukey(self) -> np.ndarray:
        """Average PSD with the Tukey window of the thesis (4.2.3, r = 0.5) [V^2/Hz]."""
        return self._average("psd_tukey")

    def stability(self, f_lo: float = 1.0, f_hi: float = 3000.0, of: Any = None) -> np.ndarray:
        """Each segment's noise relative to the day's average. 1 = the same; 1.05 = 5 % more noise (in amplitude).
        of=None: the BROADBAND view, the median over f_lo..f_hi of sqrt(PSD / average PSD): every frequency bin
                 counts the same (with 3 Hz bins most of them are above a few hundred Hz).
        of=an OptimumFilter: the FILTER view, resolution(of) / the resolution on the average noise: every frequency
                 weighted as the filter weights it. This is how much each segment's noise costs in resolution."""
        if of is not None:
            day = float(np.sqrt(self._variance(of, self.psd_filter)))
            return self.resolution(of) / day
        band = (self.freq > f_lo) & (self.freq < f_hi)
        avg = self.psd[band]
        return np.array([float(np.median(np.sqrt(nz.psd[band] / avg))) for nz in self])

    def resolution(self, of: Any) -> np.ndarray:
        """Expected resolution [V] of the filter `of` on each segment's noise: the std of its output on noise with
        that segment's PSD (as the filter sees it, psd_filter),
            sigma^2 = rate / (2 N) * sum_f w_f |H(f)|^2 P(f)      (w_f = 2, 1 at DC and Nyquist)
        the same formula as the filter's expected sigma, here with the noise of each segment instead of the one the
        filter was built with. Needs the same window: noise nsl == of.N."""
        return np.sqrt(np.array([self._variance(of, nz.psd_filter) for nz in self]))

    def _variance(self, of: Any, psd: np.ndarray) -> float:
        if len(psd) != len(of.H):
            raise ValueError(f"the noise windows have {self[0].nsl} samples, the filter N = {of.N}: use the same")
        return float(of.rate / (2 * of.N) * np.sum(of.w * np.abs(of.H) ** 2 * psd))

    def __repr__(self) -> str:
        return (f"SegmentNoise({len(self)} segments, {int(self.n_windows.sum()):,} windows of "
                f"{self[0].nsl} samples)")


def read_lines(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """The spectral-lines table written by NoiseLayout.save (noise_lines.csv), as a list of dicts with numbers."""
    with open(path, newline="") as fh:
        return [{k: _number(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def _number(v: str) -> Any:
    try:
        return float(v)
    except ValueError:
        return v
