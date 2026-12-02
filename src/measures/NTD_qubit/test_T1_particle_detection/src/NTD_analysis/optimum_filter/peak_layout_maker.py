"""Peak layout: windows around the pulses, the template, and the pulse spectrum.

The optimum filter needs the template s(t): the pulse shape with peak = 1. It is built from data, in a window given
in ms around the peak (window_ms), or from the fits: 7 x the slowest time constant after the peak (window_ms=None):

    peak = PeakLayout(seg, events, fits=fits, only=fits.best(20), baseline="fit", amplitude="fit")

  1. isolated pulses: no other event within one window on either side, so a window holds ONE pulse and no tail of a
     previous one;
  2. alignment: each window is shifted so the raw maximum sits at sample `pre` (window_ms[0] after its start).
     The raw maximum is noisy: aligning on it puts a noise spike at the peak of the average and smears the rise. So
     after a first template, every pulse is RE-ALIGNED with that template (`refine` passes), which uses the whole
     pulse instead of one sample. On synthetic pulses this cuts the template error from 1.1% to 0.4% rms;
  3. baseline: subtracted from every window, so every window starts at 0 V: the median before the pulse, or the
     baseline fitted by fit_pulses (baseline="fit");
  4. template: every pulse NORMALISED first (divided by its amplitude: the sample at the peak, or the fitted
     amplitude), then the weighted average (weights "equal", "amplitude", "amplitude2", "snr2"), then peak = 1;
  5. optional cut: outside the pulse the template is set to zero with smooth edges (`keep_ms`). Whatever is left of the
     noise and the 50 Hz ripple in the average would otherwise be treated by the filter as "signal".

The pulse spectrum (|FFT| of each window) shows up to which frequency the pulse carries information compared with the
noise. Units: volts, V/Hz for an amplitude spectrum, V^2/Hz for a power spectrum.

Two copies of the selected pulses are kept, both (n_pulses, nsl), with the maximum at sample `pre`:
  pulses       float32 volts, baseline removed: what the template and the spectra are built from;
  pulses_raw   the same windows as raw codes, in the file's own data type (uint32), untouched: to re-analyse them.
               pulses = (pulses_raw - baselines) * volts_per_code, up to float32 rounding.
With 100 pulses of 2048 samples that is 0.8 MB each.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from .report import Step, log

if TYPE_CHECKING:                                   # only for the type hints: no import at run time
    from .pretrigger import Events
    from .pulse_fit import PulseFits
    from .recording import Recording, SegmentLike

WHO = "PeakLayout"


class PeakLayout:
    """Pulse windows and template from a Segment and the PreTrigger's Events.

    The WINDOW, in ms around the pulse maximum:
    window_ms     (before, after) the peak [ms], e.g. (40, 125). An int instead is the old way: a window of that many
                  SAMPLES with the peak at pre_fraction of it.
                  None: from the fits, after = post_taus x the slowest time constant (median over the template
                  pulses; usually tau_t), before = pre_ms. 7 tau: the pulse has decayed to e^-7 ~ 0.1 % at the end,
                  so the filter can continue the template with zeros (a longer noise window, see OptimumFilter).
    fits          PulseFits of these events (fit_pulses). Needed for window_ms=None, baseline="fit", amplitude="fit"
    post_taus, pre_ms   see window_ms=None
    pre_fraction  only for an int window_ms (legacy)

    How every pulse enters the template:
    baseline      "median": median of the first half of the window before the peak (per pulse, local)
                  "fit":    the baseline fitted by fit_pulses (the whole fit window: less noise). Pulses without a
                            converged fit fall back to the median.
    amplitude     what each pulse is divided by: "peak" its sample at the maximum (one sample: carries its noise),
                  "fit" the fitted amplitude (max of the fitted pulse above the fitted baseline)
    weights       how the NORMALISED pulses (pulse_i / A_i, all of height 1) are averaged:
                  "equal"       plain mean: every pulse counts the same; small ones add more noise
                  "amplitude"   weight A_i
                  "amplitude2"  weight A_i^2: the minimum-noise average when all pulses have the same noise
                                (pulse_i / A_i has noise sigma / A_i, its inverse variance is A_i^2 / sigma^2)
                  "snr2"        weight (A_i / sigma_i)^2 with sigma_i the pre-trigger's local noise: the minimum-noise
                                average when the noise changes in time (bursts)
                  The weights do not change the signal (every normalised pulse has height 1), only how much of
                  each pulse's noise reaches the template. Strong weights rely on few pulses: n_eff tells how many
                  effectively count. If large pulses had another shape, strong weights would pull the template to it.

    The rest:
    align_s       search the raw maximum within +- align_s of the event [s]; also the range of the re-alignment
    refine        passes of re-alignment by cross-correlation with the template (0 = align on the raw maximum only)
    quantiles     keep pulses whose amplitude is between these quantiles, e.g. (0.1, 0.9)
    max_pulses    keep at most this many (the largest ones); None = all
    keep_ms       (before, after): zero the template outside this interval around the peak [ms]; None = no cut
    taper_ms      width of the smooth edges of that cut [ms]
    only          event numbers allowed in the template (e.g. fits.best(...)); the isolation check still uses ALL the
                  events, so a neighbour that is not in `only` still disqualifies a pulse
    noise_psd     one-sided noise PSD [V^2/Hz] of windows AT LEAST as long as this window (NoiseLayout(...).psd). If
                  given, the re-alignment uses the OPTIMUM FILTER (template + this noise, the template zero-padded to
                  the noise window) instead of a plain cross-correlation.

    Several segments (e.g. the best pulses of 24 hours): PeakLayout.from_segments(rec, events_list, fits_list, ...).

    After build(): fit_template() fits the averaged pulse with Eq. 36 (template_fit, a noise-free template on the same
    grid) and reports the residual average - fit, to decide which of the two the filter should use.
    """

    def __init__(self, seg: SegmentLike, events: Events, window_ms: Union[Tuple[float, float], int, None] = None,
                 fits: Optional[PulseFits] = None, post_taus: float = 7.0, pre_ms: float = 40.0,
                 baseline: str = "median", amplitude: str = "peak", weights: str = "amplitude",
                 align_s: float = 0.002, quantiles: Sequence[float] = (0.0, 1.0), max_pulses: Optional[int] = None,
                 keep_ms: Optional[Sequence[float]] = None, taper_ms: float = 4.0,
                 refine: int = 1, only: Optional[Sequence[int]] = None, noise_psd: Optional[np.ndarray] = None,
                 pre_fraction: float = 0.25, verbose: bool = True):
        from .recording import as_segment
        seg = as_segment(seg)
        i = int(seg.index)
        self._setup({i: seg}, {i: events}, None if fits is None else {i: fits},
                    None if only is None else {i: np.asarray(only, dtype=int)}, window_ms, post_taus, pre_ms,
                    baseline, amplitude, weights, align_s, quantiles, max_pulses, keep_ms, taper_ms, refine,
                    noise_psd, pre_fraction, verbose)

    @classmethod
    def from_segments(cls, rec: Recording, events: Sequence[Events], fits: Optional[Sequence[PulseFits]] = None,
                      only: Optional[Dict[int, Sequence[int]]] = None, segments: Optional[Sequence[int]] = None,
                      window_ms: Union[Tuple[float, float], None] = None, post_taus: float = 7.0, pre_ms: float = 40.0,
                      baseline: str = "median", amplitude: str = "peak", weights: str = "amplitude",
                      align_s: float = 0.002, quantiles: Sequence[float] = (0.0, 1.0),
                      max_pulses: Optional[int] = None, keep_ms: Optional[Sequence[float]] = None,
                      taper_ms: float = 4.0, refine: int = 1, noise_psd: Optional[np.ndarray] = None,
                      verbose: bool = True) -> PeakLayout:
        """ONE template from the pulses of SEVERAL segments (e.g. the 10 best of 24 hours):

            fits_24h = fit_segments(rec, events_24h)
            best = best_of(fits_24h, 10, max_shape_dev=0.3)              # {segment: [events]}
            peak = PeakLayout.from_segments(rec, events_24h, fits_24h, only=best, baseline="fit",
                                            amplitude="fit", weights="snr2", refine=3, noise_psd=psd)

        events: pretrigger.run(rec) (it knows its segments), or a list with events[k] of segment segments[k]; fits: the
        PulseFits of the segments (fit_segments; matched by fits.segment); only: {segment: event numbers} (best_of),
        None = every isolated event of every segment. Every pulse is cut from its own segment, but all are aligned
        against the COMMON template, so `refine` works as with one segment. The rest as PeakLayout; the result is
        a normal PeakLayout, with segment_index telling where each pulse comes from."""
        from .pretrigger import segments_of
        ids = segments_of(rec, events, segments)
        ev_by = dict(zip(ids, events))
        if only is not None:
            ids = [i for i in ids if i in only and len(only[i])]           # only the segments that contribute
        only_by = None if only is None else {int(i): np.asarray(only[i], dtype=int) for i in ids}
        fits_by = None if fits is None else {int(f.segment): f for f in fits}
        obj = cls.__new__(cls)
        obj._setup({i: rec.segment(i) for i in ids}, {i: ev_by[i] for i in ids}, fits_by, only_by, window_ms,
                   post_taus, pre_ms, baseline, amplitude, weights, align_s, quantiles, max_pulses, keep_ms,
                   taper_ms, refine, noise_psd, 0.25, verbose)
        return obj

    def _setup(self, segs: Dict[int, Any], events: Dict[int, Events], fits: Optional[Dict[int, PulseFits]],
               only: Optional[Dict[int, np.ndarray]], window_ms: Union[Tuple[float, float], int, None],
               post_taus: float, pre_ms: float, baseline: str, amplitude: str, weights: str, align_s: float,
               quantiles: Sequence[float], max_pulses: Optional[int], keep_ms: Optional[Sequence[float]],
               taper_ms: float, refine: int, noise_psd: Optional[np.ndarray], pre_fraction: float,
               verbose: bool) -> None:
        for name, value, allowed in (("baseline", baseline, ("median", "fit")), ("amplitude", amplitude, ("peak", "fit")),
                                     ("weights", weights, ("equal", "amplitude", "amplitude2", "snr2"))):
            if value not in allowed:
                raise ValueError(f"{name}={value!r}: use one of {allowed}")
        if fits is None and (window_ms is None or baseline == "fit" or amplitude == "fit"):
            raise ValueError("window_ms=None, baseline='fit' and amplitude='fit' need the fits (fit_pulses)")
        if not segs:
            raise ValueError("no segment to take pulses from")
        seg = next(iter(segs.values()))
        for s in segs.values():
            if s.rate != seg.rate or s.volts_per_code != seg.volts_per_code:
                raise ValueError(f"segment {s.index}: rate / volts_per_code differ from segment {seg.index}")
        self.seg = seg                                       # the first segment: rate, volts_per_code, name
        self._segs, self._events, self._fits, self._only = segs, events, fits, only
        self.segments = list(segs)                           # the segments the pulses come from
        # one segment: the Events / PulseFits / event numbers given; several: dicts {segment: ...}
        one = len(segs) == 1
        self.events: Any = next(iter(events.values())) if one else events
        self.fits: Any = (next(iter(fits.values())) if one and fits else fits)
        self.only: Any = (next(iter(only.values())) if one and only else only)
        self.name = seg.name if one else f"{seg.name}, {len(segs)} segments"
        self.baseline_mode, self.amplitude_mode, self.weights_mode = baseline, amplitude, weights
        self._fit_row: Dict[Tuple[int, int], int] = {} if fits is None else \
            {(int(sg), int(e)): r for sg, f in fits.items() for r, e in enumerate(f.index) if f.ok[r]}

        # the window [ms] -> samples
        self.window_from = ""
        if window_ms is None:
            assert fits is not None
            keys = [(sg, int(e)) for sg in segs
                    for e in (only.get(sg, []) if only is not None else (fits[sg].index if sg in fits else []))]
            taus = [float(np.max(fits[k[0]].params[self._fit_row[k], 3:6])) for k in keys if k in self._fit_row]
            if not taus:
                raise ValueError("no converged fit among the template events: give window_ms")
            slowest = float(np.median(taus))
            window_ms = (float(pre_ms), post_taus * slowest * 1e3)
            self.window_from = f" = {post_taus:g} x the slowest tau ({slowest * 1e3:.1f} ms, median of {len(taus)} fits)"
        if isinstance(window_ms, (int, np.integer)):                    # legacy: a length in samples
            n = int(window_ms)
            self.pre, self.nsl = int(pre_fraction * n), n
        else:
            self.pre = seg.s2n(window_ms[0] * 1e-3)
            self.nsl = self.pre + seg.s2n(window_ms[1] * 1e-3)
        self.window_ms = (self.pre / seg.rate * 1e3, (self.nsl - self.pre) / seg.rate * 1e3)
        self.align = max(1, seg.s2n(align_s))
        self.quantiles, self.max_pulses = quantiles, max_pulses
        self.keep_ms, self.taper_ms, self.refine, self.verbose = keep_ms, taper_ms, refine, verbose
        self.noise_psd = None if noise_psd is None else np.asarray(noise_psd, dtype=np.float64)
        if self.noise_psd is not None and 2 * (len(self.noise_psd) - 1) < self.nsl:
            raise ValueError(f"noise_psd is for windows of {2 * (len(self.noise_psd) - 1)} samples, shorter than this "
                             f"window ({self.nsl}): use a noise window at least as long")
        self.template_fit: np.ndarray = np.empty(0)     # filled by fit_template()
        self.fit_result: Dict[str, Any] = {}
        self.freq: np.ndarray = np.empty(0)            # filled by compute_spectra()
        self.spectra: np.ndarray = np.empty((0, 0))
        self.pulses_raw: np.ndarray = np.empty((0, self.nsl), dtype=seg.codes.dtype)   # filled by build()
        self.baselines: np.ndarray = np.empty(0)
        self.event_index: np.ndarray = np.empty(0, dtype=int)   # event number (into its Events) of every kept pulse
        self.segment_index: np.ndarray = np.empty(0, dtype=int)  # segment of every kept pulse
        self.n_eff: float = float("nan")               # effective number of pulses in the weighted average
        self.build()

    # ------------------------------------------------------------------------------------------------ helpers
    def _from_fits(self, sg: np.ndarray, ev: np.ndarray, what: str) -> np.ndarray:
        """Fitted baseline or amplitude of the pulses (segment sg, event ev), in volts (differences, as
        seg.window); NaN if not fitted."""
        out = np.full(len(ev), np.nan)
        if self._fits is None:
            return out
        for i, (s, e) in enumerate(zip(sg, ev)):
            r = self._fit_row.get((int(s), int(e)))
            if r is not None:
                f = self._fits[int(s)]
                v = f.params[r, -1] if what == "baseline" else f.amplitude[r]
                out[i] = v * self.seg.volts_per_code
        return out

    def _base(self, w: np.ndarray, sg: np.ndarray, ev: np.ndarray) -> np.ndarray:
        """Baseline of each window [V]: the fitted one (baseline='fit', where available) or the median before the peak."""
        med = np.median(w[:, :max(1, self.pre // 2)], axis=1)
        if self.baseline_mode == "fit":
            fb = self._from_fits(sg, ev, "baseline")
            return np.where(np.isfinite(fb), fb, med)
        return med

    def _amps(self, w: np.ndarray, sg: np.ndarray, ev: np.ndarray) -> np.ndarray:
        """Amplitude of each (baseline-removed) window [V]: its sample at the peak, or the fitted amplitude."""
        peak = w[:, self.pre].astype(np.float64)
        if self.amplitude_mode == "fit":
            fa = self._from_fits(sg, ev, "amplitude")
            return np.where(np.isfinite(fa), fa, peak)
        return peak

    def _weights(self, amps: np.ndarray, sg: np.ndarray, ev: np.ndarray) -> np.ndarray:
        if self.weights_mode == "equal":
            return np.ones(len(amps))
        if self.weights_mode == "amplitude":
            return amps.copy()
        if self.weights_mode == "amplitude2":
            return amps ** 2
        sig = np.array([self._events[int(s)].sigma[int(e)] for s, e in zip(sg, ev)], dtype=np.float64)
        return (amps / (sig * self.seg.volts_per_code)) ** 2

    def _average(self, pulses: np.ndarray, amps: np.ndarray, sg: np.ndarray, ev: np.ndarray) -> np.ndarray:
        """Weighted mean of the normalised pulses (pulse_i / A_i), then peak = 1."""
        w = self._weights(amps, sg, ev)
        tpl = (w[:, None] * pulses.astype(np.float64) / amps[:, None]).sum(axis=0) / w.sum()
        self.n_eff = float(w.sum() ** 2 / np.sum(w ** 2))
        return tpl / tpl[self.pre]

    # ------------------------------------------------------------------------------------------------ build
    def build(self) -> None:
        nsl, pre, a = self.nsl, self.pre, self.align
        room = a * (1 + self.refine)                                    # each alignment step may move a pulse by +- a
        ps, evs, sgs = [], [], []
        n_events = n_iso = 0
        for si, seg in self._segs.items():
            events = self._events[si]
            order = np.argsort(events.peaks, kind="stable")              # event numbers in time order
            p = np.asarray(events.peaks)[order]
            # 1) isolated pulses that fit in the segment
            d_prev = np.diff(p, prepend=-10 ** 12)
            d_next = np.diff(p, append=10 ** 12)
            ok = (d_prev > nsl) & (d_next > nsl) & (p - pre - room >= 0) & (p - pre + nsl + room <= seg.n_samples)
            n_events, n_iso = n_events + len(p), n_iso + int(ok.sum())
            if self._only is not None:                                  # only the allowed events (e.g. clean fits)
                ok &= np.isin(order, self._only.get(si, []))
            # 2) align each pulse on its raw maximum
            ps += [q - a + int(np.argmax(seg.codes[q - a:q + a + 1])) for q in p[ok]]
            evs += list(order[ok])
            sgs += [si] * int(ok.sum())
        p, ev, sgi = np.array(ps, dtype=np.int64), np.array(evs, dtype=int), np.array(sgs, dtype=int)
        n_only = sum(len(v) for v in self._only.values()) if self._only is not None else 0
        log(WHO, f"{self.name}: window -{self.window_ms[0]:.1f} .. +{self.window_ms[1]:.1f} ms around the peak"
                 f"{self.window_from} = {nsl} samples", self.verbose)
        log(WHO, f"  {n_events} events, {n_iso} isolated (no other event within {nsl / self.seg.rate * 1e3:.0f} ms) "
                 f"and inside the recording"
                 + (f"; {len(p)} of them in `only` ({n_only} allowed)" if self._only is not None else ""),
            self.verbose)
        if len(p) == 0:
            raise ValueError("no isolated pulse: shorten the window or check the events")

        with Step(WHO, f"cut and align {len(p)} pulses", self.verbose) as st:
            # 3) windows in volts with the baseline removed, and the amplitude of each
            w = self._cut(p, sgi, ev)
            amps = self._amps(w, sgi, ev)

            # amplitude selection
            lo, hi = np.quantile(amps, self.quantiles)
            sel = (amps >= lo) & (amps <= hi)
            if self.max_pulses is not None and sel.sum() > self.max_pulses:
                largest = np.argsort(np.where(sel, amps, -np.inf))[::-1][:self.max_pulses]
                sel = np.zeros_like(sel)
                sel[largest] = True
            self.positions, self.amps = p[sel], amps[sel]
            self.event_index, self.segment_index = ev[sel], sgi[sel]
            self.pulses = w[sel].astype(np.float32)
            st.arrays(self.pulses)
        log(WHO, f"  kept {len(self.amps)} pulses, amplitude {self.amps.min() * 1e3:.2f}..{self.amps.max() * 1e3:.2f} mV "
                 f"(median {np.median(self.amps) * 1e3:.2f} mV); baseline: {self.baseline_mode}, amplitude: "
                 f"{self.amplitude_mode}" + (f"; from segments {sorted(set(self.segment_index.tolist()))}"
                                             if len(self._segs) > 1 else ""), self.verbose)

        # 4) template: weighted average of the normalised pulses, peak = 1
        sg, ev = self.segment_index, self.event_index
        tpl = self._average(self.pulses, self.amps, sg, ev)
        for it in range(self.refine):                                    # re-align on the whole pulse, rebuild
            how = "the optimum filter" if self.noise_psd is not None else "cross-correlation"
            with Step(WHO, f"re-align by {how}, pass {it + 1}", self.verbose):
                new = self._realign(self.positions, tpl)
                moved = np.mean(new != self.positions)
                self.positions = new
                w = self._cut(new, sg, ev)
                self.amps = self._amps(w, sg, ev)
                self.pulses = w.astype(np.float32)
                tpl = self._average(self.pulses, self.amps, sg, ev)
            log(WHO, f"  {moved * 100:.0f}% of the pulses moved", self.verbose)
        log(WHO, f"  weights: {self.weights_mode} -> {self.n_eff:.1f} pulses effectively count "
                 f"(of {len(self.amps)})", self.verbose)
        self.template_raw = tpl
        # the same windows as raw codes (final positions), and the baseline that was subtracted from each [codes]
        self.pulses_raw = self._cut_raw(self.positions, sg)
        raw_v = self.pulses_raw.astype(np.float64) * self.seg.volts_per_code
        self.baselines = self._base(raw_v, sg, ev) / self.seg.volts_per_code
        self.template = self.template_raw * self._cut_mask() if self.keep_ms else self.template_raw.copy()
        self.template /= self.template[pre]
        self.report()

    def _cut(self, positions: np.ndarray, sg: np.ndarray, ev: np.ndarray) -> np.ndarray:
        """Windows of nsl samples with the maximum at `pre`, in volts, baseline removed (fitted or median, see
        `baseline`). sg, ev: the segment and event number of each window."""
        w = np.array([self._segs[int(s)].window(q - self.pre, self.nsl, volts=True) for q, s in zip(positions, sg)])
        return w - self._base(w, sg, ev)[:, None]

    def _cut_raw(self, positions: np.ndarray, sg: np.ndarray) -> np.ndarray:
        """Windows of nsl samples with the maximum at `pre`, raw codes in the file's data type (no conversion)."""
        return np.array([np.asarray(self._segs[int(s)].codes[q - self.pre:q - self.pre + self.nsl])
                         for q, s in zip(positions, sg)])

    def _realign(self, positions: np.ndarray, tpl: np.ndarray) -> np.ndarray:
        """Shift every pulse (within +- align) to where the optimum filter (if noise_psd was given) or the plain
        correlation with the template is largest. All pulses against the same template, whatever their segment."""
        a, out, sg = self.align, [], self.segment_index
        if self.noise_psd is not None:
            from .optimum_filter import OptimumFilter
            of = OptimumFilter(tpl, self.noise_psd, self.seg.rate, verbose=False)   # tpl zero-padded if shorter
            _, lags = of.amplitude_search(self._cut(positions, sg, self.event_index), a / self.seg.rate)
            return positions + lags                                      # positive lag = pulse later than the template
        for q, s in zip(positions, sg):
            win = self._segs[int(s)].window(q - self.pre - a, self.nsl + 2 * a, volts=True)
            win -= np.median(win[:max(1, self.pre // 2)])
            out.append(q - a + int(np.argmax(np.correlate(win, tpl, "valid"))))   # 2a + 1 lags
        return np.array(out)

    def _cut_mask(self) -> np.ndarray:
        """1 inside [peak - before, peak + after], 0 outside, with cosine edges of taper_ms."""
        assert self.keep_ms is not None, "_cut_mask is only called when keep_ms is set"
        before, after = (self.seg.s2n(t * 1e-3) for t in self.keep_ms)
        taper = max(1, self.seg.s2n(self.taper_ms * 1e-3))
        i = np.arange(self.nsl) - self.pre                              # samples from the peak
        m = np.ones(self.nsl)
        rise = (i < -before) & (i >= -before - taper)
        fall = (i > after) & (i <= after + taper)
        m[i < -before - taper] = 0
        m[i > after + taper] = 0
        m[rise] = 0.5 * (1 - np.cos(np.pi * (i[rise] + before + taper) / taper))
        m[fall] = 0.5 * (1 + np.cos(np.pi * (i[fall] - after) / taper))
        return m

    def shape_correlation(self) -> np.ndarray:
        """Correlation of every kept pulse with the template, over the part where the template is non-zero.
        Real pulses of one shape give values near 1; noise excursions picked up as "events" give much less."""
        m = np.abs(self.template) > 1e-3
        p = self.pulses[:, m].astype(np.float64)
        t = self.template[m]
        p -= p.mean(axis=1, keepdims=True)
        t = t - t.mean()
        with np.errstate(all="ignore"):                                # some BLAS builds raise spurious FP warnings
            return (p @ t) / (np.linalg.norm(p, axis=1) * np.linalg.norm(t))

    def report(self) -> None:
        rate, t = self.seg.rate, self.template
        above = np.flatnonzero(t >= 0.5)
        fwhm = (above[-1] - above[0] + 1) / rate * 1e3 if len(above) else float("nan")
        i10, i90 = np.flatnonzero(t[:self.pre + 1] < 0.1), np.flatnonzero(t[:self.pre + 1] < 0.9)
        rise = (i90[-1] - i10[-1]) / rate * 1e3 if len(i10) and len(i90) else float("nan")
        tail = np.flatnonzero(t[self.pre:] < 1 / np.e)
        decay = tail[0] / rate * 1e3 if len(tail) else float("nan")
        log(WHO, f"  template: peak at {self.pre / rate * 1e3:.1f} ms of {self.nsl / rate * 1e3:.1f} ms, "
                 f"rise 10-90% {rise:.2f} ms, FWHM {fwhm:.2f} ms, 1/e decay {decay:.2f} ms"
                 + (f", cut to -{self.keep_ms[0]}/+{self.keep_ms[1]} ms" if self.keep_ms else ""), self.verbose)
        c = self.shape_correlation()
        log(WHO, f"  shape check: correlation with the template, median {np.median(c):.2f}; "
                 f"{np.mean(c > 0.9) * 100:.0f}% of the pulses above 0.9", self.verbose)
        if np.median(c) < 0.8:
            log(WHO, "  WARNING: most 'pulses' do not look like the template. The events may be mostly noise "
                     "excursions: raise the pre-trigger k or restrict the amplitude range (quantiles).", self.verbose)

    # ------------------------------------------------------------------------------------------------ spectra
    def fit_template(self, window_ms: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
        """Fit the averaged pulse (template_raw) with Eq. 36 (pulse_fit.fit_window: both seeds, least squares) and
        evaluate the fit on the SAME grid, normalised to peak 1 -> template_fit (noise-free).

        Decides with the residual average - fit, over the pulse (t0 .. t0 + 3 x the slowest tau), against the noise of the average
        (its robust sigma before the pulse):
            rms ratio ~1      the residual is noise: the fit has the true shape without the leftover noise
            rms ratio >> 1    structure the model misses: keep the average (template) for the filter
        window_ms: (before, after) the peak to fit [ms]; default the whole window. Returns the numbers; also kept
        in self.fit_result."""
        from .pulse_fit import PARAMS, fit_window, pulse_model, pulse_region
        n, pre, rate = self.nsl, self.pre, self.seg.rate
        t = (np.arange(n) - pre) / rate                                  # seconds from the template peak
        y = np.asarray(self.template_raw, dtype=np.float64)
        rb = y[:max(1, pre // 2)]
        noise = float(1.4826 * np.median(np.abs(rb - np.median(rb)))) or float(np.std(rb)) or 1e-6
        m = np.ones(n, bool) if window_ms is None else (t >= -window_ms[0] * 1e-3) & (t <= window_ms[1] * 1e-3)
        f = fit_window(t[m], y[m], rate, noise, seed="both")
        if "params" not in f:
            raise RuntimeError("the fit of the averaged pulse failed")
        p = f["params"]
        model = pulse_model(t, *p) - p[-1]                               # on the whole grid, baseline removed
        self.template_fit = model / model.max()
        res = (y - p[-1]) / model.max() - self.template_fit             # both normalised to peak 1
        during = pulse_region(t, p)                                      # t0 .. t0 + 3 x the slowest tau
        ratio = float(np.sqrt(np.mean(res[during] ** 2)) / noise) if during.any() else np.nan
        self.fit_result = dict(params=dict(zip(PARAMS, p)), residual=res, noise=noise, rms_ratio=ratio,
                               tau_M=int(np.argmax(self.template_fit)), seed=f["seed"], chi2_red=f["chi2_red"])
        verdict = ("the residual is noise-like: the fit is a good noise-free template" if ratio < 1.5 else
                   "the residual has STRUCTURE (model mismatch): prefer the average for the filter, or compare both")
        log(WHO, f"  fit of the average (Eq. 36): rise {p[3] * 1e3:.2f} ms, tau_n {p[4] * 1e3:.2f} ms, "
                 f"A_t/H {p[2] / p[1]:.3f}, tau_t {p[5] * 1e3:.1f} ms; peak at sample {self.fit_result['tau_M']} "
                 f"(average: {pre})", self.verbose)
        log(WHO, f"  residual average - fit over the pulse: rms {ratio:.2f} x the noise of the average -> {verdict}",
            self.verbose)
        return self.fit_result

    def compute_spectra(self) -> Tuple[np.ndarray, np.ndarray]:
        """Amplitude spectrum of every kept pulse, |FFT| * dt [V/Hz]. Stores and returns (freq, spectra)."""
        dt = 1 / self.seg.rate
        with Step(WHO, f"spectra of {len(self.amps)} pulses", self.verbose) as st:
            self.freq = np.fft.rfftfreq(self.nsl, dt)
            self.spectra = np.abs(np.fft.rfft(self.pulses.astype(np.float64), axis=1)) * dt
            st.arrays(self.spectra)
        return self.freq, self.spectra

    def template_psd(self, amplitude: Optional[float] = None) -> np.ndarray:
        """Power spectrum of the template scaled to `amplitude` volts (default: the median pulse), one-sided V^2/Hz.
        Same convention as the noise PSD, so the two can be drawn on the same axes."""
        a = np.median(self.amps) if amplitude is None else amplitude
        dt, T = 1 / self.seg.rate, self.nsl / self.seg.rate
        return 2 * np.abs(np.fft.rfft(a * self.template) * dt) ** 2 / T

    def __repr__(self) -> str:
        return f"PeakLayout({self.name!r}, nsl={self.nsl}, {len(self.amps)} pulses)"
