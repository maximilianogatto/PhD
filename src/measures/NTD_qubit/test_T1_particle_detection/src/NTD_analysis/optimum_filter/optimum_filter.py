"""Optimum (matched) filter: the best linear estimate of a pulse amplitude, from a template and the noise spectrum.

Model: every window is  x(t) = A * s(t - t0) + n(t), with a known shape s (the template, peak = 1), an unknown
amplitude A and noise n of power spectrum P(f). The minimum-variance linear estimate of A weights each frequency by
signal over noise power (Gatti-Manfredi; Ferreiro Iachellini's thesis Eq. 4.11):

    H(f) = conj(S(f)) / P(f)            A = sum_f Re[H(f) X(f)] / sum_f |S(f)|^2 / P(f)

so a template of amplitude A returns exactly A (the output is in volts). Choices, as in ntd_optimal_filter.ipynb:
  * DC bin = 0: the baseline offset carries no pulse information;
  * frequencies above f_max are dropped, where f_max holds `info_fraction` of the total information |S|^2/P: above
    it S/P is a ratio of two tiny numbers and only adds artefacts;
  * optional low cut f_min: frequencies 0 < f <= f_min are dropped too. Below a few Hz the noise (drifts, 1/f, the
    pulse-tube comb) changes from hour to hour; a filter tuned to its AVERAGE shape there does worse on new data than
    its expected resolution. The amplitude stays unbiased (K is normalised over the band kept).

Expected resolution (noise only), for N samples at spacing dt:
    sigma_A = sqrt( N / (4 dt sum_f |S(f)|^2 / P(f)) )
`resolution_from()` measures the same thing on real noise windows; the two should agree within a few percent.

The template and the noise PSD MUST have the same window length and sampling rate (they are combined bin by bin).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from scipy.signal import fftconvolve, find_peaks

from .parallel import thread_map
from .report import Step, log

if TYPE_CHECKING:
    from .recording import Recording, SegmentLike

WHO = "OptimumFilter"


@dataclass
class FilteredStream:
    """The optimum-filter output along a segment: values[i] = the amplitude [V] of a template-shaped pulse whose PEAK is
    at sample `first + i` of the segment (the filter applied to the window around it). On pure noise it scatters
    with the filter resolution `sigma`; a pulse gives a peak whose height is its amplitude and whose position is
    its time. Same numbers as OptimumFilter.amplitude on the window cut there, for every sample."""
    values: np.ndarray            # float32 [V]
    first: int                    # segment sample of values[0]
    rate: float
    segment: int                  # index of the segment in its recording
    sigma: float                  # filter resolution [V] (measured on noise if known, else expected)
    name: str = ""
    params: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.values)

    @property
    def samples(self) -> np.ndarray:
        """Segment sample of every value (the pulse-peak time)."""
        return self.first + np.arange(len(self.values))

    @property
    def times_s(self) -> np.ndarray:
        return self.samples / self.rate

    def at(self, peaks: np.ndarray, search_s: float = 0.002) -> Tuple[np.ndarray, np.ndarray]:
        """Amplitude [V] and peak sample of the filter output within +- search_s of each given sample (e.g. the
        pre-trigger events.peaks): the filter's own amplitude and time for those events. NaN outside the range."""
        m = max(1, int(round(search_s * self.rate)))
        amp, pos = np.full(len(peaks), np.nan), np.full(len(peaks), -1, dtype=np.int64)
        for j, p in enumerate(np.asarray(peaks, dtype=np.int64)):
            a, b = p - m - self.first, p + m + 1 - self.first
            if a < 0 or b > len(self.values):
                continue
            k = a + int(np.argmax(self.values[a:b]))
            amp[j], pos[j] = float(self.values[k]), self.first + k
        return amp, pos

    def local_sigma(self, window_s: float = 5.0, block_s: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """The noise level of the filter output along the segment: the std of every block_s block, then the running
        median over window_s (a pulse raises one block, which the median ignores; a noisy period lasts many blocks
        and raises it). Returns (block centres [index into values], sigma of each block [V])."""
        from scipy.ndimage import median_filter
        w = max(1, int(block_s * self.rate))
        nb = len(self.values) // w
        if nb < 1:
            return np.array([len(self.values) / 2]), np.array([float(np.std(self.values))])
        bs = self.values[:nb * w].reshape(nb, w).std(axis=1).astype(np.float64)
        m = max(1, int(round(window_s / block_s)))
        bs = median_filter(bs, size=m + (m % 2 == 0), mode="nearest")
        return (np.arange(nb) + 0.5) * w, bs

    def triggers(self, k: float = 5.0, distance_s: Optional[float] = None, local: bool = True,
                 window_s: float = 5.0, block_s: float = 0.5, mirror: bool = False,
                 blocks: Optional[Tuple[np.ndarray, np.ndarray]] = None, veto: Optional[np.ndarray] = None,
                 scheme: str = "window", burst: Optional[Tuple[float, float]] = (0.12, 2.0), burst_s: float = 0.1
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Events found ON THE FILTERED SIGNAL: peaks of the output above k * sigma.

        k           threshold in units of the noise of the filter output
        local       True: sigma = the LOCAL noise of the output (local_sigma: follows noisy periods); False: the
                    filter resolution self.sigma (one number, from the quiet noise windows)
        distance_s  dead time: of two peaks closer than this only the higher counts. Default: the filter window
                    (N samples): a pulse makes the output ring for about a window around it, and those side lobes
                    must not count as triggers
        mirror      True: the same search on -output. Pulses only go up, so what is found there is noise: the
                    expected number of noise triggers at this threshold (as the pre-trigger's mirror test).
                    Within one dead time of a real trigger nothing counts: there -output holds the negative side
                    lobes of the pulse (~20 % of it), which are not noise
        blocks      local_sigma() already computed (centres, sigma): not computed again
        veto        mirror only: the real triggers already found (segment samples): not searched again
        scheme      "window" (default): the thesis algorithm (4.3.1): the first sample above threshold opens a window of
                    N/2 samples; the maximum in it is the trigger (position and amplitude); the search goes on after the
                    window. "peaks": the largest peak of every dead time (find_peaks, distance = distance_s), which also
                    drops small pulses on both sides of a big one
        burst       (frac, sigmas) or None. Noise-burst veto, the thesis's baseline-rms cut on the filtered signal: the
                    robust scatter (MAD) of the output within +- burst_s of the trigger must not exceed what the pulse
                    itself explains: excess = sqrt(MAD^2 - sigma^2) <= max(frac * amplitude, sigmas * sigma). A pulse
                    rings at <= ~8 % of its height around it; a burst of noise scatters over its whole length at
                    ~20 % or more of the 'amplitude' it fakes (seg 0, 486.8 s: 21 %)
        Returns (segment samples, amplitudes [V], sigma at each trigger [V])."""
        v = -self.values if mirror else self.values
        n_win = int(self.params.get("N", 1))
        distance = max(1, int((distance_s if distance_s is not None else n_win / self.rate) * self.rate))
        if local:
            centres, bs = blocks if blocks is not None else self.local_sigma(window_s, block_s)
            floor = float(bs.min())
        else:
            floor = self.sigma
        if scheme == "peaks":
            pk, props = find_peaks(v, height=k * floor, distance=distance)  # candidates above the lowest threshold
            hts = props["peak_heights"].astype(np.float64)
            sig = np.interp(pk, centres, bs) if local else np.full(len(pk), self.sigma)
            keep = hts >= k * sig                                       # above the threshold where they are
        elif scheme == "window":
            cand = np.flatnonzero(v >= k * floor)                       # samples above the lowest threshold
            if local and len(cand):
                cand = cand[v[cand] >= k * np.interp(cand, centres, bs)]  # ... and above it where they are
            elif len(cand):
                cand = cand[v[cand] >= k * self.sigma]
            width = max(1, n_win // 2)                                  # thesis: window of N/2 from the first crossing
            pk_l, j = [], 0
            while j < len(cand):
                a = int(cand[j])
                pk_l.append(a + int(np.argmax(v[a:a + width])))
                j = int(np.searchsorted(cand, a + width))               # continue after the window
            pk = np.asarray(pk_l, dtype=np.int64)
            hts = v[pk].astype(np.float64) if len(pk) else np.zeros(0)
            sig = np.interp(pk, centres, bs) if local else np.full(len(pk), self.sigma)
            keep = np.ones(len(pk), dtype=bool)
        else:
            raise ValueError(f"scheme must be 'window' or 'peaks', not {scheme!r}")
        if burst is not None and len(pk):
            frac, nsig = burst
            half = max(1, int(burst_s * self.rate))
            sg = float(np.median(self.local_sigma(window_s, block_s)[1])) if blocks is None else float(np.median(blocks[1]))
            for i in np.flatnonzero(keep):
                w = v[max(0, pk[i] - half):pk[i] + half + 1]
                mad = 1.4826 * float(np.median(np.abs(w - np.median(w))))
                excess = np.sqrt(max(mad * mad - sg * sg, 0.0))
                if excess > max(frac * hts[i], nsig * sg):
                    keep[i] = False
        if mirror:
            # the filter output of a pulse has NEGATIVE side lobes (~20 % of the peak, ~10 ms before it: the notches
            # of the noise lines make it ring). On -output they look like triggers of 0.2 x the pulse; they are
            # pulses, not noise. So the mirror search ignores everything within one dead time of a real trigger.
            real = (veto if veto is not None else
                    self.triggers(k, distance_s, local, window_s, block_s, blocks=blocks, scheme=scheme, burst=burst, burst_s=burst_s)[0]) - self.first
            if len(real):
                j = np.searchsorted(real, pk)                           # the real triggers either side of each peak
                left, right = real[np.clip(j - 1, 0, len(real) - 1)], real[np.clip(j, 0, len(real) - 1)]
                keep &= np.minimum(np.abs(pk - left), np.abs(pk - right)) > distance
        return self.first + pk[keep], hts[keep], sig[keep]


@dataclass
class FilterResult:
    """What OptimumFilter.apply keeps of one filtered segment (the filtered stream itself is not kept: 360 MB per
    hour). Samples are segment samples; amplitudes and sigmas in volts."""
    segment: int                  # index of the segment
    rate: float
    k: float                      # trigger threshold [local sigma of the output]
    sigma: float                  # resolution of this segment: median of the local sigma of the output [V]
    amplitudes: np.ndarray        # filter amplitude of every given event (NaN: too close to an edge) [V]
    positions: np.ndarray         # where the filter puts each event [sample]
    trig_samples: np.ndarray      # triggers on the filtered signal
    trig_amps: np.ndarray
    trig_sigma: np.ndarray        # local sigma at each trigger [V]
    mirror_samples: np.ndarray    # the same search on -output (noise only; pulse side lobes vetoed)
    mirror_amps: np.ndarray

    def events_of(self, events: Any, volts_per_code: float) -> Any:
        """The given Events with heights = the filter amplitudes, the mirror triggers as false_*, the local sigma and
        k: the same histograms as the pre-trigger (plot_heights)."""
        from dataclasses import replace
        return replace(events, heights=self.amplitudes / volts_per_code,
                       sigma=np.full(len(events), self.sigma / volts_per_code),
                       false_peaks=self.mirror_samples, false_heights=self.mirror_amps / volts_per_code,
                       params={**events.params, "k": self.k})

    def triggers(self, volts_per_code: float) -> Any:
        """The triggers on the filtered signal as Events (heights in codes; mirror triggers as false_*)."""
        from .pretrigger import Events
        t = self.trig_samples
        return Events(peaks=t, heights=self.trig_amps / volts_per_code, widths=np.zeros(len(t)),
                      left=t.astype(float), right=t.astype(float), sigma=self.trig_sigma / volts_per_code,
                      rate=self.rate, n_false=len(self.mirror_samples), params={"k": self.k},
                      false_peaks=self.mirror_samples, false_heights=self.mirror_amps / volts_per_code)


class FilterResults(List[FilterResult]):
    """OptimumFilter.apply on a whole recording: one FilterResult per segment, together with the Events they were
    measured on, so the results come out as the same objects the pre-trigger gives (heights in codes, one Events per
    segment) and every plot works on them as on the pre-trigger events:

        res = of.apply(rec, events, k=8)
        plot_heights(res.events(), rec)        # the pre-trigger events, height = their filter amplitude
        plot_heights(res.triggers(), rec)      # the triggers on the filtered signal (mirror: the noise ones)
        res.sigma, res.segments, res.of(7)     # resolution per segment [V], which segments, the result of segment 7
    """

    def __init__(self, results: Sequence[FilterResult], events: Sequence[Any], volts_per_code: float):
        super().__init__(results)
        self.input_events = list(events)
        self.volts_per_code = float(volts_per_code)

    @property
    def segments(self) -> List[int]:
        return [r.segment for r in self]

    @property
    def sigma(self) -> np.ndarray:
        """Resolution of every segment: median local sigma of the filter output [V]."""
        return np.array([r.sigma for r in self])

    def of(self, segment: int) -> FilterResult:
        return self[self.segments.index(int(segment))]

    def events(self) -> Any:
        """The pre-trigger events (SegmentEvents) with heights = their filter amplitudes, the mirror triggers of the
        filtered signal as false_*, sigma and k of the filter: plot_heights(res.events(), rec)."""
        from .pretrigger import SegmentEvents
        if any(e is None for e in self.input_events):
            raise ValueError("apply() was called without events: only triggers() is available")
        return SegmentEvents([r.events_of(e, self.volts_per_code) for r, e in zip(self, self.input_events)],
                             self.segments)

    def triggers(self) -> Any:
        """The triggers on the filtered signal (SegmentEvents, heights in codes; mirror triggers as false_*)."""
        from .pretrigger import SegmentEvents
        return SegmentEvents([r.triggers(self.volts_per_code) for r in self], self.segments)

    def largest_triggers(self, n: int = 10) -> List[Tuple[int, int]]:
        """The n largest triggers on the filtered signal, all segments: [(segment, sample), ...], largest first."""
        rows = [(float(a), r.segment, int(t)) for r in self for a, t in zip(r.trig_amps, r.trig_samples)]
        rows.sort(key=lambda x: -x[0])
        return [(s, t) for _, s, t in rows[:n]]

    def filter_only(self, n: Optional[int] = 10, tol_ms: float = 3.0) -> List[Tuple[int, int]]:
        """Triggers of the filter with NO pre-trigger event within tol_ms: what the filter finds that the raw search
        missed. The n largest ([(segment, sample), ...]; n=None: all of them)."""
        rows = []
        for r, e in zip(self, self.input_events):
            peaks = np.sort(np.asarray(e.peaks)) if e is not None and len(e) else np.zeros(0, dtype=np.int64)
            tol = tol_ms * 1e-3 * r.rate
            for a, t in zip(r.trig_amps, r.trig_samples):
                j = np.searchsorted(peaks, t)
                near = [abs(int(peaks[i]) - int(t)) for i in (j - 1, j) if 0 <= i < len(peaks)]
                if not near or min(near) > tol:
                    rows.append((float(a), r.segment, int(t)))
        rows.sort(key=lambda x: -x[0])
        return [(s, t) for _, s, t in (rows if n is None else rows[:n])]

    def report(self) -> None:
        mv = 1e3
        print(f"[{WHO}] filter results, {len(self)} segments (k = {self[0].k:g} x local sigma):")
        print(f"    {'segment':>7} {'events':>6} {'triggers':>8} {'mirror':>6} {'sigma [mV]':>10}")
        for r, e in zip(self, self.input_events):
            print(f"    {r.segment:>7} {len(e) if e is not None else 0:>6} {len(r.trig_samples):>8} "
                  f"{len(r.mirror_samples):>6} {r.sigma * mv:>10.3f}")
        print(f"    {'all':>7} {sum(len(e) for e in self.input_events if e is not None):>6} "
              f"{sum(len(r.trig_samples) for r in self):>8} {sum(len(r.mirror_samples) for r in self):>6} "
              f"{np.median(self.sigma) * mv:>10.3f} (median)")


class OptimumFilter:
    """template      peak-normalised pulse shape, length N (PeakLayout.template)
    noise_psd     one-sided noise PSD in V^2/Hz, length N//2 + 1 (NoiseLayout.psd, computed with the same N)
    rate          sampling rate [S/s]
    info_fraction keep the band that holds this fraction of |S|^2/P
    f_min         drop the frequencies up to this one [Hz] (0: only DC)
    """

    def __init__(self, template: np.ndarray, noise_psd: np.ndarray, rate: float, info_fraction: float = 0.999,
                 f_min: float = 0.0,
                 verbose: bool = True) -> None:
        self.info_fraction = float(info_fraction)
        self.f_min = float(f_min)
        self.sigma_measured: float = float("nan")                      # filled by resolution_from()
        self.metadata: Dict[str, Any] = {}                             # free notes, kept by save()/load()
        self.template = np.asarray(template, dtype=np.float64)
        self.P = np.asarray(noise_psd, dtype=np.float64)
        self.rate, self.dt = float(rate), 1 / float(rate)
        self.verbose = verbose
        # a SHORT template with a LONGER noise PSD: pad the template with zeros at the end up to the PSD's window.
        # Right if the pulse has decayed by the end of the short window (then the true template IS zero after it):
        # the template needs few clean pulses (short windows), the noise gets fine frequency resolution (long ones).
        self.n_template = len(self.template)                            # length before any padding
        n_psd = 2 * (len(self.P) - 1)                                   # window of the PSD (even N)
        if n_psd > self.n_template:
            tail = abs(self.template[-1]) / np.max(np.abs(self.template))
            if tail > 0.02:
                log(WHO, f"  WARNING: the template ends at {100 * tail:.1f}% of its peak: zero-padding cuts the "
                         f"tail; use longer template windows", True)
            self.template = np.r_[self.template, np.zeros(n_psd - self.n_template)]
            log(WHO, f"  template of {self.n_template} samples zero-padded to {n_psd} (the noise PSD's window); "
                     f"it ended at {100 * tail:.1f}% of its peak", verbose)
        self.N = len(self.template)
        if len(self.P) != self.N // 2 + 1:
            raise ValueError(f"noise PSD has {len(self.P)} bins but a template of {self.N} samples needs "
                             f"{self.N // 2 + 1}: build both with the same window length")
        self.freq = np.fft.rfftfreq(self.N, self.dt)
        self.S = np.fft.rfft(self.template)

        # weight of each rfft bin in a sum over the FULL spectrum: the negative frequencies are mirror images
        self.w = np.full(len(self.freq), 2.0)
        self.w[0] = 1.0
        if self.N % 2 == 0:
            self.w[-1] = 1.0

        # information per bin and the band limit
        info = np.abs(self.S) ** 2 / self.P
        info[0] = 0.0
        cum = np.cumsum(info) / info.sum()
        self.f_max: float = float(self.freq[min(int(np.searchsorted(cum, info_fraction)), len(self.freq) - 1)])
        self.band = (self.freq > max(0.0, self.f_min)) & (self.freq <= self.f_max)
        self.info = info

        # the optimum filter, as in Gatti & Manfredi / Mancuso et al. Eq. 1:
        #       H(w) = K * S*(w) / N(w) * exp(-i w tau_M)
        #   S*(w)            conjugate of the template spectrum
        #   N(w)             noise power spectral density (self.P)
        #   exp(-i w tau_M)  phase factor: the filter output y(t) = IFFT(H X) peaks at t = tau_M, the sample where
        #                    the template peaks; the amplitude is read there
        #   K                normalisation: a pulse A * template gives y(tau_M) = A. With numpy's irfft
        #                    (1/N convention) K = N / sum_f |S|^2 / N(w) (over the full spectrum: weight w)
        # Only the band 0 < f <= f_max is kept (H = 0 elsewhere): no DC (the baseline drops out), no bins without
        # information.
        self.tau_M = int(np.argmax(self.template))                       # where the template peaks [sample]
        self.omega = 2 * np.pi * self.freq                               # angular frequency [rad/s]
        self.norm = float(np.sum(self.w * info * self.band))             # sum over the full spectrum of |S|^2 / N(w)
        self.K = self.N / self.norm
        phase = np.exp(-1j * self.omega * self.tau_M * self.dt)          # exp(-i w tau_M), tau_M in seconds
        self.H = np.where(self.band, self.K * np.conj(self.S) / self.P * phase, 0)   # the filter
        self.sigma_theory = float(np.sqrt(self.N / (4 * self.dt * info[self.band].sum())))
        self.report()

    # ------------------------------------------------------------------------------------------------ estimates
    def output(self, windows: np.ndarray) -> np.ndarray:
        """The filter output y(t) = IFFT(H X) of each window, shape (n, N), in volts. For a pulse A * template at the
        template's position it peaks at t = tau_M with value A (circular in t: a window is one period)."""
        x = np.atleast_2d(np.asarray(windows, dtype=np.float64))
        n = x.shape[1]
        if n > self.N:
            raise ValueError(f"windows of {n} samples, the filter has N = {self.N}: cut them to N")
        if n < self.N:
            # SHORTER windows (the pulses of a PeakLayout, when the filter was padded to a longer noise window):
            # continue each one at the level of its own end (median of its last 10%), as the template was continued
            # with zeros. After a decayed pulse that is its baseline, so there is no step at the join.
            end = np.median(x[:, -max(1, n // 10):], axis=1, keepdims=True)
            x = np.concatenate([x, np.broadcast_to(end, (len(x), self.N - n))], axis=1)
        return np.fft.irfft(self.H * np.fft.rfft(x, axis=1), n=self.N, axis=1)

    def amplitude(self, windows: np.ndarray) -> np.ndarray:
        """Amplitude [V] of each window: the filter output at t = tau_M (the pulse exactly where the template has it).

        windows: shape (n, N), or (N,) for one window; in volts; the baseline need not be removed.
        Returns one amplitude per window, shape (n,) (shape (1,) for a single window).
        Use this for windows that are already aligned (PeakLayout.pulses are).
        """
        return self.output(windows)[:, self.tau_M]

    def amplitude_search(self, windows: np.ndarray, search_s: float) -> Tuple[np.ndarray, np.ndarray]:
        """Amplitude [V] at the best lag within +- search_s of each window: returns (amplitudes, lags in samples).

        The search takes the MAXIMUM over lags, and the maximum of noise is positive: on pulse-free windows a +-2 ms
        search returns about +1.4 sigma on average instead of 0. So searching biases small amplitudes upward; keep
        search_s as small as you can, and use amplitude() when the windows are already aligned.
        """
        y = self.output(windows)                       # peaks at tau_M + lag for a pulse `lag` samples later
        m = max(1, int(round(search_s * self.rate)))
        lags = np.arange(-m, m + 1)
        cols = (self.tau_M + lags) % self.N
        best = np.argmax(y[:, cols], axis=1)
        return y[np.arange(len(y)), cols[best]], lags[best]

    def response(self) -> np.ndarray:
        """The filter output y(t) for the template itself. Must be 1 at t = tau_M and maximal there."""
        return self.output(self.template)[0]

    def resolution_from(self, noise_windows: np.ndarray) -> float:
        """Measured resolution: the std of the amplitude the filter reads on pulse-free windows [V]."""
        with Step(WHO, f"filter on {len(noise_windows):,} noise windows", self.verbose):
            a = self.amplitude(noise_windows)
        self.sigma_measured = float(a.std())
        log(WHO, f"  resolution on noise: measured {self.sigma_measured * 1e6:.1f} uV, "
                 f"expected {self.sigma_theory * 1e6:.1f} uV (ratio {self.sigma_measured / self.sigma_theory:.2f}); "
                 f"mean {a.mean() * 1e6:+.1f} uV (should be ~0)", self.verbose)
        return self.sigma_measured

    # ------------------------------------------------------------------------------------------------ streams
    def kernel(self) -> np.ndarray:
        """The filter as N time-domain weights: amplitude of the window x[s:s+N] = sum(kernel * x[s:s+N]).
        With h = IFFT(H) (the impulse response), y(tau_M) = sum_n x[n] h[(tau_M - n) mod N], so
        kernel[n] = h[(tau_M - n) mod N]. It sums to 0 (no DC in H), so the baseline drops out."""
        h = np.fft.irfft(self.H, n=self.N)
        return h[(self.tau_M - np.arange(self.N)) % self.N]

    def filter(self, rec: Union[SegmentLike, Recording], segments: Optional[Sequence[int]] = None,
               start_s: float = 0.0, stop_s: Optional[float] = None, chunk_s: float = 300.0,
               n_workers: Optional[int] = 4) -> Union[FilteredStream, List[FilteredStream]]:
        """Apply the filter along the data: a sliding window, i.e. a correlation of the signal with kernel(), by FFT,
        chunk by chunk (overlapping by N), in threads. Returns the filter output at every sample (FilteredStream).

        rec: a Segment (or a one-segment Recording) -> one FilteredStream;
             a Recording with `segments` (default: all) -> a list, one per segment. Segments are filtered SEPARATELY:
             each file is continuous, the boundary between two is not.
        start_s, stop_s: the range of each segment [s]. tau_M (where the template peaks) sets the alignment: the
        output at sample k is the amplitude of a pulse peaking at k. Memory: float32 output, 4 bytes per sample."""
        from .recording import Recording as _Rec, as_segment
        if isinstance(rec, _Rec) and (segments is not None or len(rec) > 1):
            idx = list(rec.segments) if segments is None else list(segments)
            return [self._filter_segment(rec.segment(i), start_s, stop_s, chunk_s, n_workers) for i in idx]
        return self._filter_segment(as_segment(rec), start_s, stop_s, chunk_s, n_workers)

    def apply(self, rec: Union[SegmentLike, Recording], events: Optional[Sequence[Any]] = None,
              segments: Optional[Sequence[int]] = None, k: float = 8.0, search_s: float = 0.002,
              mirror: bool = True, processes: int = 1, n_workers: Optional[int] = None,
              start_s: float = 0.0, stop_s: Optional[float] = None, chunk_s: float = 300.0) -> FilterResults:
        """Filter a whole recording and keep, per segment, only what the analysis needs (FilterResult): the filter
        amplitude of every given event, the triggers on the filtered signal at k x its local sigma, the mirror
        triggers (noise) and the resolution. The filtered streams are dropped (360 MB per hour).

            events = pretrigger.run(rec)                  # all the segments
            res = of.apply(rec, events, k=8)              # FilterResults: one FilterResult per segment
            res.events()      # the pre-trigger events with heights = filter amplitudes (plot_heights(res.events(), rec))
            res.triggers()    # the triggers on the filtered signal, mirror triggers included
            res.sigma         # resolution of every segment [V]
            res.report()      # one line per segment

        Parallel: each segment is cut into chunks of chunk_s, filtered by THREADS on all the cores (the FFT runs in
        parallel), one segment after the other. processes=P > 1 instead runs P segments at once, one per PROCESS
        (each reopens its file, memory-mapped; limited by free memory, ~2.5 x 4 bytes per sample each), with the
        cores split between them. Measured on 12 h of 25 kS/s data (10 cores): 24 s for every mix from 1 process x
        10 threads to 4 x 2, 36 s for 10 x 1. The work is limited by MEMORY BANDWIDTH (~360 MB per hour through
        conversions, FFTs and peak searches, all cores share it), not by the CPU, so processes do not help here;
        the option stays for machines with more memory channels.
        n_workers: threads per segment (None: all the cores, split between the processes).
        events[j] belong to segments[j] (default: the first len(events) segments)."""
        import os
        from .parallel import process_map
        from .recording import Recording as _Rec, as_segment
        if isinstance(rec, _Rec):
            from .pretrigger import segments_of
            idx = segments_of(rec, events, segments) if events is not None else \
                (list(rec.segments) if segments is None else [int(i) for i in segments])
            segs = [rec.segment(i) for i in idx]
        else:
            segs = [as_segment(rec)]
        evs: List[Any] = list(events) if events is not None else [None] * len(segs)
        if len(evs) != len(segs):
            raise ValueError(f"{len(evs)} Events for {len(segs)} segments: one Events per segment")
        cores = os.cpu_count() or 1
        on_disk = all(isinstance(sg.codes, np.memmap) and sg.file for sg in segs)
        n_proc = 1
        if on_disk and len(segs) > 1 and processes is not None and processes > 1:
            n_proc = min(len(segs), processes)
            try:                                                       # memory: ~2.5 x 4 bytes per sample each
                import psutil
                per = 2.5 * 4 * max(sg.n_samples for sg in segs)
                n_proc = max(1, min(n_proc, int(0.7 * psutil.virtual_memory().available // per)))
            except ImportError:
                pass
        threads = n_workers or (max(1, cores // n_proc) if n_proc > 1 else cores)
        args = (k, search_s, mirror, threads, start_s, stop_s, chunk_s)
        how = (f"{n_proc} processes (one segment each) x {threads} threads" if n_proc > 1 else
               f"one segment after the other, chunks of {chunk_s:g} s in {threads} threads")
        with Step(WHO, f"apply the filter to {len(segs)} segment(s): {how}", self.verbose):
            if n_proc > 1:
                quiet = self._quiet()
                jobs = [(quiet, sg.file, sg.codes.dtype.str, int(getattr(sg.codes, "offset", 0)), int(sg.n_samples),
                         sg.rate, sg.volts_per_code, sg.offset_v, sg.name, int(sg.index), ev, args)
                        for sg, ev in zip(segs, evs)]
                out = process_map(_apply_file, jobs, n_proc)
            else:
                out = [_apply_one(self, sg, ev, *args) for sg, ev in zip(segs, evs)]
        res = FilterResults(out, evs, segs[0].volts_per_code)
        log(WHO, f"  {sum(len(r.trig_samples) for r in out)} triggers at {k:g} sigma, "
                 f"{sum(len(r.mirror_samples) for r in out)} mirror (noise); resolution "
                 f"{min(r.sigma for r in out) * 1e3:.3f}..{max(r.sigma for r in out) * 1e3:.3f} mV", self.verbose)
        return res

    def _quiet(self) -> OptimumFilter:
        """A copy that does not print (for the worker processes)."""
        import copy
        q = copy.copy(self)
        q.verbose = False
        return q

    def _filter_segment(self, seg: Any, start_s: float, stop_s: Optional[float], chunk_s: float,
                        n_workers: Optional[int]) -> FilteredStream:
        if abs(seg.rate / self.rate - 1) > 1e-6:
            raise ValueError(f"the filter was built at {self.rate:,.3f} S/s, the data are at {seg.rate:,.3f} S/s: "
                             f"build a filter for this rate")
        N, tau = self.N, int(np.argmax(self.template))
        q = self.kernel()
        a0 = max(0, seg.s2n(start_s) - tau)                              # first window start
        stop = seg.n_samples if stop_s is None else min(seg.n_samples, seg.s2n(stop_s))
        n_out = max(0, stop - N - a0 + 1)                                # windows fully inside [a0, stop)
        if n_out == 0:
            raise ValueError("the range is shorter than one filter window")
        step = max(N, seg.s2n(chunk_s))
        starts = list(range(0, n_out, step))
        out = np.empty(n_out, dtype=np.float32)

        def one(c: int) -> None:                                         # windows starting at a0 + c .. a0 + c + m - 1
            m = min(step, n_out - c)
            x = seg.window(a0 + c, m + N - 1, volts=True)
            out[c:c + m] = fftconvolve(x, q[::-1], mode="valid")         # correlation with the kernel
        with Step(WHO, f"filter {seg.name} segment {seg.index}: {n_out / seg.rate / 60:.1f} min "
                       f"({len(starts)} chunks)", self.verbose):
            thread_map(one, starts, n_workers)
        sigma = self.sigma_measured if np.isfinite(self.sigma_measured) else self.sigma_theory
        return FilteredStream(out, a0 + tau, seg.rate, seg.index, sigma, seg.name,
                              dict(N=N, tau_M=tau, f_max=self.f_max))

    # ------------------------------------------------------------------------------------------------ files
    def save(self, path: Union[str, Path], **metadata: Any) -> Path:
        """Write the filter to `path` (.npz). What is stored is what DEFINES it, so it can be rebuilt exactly:
            template [peak = 1], noise_psd [V^2/Hz], rate [S/s], info_fraction
        and, for reading it without this package, the result: H = K S*/N exp(-i w tau_M), K, tau_M, freq, f_max,
        sigma_theory, sigma_measured: the amplitude of a window x is A = irfft(H * rfft(x))[tau_M].
        metadata: anything to keep with it, e.g. name="2khz_newsource", segment=0, pre=1024 (where the template
        peaks), n_pulses=17, events="events.npz". Returns the path."""
        path = Path(path).with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {**self.metadata, **metadata, "tau_M": int(np.argmax(self.template)),
                "n_template": self.n_template}
        np.savez(path, template=self.template, noise_psd=self.P, rate=self.rate, info_fraction=self.info_fraction,
                 f_min=self.f_min, H=self.H, norm=self.norm, K=self.K, tau_M=self.tau_M, freq=self.freq, f_max=self.f_max,
                 sigma_theory=self.sigma_theory,
                 sigma_measured=self.sigma_measured, metadata=json.dumps(meta, default=str))
        log(WHO, f"saved {path.name}: N = {self.N}, f_max {self.f_max:.0f} Hz, sigma {self.sigma_theory * 1e6:.1f} uV"
                 + (f" (measured {self.sigma_measured * 1e6:.1f} uV)" if np.isfinite(self.sigma_measured) else ""),
            self.verbose)
        return path

    @classmethod
    def load(cls, path: Union[str, Path], verbose: bool = True) -> OptimumFilter:
        """A filter saved with save(): rebuilt from its template and noise PSD (one FFT), then checked against the
        stored H and norm, so a change in the filter code since it was saved is caught, not silently used."""
        d = np.load(Path(path).with_suffix(".npz"))
        of = cls(d["template"], d["noise_psd"], float(d["rate"]), float(d["info_fraction"]),
                 float(d["f_min"]) if "f_min" in d else 0.0, verbose=False)
        same = np.allclose(of.H, d["H"], rtol=1e-9, atol=0)
        if not same and "K" not in d:                                    # saved before the explicit phase factor:
            legacy = np.where(of.band, np.conj(of.S) / of.P, 0)          # H was S*/N, without K and the phase
            same = np.allclose(legacy, d["H"], rtol=1e-9, atol=0)
        if not (same and np.isclose(of.norm, float(d["norm"]), rtol=1e-9)):
            raise ValueError(f"{Path(path).name}: rebuilding the filter does not give the stored one; the filter "
                             f"code changed since it was saved. Rebuild it from its template and PSD and save again.")
        of.sigma_measured = float(d["sigma_measured"])
        of.metadata = json.loads(str(d["metadata"])) if "metadata" in d else {}
        of.n_template = int(of.metadata.get("n_template", of.n_template))   # the file holds the padded template
        of.verbose = verbose
        log(WHO, f"loaded {Path(path).name}: N = {of.N}, f_max {of.f_max:.0f} Hz, sigma {of.sigma_theory * 1e6:.1f} uV"
                 + (f", metadata {of.metadata}" if of.metadata else ""), verbose)
        return of

    # ------------------------------------------------------------------------------------------------ printout
    def report(self) -> None:
        r = self.response()
        log(WHO, f"N = {self.N} samples ({self.N * self.dt * 1e3:.1f} ms), bins of {self.freq[1]:.2f} Hz; "
                 f"band {self.f_min:g} < f <= {self.f_max:.0f} Hz ({self.band.sum()} bins); tau_M = {self.tau_M}", self.verbose)
        log(WHO, f"  check: template -> {r[self.tau_M]:.4f} at t = tau_M (must be 1), maximum at sample "
                 f"{int(np.argmax(r))} (must be tau_M = {self.tau_M})", self.verbose)
        log(WHO, f"  expected resolution (1 sigma): {self.sigma_theory * 1e6:.1f} uV", self.verbose)

    def __repr__(self) -> str:
        return f"OptimumFilter(N={self.N}, f_max={self.f_max:.0f} Hz, sigma={self.sigma_theory * 1e6:.1f} uV)"


# ======================================================================================================= apply
def _apply_one(of: OptimumFilter, seg: Any, events: Any, k: float, search_s: float, mirror: bool, threads: int,
               start_s: float, stop_s: Optional[float], chunk_s: float) -> FilterResult:
    """Filter one segment and keep the results (OptimumFilter.apply)."""
    fs = of._filter_segment(seg, start_s, stop_s, chunk_s, threads)
    if events is not None:
        amp, pos = fs.at(np.asarray(events.peaks), search_s)
    else:
        amp, pos = np.zeros(0), np.zeros(0, dtype=np.int64)
    blocks = fs.local_sigma()                                           # once, for the triggers and the mirror
    t_s, t_a, t_sig = fs.triggers(k, blocks=blocks)
    m_s, m_a = (fs.triggers(k, mirror=True, blocks=blocks, veto=t_s)[:2] if mirror
                else (np.zeros(0, dtype=np.int64), np.zeros(0)))
    return FilterResult(int(seg.index), float(seg.rate), float(k), float(np.median(blocks[1])), amp, pos,
                        t_s, t_a, t_sig, m_s, m_a)


def _apply_file(job: Tuple[Any, ...]) -> FilterResult:
    """One segment in its own process: reopen its file (memory-mapped) and _apply_one."""
    from .recording import Segment
    of, file, dtype, offset, length, rate, vpc, offset_v, name, index, events, args = job
    codes = np.memmap(file, dtype=dtype, mode="r", offset=offset, shape=(length,))
    return _apply_one(of, Segment(codes, rate, vpc, offset_v, name, index, file, verbose=False), events, *args)
