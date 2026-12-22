"""Least-squares fit of every event with the pulse model of Probst et al., J. Low Temp. Phys. 100, 69 (1995), Eq. 36:

    dT(t) = Theta(t - t0) * [ A_n (exp(-(t-t0)/tau_n) - exp(-(t-t0)/tau_rise))      fast, non-thermal phonons
                            + A_t (exp(-(t-t0)/tau_t) - exp(-(t-t0)/tau_n)) ]       slow, thermal component
            + baseline

Fitted on the raw signal of a window around each event (codes), with scipy.optimize.least_squares:

  * parameters: the PEAK HEIGHT H of the fast component instead of A_n (A_n = H / f_peak, f_peak the maximum of
    exp(-x/tau_n) - exp(-x/tau_rise)), and tau_n = ratio * tau_rise with ratio >= 1. With A_n itself the fit diverges
    when the pulse needs tau_rise ~ tau_n (A_n -> infinity; these NTD pulses are close to that), and it can swap the
    two time constants. H and the ratio stay finite and meaningful.
  * seeds measured on each pulse, two ways (seed_derivative, seed_crossings). Default: start from the DERIVATIVE
    seeds (close to the answer: ~5 % off, fewer iterations); if that fit is poor (chi2_red > retry_chi2, default 2,
    or not converged) also start from the CROSSING seeds and keep the better fit. The problem has several local
    minima, and a different start can reach a better one. seed="crossings" / "both" / retry_chi2=None change this.
  * loss "soft_l1" with f_scale = 3 sigma: a spike in the window weighs like a few sigma, not like its square.

Quality of each fit:
  chi2_red     sum(((data - model) / sigma)^2) / (n - 7), sigma = the event's local noise from the pre-trigger. ~1 if
               the model describes the pulse within the noise; the noise is not white, so compare events with each
               other rather than with 1.
  pulse region t0 .. t0 + pulse_taus x (the slowest fitted time constant, usually tau_t), default 3: the rise and
               the decay down to e^-3 = 5 % of the peak, scaled to EACH pulse (cut at the end of the fit window).
  shape_err    the model mismatch as a FRACTION of the pulse height, calibrated on the event itself:
                   sqrt(max(rms_pulse^2 - noise^2, 0)) / amplitude
               rms_pulse = rms of (data - model) over the pulse region; noise = robust sigma (1.4826 MAD)
               of the residual before the pulse, at most the pre-trigger's local sigma. Independent of the amplitude.
  shape_rank   what best() sorts by: max(shape_err, noise_pre / amplitude). shape_err = 0 does not mean a perfect
               shape: it means the mismatch is below what the noise lets us see, about noise / amplitude = 1 / SNR.
               So a small pulse with shape_err 0 only says "< 3 %" (SNR 30), a large one "< 0.3 %" (SNR 300):
               the large one is the better-known shape and ranks first.
  chi2_pulse   the chi^2 of the PULSE REGION only, with the noise measured on the same event before the pulse:
                   mean(((data - model) / noise)^2)  over the pulse region
               It does not depend on the window length (chi2_red does: the quiet baseline before and after the pulse
               dilutes the mismatch). ~1 = the model fits within the noise. Same information as shape_err:
                   chi2_pulse = 1 + (shape_err * amplitude / noise)^2
  pileup       other events in the window, or POSITIVE bumps of the residual (a second pulse adds, it never
               subtracts), at least 2 ms apart, above
                   6 x noise                               outside the pulse region
                   max(6 x noise, pileup_frac x amplitude) inside it (default 5 %)
               Inside the pulse the residual also holds the model mismatch, which grows with the amplitude: with a
               threshold of 6 x noise alone a 2 % mismatch on a 300-sigma pulse looks like pile-up, and the large
               clean pulses would all be rejected.
               The RISE (t0 - 1 ms .. the peak + 1 ms) is not searched: there the model misses the onset by ~10 % of
               the amplitude on most pulses, and a second pulse that close could not be told apart anyway (it merges
               into one pulse).

    fits = fit_pulses(seg, events)                 # all events (or idx=[...]); window -30 .. +100 ms (pre_ms, post_ms)
    fits = fit_pulses(seg, events, seed="both")    # always both seeds, keep the better (to compare)
    best = fits.best(5, min_snr=20)                # event numbers: good shape, no pile-up, large enough
    fits.report(best)
    plot_pulse_fits(seg, fits, best)               # one panel per pulse: raw data, fit, t0, seed, residual

Several segments (e.g. 24 h, one Events per segment):

    fits_24h = fit_segments(rec, events_24h)       # one PulseFits per segment; only events >= 20 sigma (min_snr)
    best = best_of(fits_24h, 10, max_shape_dev=0.3)   # the 10 best of ALL segments: {segment: [events]}
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks, savgol_filter

from .parallel import process_map, thread_map
from .recording import Recording, Segment, SegmentLike, as_segment

if TYPE_CHECKING:
    from .pretrigger import Events

WHO = "PulseFit"
#: columns of PulseFits.params and of the arguments of pulse_model (after t)
PARAMS = ("t0", "height", "a_t", "tau_rise", "tau_n", "tau_t", "baseline")


# ======================================================================================================= model
def model_eq36(t: np.ndarray, t0: float, a_n: float, a_t: float, tau_rise: float, tau_n: float, tau_t: float,
               baseline: float) -> np.ndarray:
    """Eq. 36 of Probst et al. 1995 as written (A_n), plus a constant baseline. Times in s."""
    x = np.clip(t - t0, 0.0, None)
    on = t >= t0
    fast = a_n * (np.exp(-x / tau_n) - np.exp(-x / tau_rise))
    slow = a_t * (np.exp(-x / tau_t) - np.exp(-x / tau_n))
    return baseline + np.where(on, fast + slow, 0.0)


def peak_factor(tau_rise: float, tau_n: float) -> float:
    """Maximum of exp(-x/tau_n) - exp(-x/tau_rise) (A_n = H / peak_factor); -> 0 when tau_n -> tau_rise."""
    tau_n = max(tau_n, tau_rise * (1 + 1e-6))
    x_pk = np.log(tau_n / tau_rise) * tau_n * tau_rise / (tau_n - tau_rise)
    return float(np.exp(-x_pk / tau_n) - np.exp(-x_pk / tau_rise))


def pulse_model(t: np.ndarray, t0: float, height: float, a_t: float, tau_rise: float, tau_n: float, tau_t: float,
                baseline: float) -> np.ndarray:
    """Eq. 36 with the peak HEIGHT of the fast component instead of A_n (finite even when tau_n -> tau_rise).
    The arguments are the columns of PulseFits.params: pulse_model(t, *fits.params[row])."""
    tau_n = max(tau_n, tau_rise * (1 + 1e-6))
    return model_eq36(t, t0, height / peak_factor(tau_rise, tau_n), a_t, tau_rise, tau_n, tau_t, baseline)


def pulse_region(t: np.ndarray, params: np.ndarray, n_taus: float = 3.0) -> np.ndarray:
    """Mask of the pulse region: t0 <= t < t0 + n_taus x the slowest time constant (params as PARAMS, t and t0 in
    seconds). Used for shape_err / chi2_pulse, so the region follows each pulse's own decay."""
    t0, slowest = params[0], float(np.max(params[3:6]))
    return (t >= t0) & (t < t0 + n_taus * slowest)


def _model_ratio(t: np.ndarray, t0: float, height: float, a_t: float, tau_rise: float, ratio: float, tau_t: float,
                 baseline: float) -> np.ndarray:
    """What the fit varies: tau_n = ratio * tau_rise, ratio >= 1 (the two time constants cannot swap)."""
    return pulse_model(t, t0, height, a_t, tau_rise, ratio * tau_rise, tau_t, baseline)


# ======================================================================================================= seeds
def _smoother(z: np.ndarray, rate: float) -> Callable[..., np.ndarray]:
    def smooth(ms: float, deriv: int = 0) -> np.ndarray:
        w = max(5, int(ms * 1e-3 * rate) | 1)                     # odd Savitzky-Golay window of ~ms
        return savgol_filter(z, w, polyorder=2, deriv=deriv) * (rate ** deriv)
    return smooth


def _tail(ys: np.ndarray, k_pk: int, tau_n: float, rate: float) -> Tuple[float, float]:
    """tau_t = 10 tau_n and A_t from what is left of the smoothed pulse after 5 tau_n."""
    tau_t = 10 * tau_n
    k_tail = min(len(ys) - 1, k_pk + int(5 * tau_n * rate))
    a_t = max(float(np.median(ys[k_tail:k_tail + int(tau_n * rate) + 1])) * np.exp(5 * tau_n / tau_t), 0.0)
    return a_t, tau_t


def seed_crossings(t: np.ndarray, y: np.ndarray, rate: float, smooth_ms: float = 0.5) -> List[float]:
    """Seeds from LEVEL CROSSINGS of the smoothed pulse: baseline = median before the pulse; rise from the 10 % and
    90 % crossings (t90 - t10 = ln 9 tau for an exponential rise); decay = time from the peak to 1/e of the height.
    Returns [t0, height, a_t, tau_rise, ratio, tau_t, baseline]."""
    k_max = int(np.argmax(y))
    baseline = float(np.median(y[:max(1, k_max // 2)]))
    ys = _smoother(y - baseline, rate)(smooth_ms)
    k_pk = int(np.argmax(ys)); h = float(ys[k_pk])
    before = ys[:k_pk + 1]
    k10 = int(np.flatnonzero(before < 0.1 * h)[-1]) if np.any(before < 0.1 * h) else 0
    k90 = int(np.flatnonzero(before < 0.9 * h)[-1]) if np.any(before < 0.9 * h) else k_pk
    tau_rise = max((t[k90] - t[k10]) / np.log(9), 1 / rate)
    t0 = t[k10] - tau_rise * np.log(1 / 0.9)                      # back from the 10 % point to the onset
    after = ys[k_pk:]
    k_e = int(np.flatnonzero(after < h / np.e)[0]) if np.any(after < h / np.e) else len(after) - 1
    tau_n = max(t[k_pk + k_e] - t[k_pk], 2 * tau_rise)
    a_t, tau_t = _tail(ys, k_pk, tau_n, rate)
    return [t0, h, a_t, tau_rise, max(tau_n / tau_rise, 1.0), tau_t, baseline]


def seed_derivative(t: np.ndarray, y: np.ndarray, rate: float, smooth_ms: float = 0.5) -> List[float]:
    """Seeds from the DERIVATIVE of the smoothed pulse (Savitzky-Golay, deriv=1):
        onset   tangent at the steepest point of the rise, back to the baseline: t0 = t_s - y(t_s) / y'(t_s)
        decay   L = -y / y' from 80 % down to 20 % of the height. L = tau for a pure exponential; for the
                equal-constants shape x exp(-x/tau) (x = t - t0) L = tau x / (x - tau), so tau = x L / (x + L).
                The pulse's own peak time tells which applies (x_pk = tau for equal constants)
        rise    the fast part peaks at x_pk = ln(tau_n/tau_r) tau_n tau_r / (tau_n - tau_r): x_pk = t_peak - t0 is
                measured and tau_n known, so tau_r is solved for (bisection)
        tail    tau_t = 10 tau_n, A_t from what is left after 5 tau_n
    Returns [t0, height, a_t, tau_rise, ratio, tau_t, baseline]."""
    k_max = int(np.argmax(y))
    baseline = float(np.median(y[:max(1, k_max // 2)]))
    smooth = _smoother(y - baseline, rate)
    ys, dys = smooth(smooth_ms), smooth(smooth_ms, 1)
    k_pk = int(np.argmax(ys)); h = float(ys[k_pk])
    k_s = int(np.argmax(dys[:k_pk + 1]))                          # steepest point of the rise
    t0 = t[k_s] - ys[k_s] / dys[k_s] if dys[k_s] > 0 else t[k_s]

    ys2, dys2 = smooth(2 * smooth_ms), smooth(2 * smooth_ms, 1)   # a bit smoother for the decay
    k_end = k_pk + int(np.argmax(ys2[k_pk:] < 0.2 * h))           # first time down at 20 %
    m = np.zeros(len(ys), bool); m[k_pk:k_end] = True
    m &= (ys2 < 0.8 * h) & (dys2 < 0)
    if m.sum() >= 3:
        L = -ys2[m] / dys2[m]
        x = t[m] - t0
        tau_exp = float(np.median(L))                             # pure-exponential reading
        tau_eq = float(np.median(x * L / (x + L)))                # equal-constants reading
        tau_n = tau_eq if tau_eq > 0 and abs((t[k_pk] - t0) / tau_eq - 1) < 0.3 else tau_exp
    else:
        tau_n = 3e-3
    tau_n = max(tau_n, 2 / rate)

    x_meas = t[k_pk] - t0
    if x_meas >= tau_n:                                           # peak as late as it can be: equal constants
        tau_rise = tau_n
    else:
        def x_pk(tr: float) -> float:
            return float(np.log(tau_n / tr) * tau_n * tr / (tau_n - tr))
        lo, hi = 1e-7, tau_n * (1 - 1e-9)
        for _ in range(60):                                       # bisection: x_pk grows with tau_r
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if x_pk(mid) < x_meas else (lo, mid)
        tau_rise = 0.5 * (lo + hi)
    a_t, tau_t = _tail(ys, k_pk, tau_n, rate)
    return [t0, h, a_t, tau_rise, max(tau_n / tau_rise, 1.0), tau_t, baseline]


SEEDS: Dict[str, Callable[..., List[float]]] = {"crossings": seed_crossings, "derivative": seed_derivative}


def _to_params(v: Sequence[float]) -> np.ndarray:
    """[t0, height, a_t, tau_rise, RATIO, tau_t, baseline] -> PARAMS order (tau_n = ratio * tau_rise)."""
    return np.array([v[0], v[1], v[2], v[3], v[4] * v[3], v[5], v[6]], dtype=float)


def fit_window(t: np.ndarray, y: np.ndarray, rate: float, noise: float, seed: str = "derivative",
               retry_chi2: Optional[float] = 2.0) -> Dict[str, Any]:
    """Fit one window (t [s], y float codes). noise: sigma of y [codes].
    seed        "derivative" (default) or "crossings": start from those seeds; "both": start from both, keep the
                better fit (to compare them)
    retry_chi2  if the fit from the chosen seed has chi2_red above this (or did not converge), also start from the
                other seed and keep the better fit; None: never
    Returns ok, params and errors (as PARAMS), seeds (the start of the kept fit, as PARAMS), seed (its name, with
    "(retry)" if it came from the fallback), chi2_red, n_fits (1 or 2), result (scipy)."""
    if seed not in ("derivative", "crossings", "both"):
        raise ValueError('seed must be "derivative", "crossings" or "both"')
    lower = [t[0], 0, 0, 1e-5, 1.0, 1e-3, -np.inf]
    upper = [t[-1], np.inf, np.inf, 5e-3, 100.0, 2.0, np.inf]
    dof = max(1, len(y) - 7)

    def run(name: str) -> Optional[Tuple[str, List[float], Any, float]]:
        s = [float(np.clip(v, lo_, hi_)) for v, lo_, hi_ in zip(SEEDS[name](t, y, rate), lower, upper)]
        try:
            r = least_squares(lambda p: _model_ratio(t, *p) - y, s, bounds=(lower, upper), x_scale="jac",
                              loss="soft_l1", f_scale=3 * noise, max_nfev=2000)
        except (ValueError, np.linalg.LinAlgError):
            return None
        chi2 = float(np.sum(((y - _model_ratio(t, *r.x)) / noise) ** 2) / dof)
        return name, s, r, chi2

    order = ["derivative", "crossings"] if seed in ("derivative", "both") else ["crossings", "derivative"]
    first = run(order[0])
    tries = [first]
    poor = first is None or not first[2].success or (retry_chi2 is not None and first[3] > retry_chi2)
    if seed == "both" or poor and retry_chi2 is not None or first is None:
        second = run(order[1])
        if second is not None and seed != "both":
            second = (second[0] + " (retry)", second[1], second[2], second[3])
        tries.append(second)
    kept = [x for x in tries if x is not None]
    if not kept:
        return dict(ok=False)
    name, s, r, chi2 = min(kept, key=lambda x: x[3])
    x = r.x
    err = np.full(7, np.nan)
    try:                                                          # 1-sigma errors from the Jacobian
        cov = np.linalg.pinv(r.jac.T @ r.jac) * float(np.sum(r.fun ** 2)) / max(1, len(y) - len(x))
        e = np.sqrt(np.clip(np.diag(cov), 0, None))
        err = np.array([e[0], e[1], e[2], e[3], np.hypot(x[4] * e[3], x[3] * e[4]), e[5], e[6]])
    except np.linalg.LinAlgError:
        pass
    return dict(ok=bool(r.success), params=_to_params(x), errors=err, seeds=_to_params(s), seed=name, result=r,
                chi2_red=chi2, n_fits=len(tries))


# ======================================================================================================= results
@dataclass
class PulseFits:
    """Fit results, one entry per fitted event (arrays aligned with `index`, the event numbers in Events)."""
    index: np.ndarray                     # which events were fitted
    params: np.ndarray                    # (n, 7) as PARAMS: t0 [s from the peak], height, a_t [codes], taus [s], base
    errors: np.ndarray                    # (n, 7): 1-sigma errors (NaN if the fit failed)
    amplitude: np.ndarray                 # maximum of the fitted pulse above its baseline [codes]
    sigma: np.ndarray                     # noise sigma used [codes]
    chi2_red: np.ndarray
    shape_err: np.ndarray                 # fractional model mismatch (see the module doc)
    pileup: np.ndarray                    # bumps / other events inside the window
    ok: np.ndarray                        # the fit converged
    rate: float
    window_ms: tuple = (30.0, 100.0)      # (pre_ms, post_ms): the fit window around the peak [ms]
    peaks: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))   # sample of each fitted peak
    noise_pre: np.ndarray = field(default_factory=lambda: np.zeros(0))    # robust rms of the residual before the pulse
    seeds: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))   # (n, 7) where the best fit started (PARAMS)
    seed_used: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=object))   # "crossings" / "derivative"
    chi2_pulse: np.ndarray = field(default_factory=lambda: np.zeros(0))   # chi^2 over the pulse only (module doc)
    pulse_taus: float = 3.0               # pulse region = t0 .. t0 + pulse_taus x the slowest time constant
    segment: int = 0                      # index of the segment these events belong to (Segment.index)

    def __len__(self) -> int:
        return len(self.index)

    @property
    def snr(self) -> np.ndarray:
        return self.amplitude / self.sigma

    @property
    def shape_limit(self) -> np.ndarray:
        """The smallest shape error the noise lets us measure on each pulse: noise_pre / amplitude (~1 / SNR)."""
        noise = self.noise_pre if len(self.noise_pre) == len(self) else self.sigma
        return noise / self.amplitude

    @property
    def shape_rank(self) -> np.ndarray:
        """max(shape_err, shape_limit): the shape error, or its noise limit when it is below it (best() sorts by it)."""
        return np.fmax(self.shape_err, self.shape_limit)

    def param(self, name: str) -> np.ndarray:
        return self.params[:, PARAMS.index(name)]

    def best(self, n: int = 5, min_snr: float = 20.0, max_pileup: int = 0, max_chi2: float = 3.0,
             max_shape_dev: Optional[float] = None, max_amp: Optional[float] = None) -> np.ndarray:
        """Event numbers (into Events) of the n best pulses: converged, no pile-up, amplitude >= min_snr sigma,
        chi2_red <= max_chi2, sorted by shape_rank = max(shape_err, its noise limit ~1/SNR) (best shape first):
        a shape error below the noise limit is only an upper limit, so among those the larger pulse ranks first.
        Ties by SNR, largest first.
        max_shape_dev: also require tau_rise, tau_n and tau_t within this fraction of the median of the good fits (e.g. 0.3):
        only pulses of the NORMAL shape (for a template: every pulse must be the same s(t) x A).
        max_amp: drop pulses with a fitted amplitude above this [codes]: large NTD pulses are compressed at the top
        (non-linear response), so the model cannot follow their peak and they do not have the template's shape."""
        good = self.good(min_snr, max_pileup, max_chi2, max_amp)
        if max_shape_dev is not None and good.any():
            tr, tn = self.param("tau_rise"), self.param("tau_n")
            tt = self.param("tau_t")
            good &= (np.abs(tr / np.median(tr[good]) - 1) <= max_shape_dev) & \
                    (np.abs(tn / np.median(tn[good]) - 1) <= max_shape_dev) & \
                    (np.abs(tt / np.median(tt[good]) - 1) <= max_shape_dev)
        order = np.lexsort((-np.nan_to_num(self.snr), np.where(good, self.shape_rank, np.inf)))
        return self.index[order[:min(n, int(good.sum()))]]

    def good(self, min_snr: float = 20.0, max_pileup: int = 0, max_chi2: float = 3.0,
             max_amp: Optional[float] = None) -> np.ndarray:
        """Mask of the usable fits: converged, pile-up <= max_pileup, SNR >= min_snr, chi2_red <= max_chi2,
        amplitude <= max_amp [codes] (None: no upper cut)."""
        return (self.ok & (self.pileup <= max_pileup) & (self.snr >= min_snr) & np.isfinite(self.shape_err)
                & (self.chi2_red <= max_chi2) & (self.amplitude <= (np.inf if max_amp is None else max_amp)))

    def row(self, event: int) -> int:
        """Position in these arrays of event number `event`."""
        return int(np.flatnonzero(self.index == event)[0])

    def table(self, events_idx: Optional[Sequence[int]] = None, volts_per_code: float = 1.0) -> List[Dict[str, Any]]:
        rows = []
        for e in (self.index if events_idx is None else events_idx):
            r = self.row(int(e))
            p = self.params[r]
            rows.append(dict(event=int(e), time_s=float(self.peaks[r] / self.rate),
                             amplitude=float(self.amplitude[r] * volts_per_code), snr=float(self.snr[r]),
                             height=float(p[1] * volts_per_code), a_t=float(p[2] * volts_per_code),
                             tau_rise_ms=float(p[3] * 1e3), tau_n_ms=float(p[4] * 1e3), tau_t_ms=float(p[5] * 1e3),
                             chi2_red=float(self.chi2_red[r]),
                             chi2_pulse=float(self.chi2_pulse[r]) if len(self.chi2_pulse) else np.nan,
                             shape_err_pct=float(100 * self.shape_err[r]),
                             shape_limit_pct=float(100 * self.shape_limit[r]),
                             pileup=int(self.pileup[r]), ok=bool(self.ok[r]),
                             seed=str(self.seed_used[r]) if len(self.seed_used) else ""))
        return rows

    def report(self, events_idx: Optional[Sequence[int]] = None, volts_per_code: float = 1.0, unit: str = "codes") -> None:
        n_ok = int(self.ok.sum())
        print(f"[{WHO}] {len(self)} events fitted, {n_ok} converged, {int((self.pileup > 0).sum())} with pile-up "
              f"(fit window -{self.window_ms[0]:g} .. +{self.window_ms[1]:g} ms; pulse region t0 .. t0 + "
              f"{self.pulse_taus:g} x the slowest tau)")
        g = self.ok & (self.pileup == 0)
        if g.any():
            print(f"[{WHO}]   no pile-up, converged: median tau_rise {np.median(self.param('tau_rise')[g]) * 1e3:.2f} ms, "
                  f"tau_n {np.median(self.param('tau_n')[g]) * 1e3:.2f} ms, tau_t {np.median(self.param('tau_t')[g]) * 1e3:.1f} ms, "
                  f"chi2_red {np.median(self.chi2_red[g]):.2f}, "
                  f"chi2_pulse {np.nanmedian(self.chi2_pulse[g]) if len(self.chi2_pulse) else np.nan:.2f}, "
                  f"shape_err {100 * np.nanmedian(self.shape_err[g]):.1f}%")
        if events_idx is None:
            return
        rows = self.table(events_idx, volts_per_code)
        print(f"    {'event':>5} {'t [s]':>9} {'ampl [' + unit + ']':>13} {'SNR':>6} {'H':>9} {'A_t':>9} {'rise ms':>7} "
              f"{'tau_n ms':>8} {'tau_t ms':>8} {'chi2_red':>8} {'chi2_pul':>8} {'shape %':>7} {'limit %':>7} {'pile':>4}  seed")
        for r in rows:
            print(f"    {r['event']:>5} {r['time_s']:>9.2f} {r['amplitude']:>13.4g} {r['snr']:>6.1f} {r['height']:>9.4g} "
                  f"{r['a_t']:>9.4g} {r['tau_rise_ms']:>7.2f} {r['tau_n_ms']:>8.2f} {r['tau_t_ms']:>8.1f} "
                  f"{r['chi2_red']:>8.2f} {r['chi2_pulse']:>8.2f} {r['shape_err_pct']:>7.1f} {r['shape_limit_pct']:>7.2f} {r['pileup']:>4}  {r['seed']}")


# ======================================================================================================= fitting
def _fit_one(seg: Any, peak: int, sigma: float, pre: int, post: int, other_peaks: np.ndarray,
             seed: str = "derivative", retry_chi2: Optional[float] = 2.0,
             pulse_taus: float = 3.0, pileup_frac: float = 0.05) -> Dict[str, Any]:
    rate = seg.rate
    lo, hi = max(0, peak - pre), min(seg.n_samples, peak + post)
    y = seg.window(lo, hi - lo)
    t = (np.arange(lo, hi) - peak) / rate                          # seconds from the pre-trigger peak
    n_other = int(np.count_nonzero((other_peaks >= lo) & (other_peaks < hi) & (other_peaks != peak)))
    out: Dict[str, Any] = dict(params=np.full(7, np.nan), errors=np.full(7, np.nan), seeds=np.full(7, np.nan),
                               seed="", amplitude=np.nan, chi2_red=np.nan, ok=False, pileup=n_other,
                               shape_err=np.nan, noise_pre=np.nan, chi2_pulse=np.nan)
    f = fit_window(t, y, rate, sigma, seed, retry_chi2)
    if "params" not in f:
        return out
    p = f["params"]
    model = pulse_model(t, *p)
    res = y - model
    chi2 = float(np.sum((res / sigma) ** 2) / max(1, len(y) - 7))
    amp = float((model - p[-1]).max())
    before = t < p[0] - 1e-3                                       # noise only (1 ms margin before the onset)
    during = pulse_region(t, p, pulse_taus)                        # the pulse itself: t0 .. t0 + 3 x slowest tau
    rb = res[before]
    pre_rms = float(1.4826 * np.median(np.abs(rb - np.median(rb)))) if before.sum() > 50 else float(sigma)
    pre_rms = min(pre_rms, float(sigma))                           # spikes before the pulse must not inflate it
    pulse_rms = float(np.sqrt(np.mean(res[during] ** 2))) if during.any() else np.nan
    shape = np.sqrt(max(pulse_rms ** 2 - pre_rms ** 2, 0.0)) / amp if amp > 0 else np.nan
    chi2_pulse = (pulse_rms / pre_rms) ** 2 if pre_rms > 0 else np.nan     # = mean((res / noise)^2) over the pulse
    thr = np.where(during, max(6 * pre_rms, pileup_frac * amp), 6 * pre_rms)     # see the module doc
    t_peak = float(t[np.argmax(model)])
    thr[(t >= p[0] - 1e-3) & (t <= t_peak + 1e-3)] = np.inf                       # not in the rise
    bumps, _ = find_peaks(res, height=thr, distance=max(1, int(0.002 * rate)))     # positive bumps only
    out.update(params=p, errors=f["errors"], seeds=f["seeds"], seed=f["seed"], amplitude=amp, chi2_red=chi2,
               ok=f["ok"], shape_err=shape, noise_pre=pre_rms, pileup=max(n_other, len(bumps)),
               chi2_pulse=chi2_pulse)
    return out


def fit_pulses(seg: SegmentLike, events: Events, idx: Optional[Sequence[int]] = None, pre_ms: float = 30.0,
               post_ms: float = 100.0, seed: str = "derivative", retry_chi2: Optional[float] = 2.0,
               pulse_taus: float = 3.0, pileup_frac: float = 0.05, min_snr: Optional[float] = None,
               n_workers: Optional[int] = 4) -> PulseFits:
    """Fit Eq. 36 to the events `idx` (default: all; with min_snr, only those with pre-trigger height >= min_snr x
    their local sigma: the candidates for a template, much faster on long runs) in windows [-pre_ms, +post_ms] around each peak (raw codes).
    The fit only SELECTS pulses (shape_err, pile-up), so its window is independent of the template's:
      pre_ms   30 ms of baseline before the peak: the fitted baseline, and the noise for shape_err (~700 samples)
      post_ms  100 ms after it: ~5 tau_t (tau_t ~ 20 ms), enough to fix the decay, short enough to see few
               neighbours (each one in the window counts as pile-up) and little slow noise
    pulse_taus: the pulse region for shape_err / chi2_pulse, t0 .. t0 + pulse_taus x the slowest tau.
    pileup_frac: inside the pulse region a residual bump counts as pile-up only above this fraction of the amplitude
    (and 6 x noise); see the module doc.
    seed / retry_chi2: which seeds (see fit_window): by default the derivative seeds, and the crossing seeds as well
    for the fits with chi2_red > 2. seed="both": always both (to compare). Threads: each fit reads its own window."""
    seg = as_segment(seg)
    ix = np.arange(len(events)) if idx is None else np.asarray(idx, dtype=int)
    if min_snr is not None:
        ix = ix[np.asarray(events.heights)[ix] >= min_snr * np.asarray(events.sigma)[ix]]
    pre, post = seg.s2n(pre_ms * 1e-3), seg.s2n(post_ms * 1e-3)
    res = thread_map(lambda i: _fit_one(seg, int(events.peaks[i]), float(events.sigma[i]), pre, post, events.peaks,
                                        seed, retry_chi2, pulse_taus, pileup_frac), [int(i) for i in ix], n_workers)
    get = lambda k: np.array([r[k] for r in res])
    return PulseFits(ix, get("params").reshape(-1, 7), get("errors").reshape(-1, 7), get("amplitude"),
                     np.asarray(events.sigma)[ix], get("chi2_red"), get("shape_err"), get("pileup"),
                     get("ok").astype(bool), seg.rate, (pre_ms, post_ms), np.asarray(events.peaks)[ix],
                     get("noise_pre"), get("seeds").reshape(-1, 7), np.array([r["seed"] for r in res], dtype=object),
                     get("chi2_pulse"), pulse_taus, int(seg.index))


def _fit_file_segment(job: Tuple[Any, ...]) -> PulseFits:
    """One segment in its own process (fit_segments): reopen its file (memory-mapped) and fit its events."""
    file, dtype, offset, length, rate, vpc, offset_v, name, index, events, min_snr, kw = job
    codes = np.memmap(file, dtype=dtype, mode="r", offset=offset, shape=(length,))
    seg = Segment(codes, rate, vpc, offset_v, name, index, file, verbose=False)
    return fit_pulses(seg, events, min_snr=min_snr, n_workers=1, **kw)


def fit_segments(rec: Recording, events: Sequence[Events], segments: Optional[Sequence[int]] = None,
                 min_snr: Optional[float] = 20.0, processes: Optional[int] = None, verbose: bool = True,
                 **kw: Any) -> List[PulseFits]:
    """fit_pulses on every segment: events = pretrigger.run(rec) (a SegmentEvents: it knows its segments), or a
    list where events[k] belongs to segment segments[k] (default: the first len(events) segments).
    min_snr: fit only the events >= min_snr x their local sigma (None: all). kw: as fit_pulses (pre_ms, post_ms,
    seed...). Returns one PulseFits per segment (fits.segment tells which).
    processes: the segments are fitted in parallel PROCESSES, one segment each (None: all the CPU cores; 1: one
    after the other, with threads inside each segment as fit_pulses). The fit is mostly Python, which threads cannot
    run in parallel; processes can. Each process reopens the segment's file, so this needs a Recording read from
    files (in-memory data falls back to one after the other)."""
    from .pretrigger import segments_of
    segs = segments_of(rec, events, segments)
    objs = [rec.segment(i) for i in segs]
    on_disk = all(isinstance(s.codes, np.memmap) and s.file for s in objs)
    if on_disk and processes != 1 and len(segs) > 1:
        kw.pop("n_workers", None)
        jobs = [(s.file, s.codes.dtype.str, int(getattr(s.codes, "offset", 0)), int(s.n_samples), s.rate, s.volts_per_code,
                 s.offset_v, s.name, int(s.index), ev, min_snr, kw) for s, ev in zip(objs, events)]
        fitted = process_map(_fit_file_segment, jobs, processes)
    else:
        fitted = [fit_pulses(s, ev, min_snr=min_snr, **kw) for s, ev in zip(objs, events)]
    out = []
    for i, ev, f in zip(segs, events, fitted):
        n_good = int(f.good().sum()) if len(f) else 0
        if verbose:
            print(f"[{WHO}] segment {i}: {len(ev)} events, {len(f)} fitted, {n_good} usable "
                  f"(converged, no pile-up, >= 20 sigma, chi2_red <= 3)")
        out.append(f)
    return out


def best_of(fits: Sequence[PulseFits], n: int = 10, min_snr: float = 20.0, max_pileup: int = 0,
            max_chi2: float = 3.0, max_shape_dev: Optional[float] = None,
            max_amp: Optional[float] = None) -> Dict[int, np.ndarray]:
    """The n best pulses of SEVERAL segments together, as PulseFits.best ranks them in one: usable fits (see
    PulseFits.good), with max_shape_dev against the median tau_rise / tau_n / tau_t of ALL the segments, sorted by
    shape_rank (shape_err, or its noise limit ~1/SNR when below it), then SNR. Returns {segment: event numbers}, the segments in order (ready for
    PeakLayout.from_segments)."""
    rows = []                                                        # (shape_rank, -snr, segment, event, tr, tn, tt)
    for f in fits:
        g = f.good(min_snr, max_pileup, max_chi2, max_amp)
        rank = f.shape_rank
        for r in np.flatnonzero(g):
            rows.append((float(rank[r]), -float(f.snr[r]), int(f.segment), int(f.index[r]),
                         float(f.params[r, 3]), float(f.params[r, 4]), float(f.params[r, 5])))
    if max_shape_dev is not None and rows:
        med = [np.median([r[k] for r in rows]) for k in (4, 5, 6)]          # tau_rise, tau_n, tau_t
        rows = [r for r in rows if all(abs(r[k] / m - 1) <= max_shape_dev for k, m in zip((4, 5, 6), med))]
    rows.sort(key=lambda r: (r[0], r[1]))
    out: Dict[int, List[int]] = {}
    for r in rows[:n]:
        out.setdefault(r[2], []).append(r[3])
    return {k: np.array(out[k], dtype=int) for k in sorted(out)}
