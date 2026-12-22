"""What each trigger of the optimum filter IS: a pulse, two pulses on top of each other (pile-up), a glitch (the
rectangular noise bursts), or a pulse clipped at the ADC full scale (saturated).

Every model is fitted to the raw data around the trigger in the frequency space of the optimum filter: each frequency
weighted by the noise there (the chi2 of OptimumFilter.shape), the noise level the measured one of the hour. The
time shift of each model is scanned over every sample at once by FFT (the correlations below), so a fit costs a few
FFTs of one window.

    pulse    chi2_1 = min over A, t        |X - A S_t|^2          one template (A, t free; t within +- 0.5 ms)
    pile-up  chi2_2 = min over A1,t1,A2,t2 |X - A1 S_t1 - A2 S_t2|^2      two templates, both positive, >= 1 ms apart
    glitch   chi2_g = min over A, t        |X - A G_t|^2          the glitch template G (build_glitch_template)

with |Y|^2 = sum_f |Y(f)|^2 / E(f), E = the expected noise power. The likelihood of the thesis (Eq. 3.19) is
exp(-chi2/2), so comparing two models by their chi2 is comparing their likelihoods:

    glitch_lr = min(chi2_1, chi2_2) - chi2_g      = 2 ln(L_glitch / L_best pulse model)

> 0: the glitch template explains the event better than any pulse model; > ~25: clearly (a likelihood ratio of
e^12.5). The shape errors of the pulse models, as OptimumFilter.shape:

    delta_1, delta_2 = sqrt((chi2 - nu) / SNR^2)  the fraction of the event the model does not explain

    classify(of, rec, res, glitch)                  # fills res.of(seg).info with all of these, per trigger
    res.categorize(max_delta=0.4, n_noise=3, min_lr=25)   # info["category"]: pulse / pileup / glitch / saturated / bad
    clean = res.select(("pulse", "pileup", "saturated"))
    clean_amps = clean.with_refit()                 # pile-up: both pulses with their own amplitudes; saturated: truncated
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .report import log

if TYPE_CHECKING:
    from .optimum_filter import FilterResults, OptimumFilter
    from .recording import Recording, SegmentLike

WHO = "Classify"


@dataclass
class GlitchTemplate:
    """The average glitch: raw windows of the chosen glitches, baseline removed, divided by their plateau height and
    aligned on their rising edge (50 % of the peak), in a window of the filter's length N with the edge at sample
    `edge`. Zero outside -pre_ms .. +post_ms around the edge, so a second glitch nearby is not part of it."""
    template: np.ndarray            # length N, plateau ~1
    edge: int                       # sample of the rising edge in the template
    rate: float
    n_used: int
    pre_ms: float
    post_ms: float
    widths_ms: np.ndarray           # the duration of each glitch used (half height to half height) [ms]
    name: str = ""                  # where it comes from (e.g. the measurement)

    @property
    def shape(self) -> np.ndarray:
        """The template itself: -pre_ms .. +post_ms around the rising edge."""
        pre, post = int(round(self.pre_ms * 1e-3 * self.rate)), int(round(self.post_ms * 1e-3 * self.rate))
        return self.template[self.edge - pre:self.edge + post]

    def save(self, path: Union[str, Path]) -> Path:
        """Keep it for the next measurements (a library of glitches): GlitchTemplate.load(path, of)."""
        path = Path(path).with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, shape=self.shape, rate=self.rate, n_used=self.n_used, pre_ms=self.pre_ms,
                 post_ms=self.post_ms, widths_ms=self.widths_ms, name=self.name)
        return path

    @classmethod
    def load(cls, path: Union[str, Path], of: "OptimumFilter") -> "GlitchTemplate":
        """A saved template, put in the window of THIS filter (any N; the sampling rate must be the same)."""
        d = np.load(Path(path).with_suffix(".npz"))
        rate = float(d["rate"])
        if abs(rate / of.rate - 1) > 1e-6:
            raise ValueError(f"glitch template at {rate:,.0f} S/s, filter at {of.rate:,.0f} S/s")
        return _embed(np.asarray(d["shape"]), float(d["pre_ms"]), float(d["post_ms"]), of, int(d["n_used"]),
                      np.asarray(d["widths_ms"]), str(d["name"]))


def _embed(shape: np.ndarray, pre_ms: float, post_ms: float, of: "OptimumFilter", n_used: int,
           widths_ms: np.ndarray, name: str = "") -> GlitchTemplate:
    pre = int(round(pre_ms * 1e-3 * of.rate))
    t = np.zeros(of.N)
    m = min(len(shape), of.N - of.tau_M + pre)
    t[of.tau_M - pre:of.tau_M - pre + m] = shape[:m]
    return GlitchTemplate(t, of.tau_M, of.rate, n_used, pre_ms, post_ms, widths_ms, name)


def _smooth(y: np.ndarray, n: int) -> np.ndarray:
    return np.convolve(y, np.ones(n) / n, mode="same") if n > 1 else y


def build_glitch_template(of: "OptimumFilter", rec: Union["SegmentLike", "Recording"],
                          picks: Sequence[Tuple[int, int]], pre_ms: float = 5.0, post_ms: float = 45.0,
                          smooth_ms: float = 1.0, search_ms: float = 25.0) -> GlitchTemplate:
    """Average the glitches `picks` ([(segment, sample), ...], the trigger samples, e.g. the clear bursts of
    plot_chi2: delta > 1.2) into a GlitchTemplate for classify(). For each one: the baseline (median 60..25 ms
    before the trigger), the peak of the signal smoothed over smooth_ms within +- search_ms, the rising edge = the
    first sample above half of it, the plateau = the median of the smoothed samples above half after the edge (the
    height the template is divided by). The windows are aligned on the edges and averaged."""
    from .recording import Recording as _Rec, as_segment
    N, edge0 = of.N, of.tau_M
    pre, post = int(round(pre_ms * 1e-3 * of.rate)), int(round(post_ms * 1e-3 * of.rate))
    sm, srch = max(1, int(round(smooth_ms * 1e-3 * of.rate))), int(round(search_ms * 1e-3 * of.rate))
    b0, b1 = int(round(60e-3 * of.rate)), int(round(25e-3 * of.rate))
    acc, n, widths = np.zeros(N), 0, []
    for sg, t in picks:
        seg = rec.segment(sg) if isinstance(rec, _Rec) else as_segment(rec)
        a, b = int(t) - b0 - pre, int(t) + srch + post
        if a < 0 or b > seg.n_samples:
            continue
        y = np.asarray(seg.codes[a:b]).astype(np.float64) * seg.volts_per_code
        k = int(t) - a                                                   # the trigger in y
        base = float(np.median(y[k - b0:k - b1]))
        ys = _smooth(y - base, sm)
        top = float(np.max(ys[k - srch:k + srch]))
        if top <= 0:
            continue
        above = np.flatnonzero(ys[k - srch:k + srch] >= top / 2)
        e = k - srch + int(above[0])                                     # the rising edge
        after = ys[e:e + post]
        hi = after[after >= top / 2]
        h = float(np.median(hi))
        over = np.flatnonzero(_smooth(after, 4 * sm) >= top / 2)         # smoothed more: the oscillation dips
        widths.append((over[-1] + 1 if len(over) else 0) / of.rate * 1e3)
        if e - pre < 0 or e + post > len(y):
            continue
        acc[edge0 - pre:edge0 + post] += (y[e - pre:e + post] - base) / h
        n += 1
    if n == 0:
        raise ValueError("no usable glitch among the picks")
    log(WHO, f"glitch template from {n} glitches: duration {np.median(widths):.1f} ms "
             f"({np.min(widths):.1f}..{np.max(widths):.1f})", True)
    return GlitchTemplate(acc / n, edge0, of.rate, n, pre_ms, post_ms, np.asarray(widths))


class _Fitter:
    """The FFT correlations of one filter: everything that does not depend on the window."""

    def __init__(self, of: "OptimumFilter", glitches: Sequence[GlitchTemplate]) -> None:
        self.of, self.N, self.band = of, of.N, of.band
        self.nb = int(of.band.sum())
        self.S = of.S[of.band]
        self.base_E = of.N * of.P[of.band] / (2 * of.dt)                # expected |noise|^2 for noise_scale 1
        self.G = [np.fft.rfft(g.template)[of.band] for g in glitches]

    def corr(self, Z: np.ndarray) -> np.ndarray:
        """c[tau] = sum_f Re(Z(f) e^{+i w tau}) for every tau (mod N): N/2 x irfft (no DC nor Nyquist in the band)."""
        full = np.zeros(self.N // 2 + 1, dtype=complex)
        full[self.band] = Z
        return 0.5 * self.N * np.fft.irfft(full, n=self.N)


def _fit_window(F: _Fitter, X: np.ndarray, scale: float, lags1: np.ndarray, lags2: np.ndarray,
                min_sep: int, lags_g: np.ndarray, iterations: int = 3) -> Dict[str, float]:
    E = F.base_E * scale ** 2
    S = F.S
    XX = float(np.sum(np.abs(X) ** 2 / E))
    n = float(np.sum(np.abs(S) ** 2 / E))
    c = F.corr(np.conj(S) * X / E)                                       # <S_tau, X>
    r = F.corr(np.abs(S) ** 2 / E)                                       # <S_0, S_delta>
    nu = F.nb - 1
    out: Dict[str, float] = {}
    # ---- one pulse, t within lags1 of the trigger
    c1 = c[lags1 % F.N]
    j = int(np.argmax(c1))
    t1, gain1 = int(lags1[j]), float(c1[j] ** 2 / n) if c1[j] > 0 else 0.0
    chi1 = XX - gain1
    out.update(chi2_1=chi1, amp1_single=float(c1[j] / n), shift1=float(t1))
    out["delta1"] = float(np.sqrt(max(chi1 - nu, 0.0) / gain1)) if gain1 > 0 else np.nan
    out["delta1_limit"] = float(F.nb ** 0.25 / np.sqrt(gain1)) if gain1 > 0 else np.nan

    # ---- two pulses: t1 near the trigger, t2 anywhere in lags2 (>= min_sep from t1); then t1 refined, ...
    def best_other(ta: int, cand: np.ndarray) -> Tuple[int, float, float, float]:
        cand = cand[np.abs(cand - ta) >= min_sep]
        ca, cb, rr = c[ta % F.N], c[cand % F.N], r[(cand - ta) % F.N]
        det = n * n - rr * rr
        with np.errstate(divide="ignore", invalid="ignore"):
            Aa, Ab = (n * ca - rr * cb) / det, (n * cb - rr * ca) / det
        gain = np.where((Aa > 0) & (Ab > 0) & (det > 0), Aa * ca + Ab * cb, -np.inf)
        k = int(np.argmax(gain))
        return int(cand[k]), float(gain[k]), float(Aa[k]), float(Ab[k])

    ta = t1
    tb, gain2, Aa, Ab = best_other(ta, lags2)
    for _ in range(iterations):                                          # the trigger's own time, given the other
        ta_new, g, A_a, A_b = best_other(tb, lags2)
        if not np.isfinite(g) or g <= gain2:
            break
        ta, gain2, Aa, Ab = ta_new, g, A_a, A_b
        tb_new, g, A_a, A_b = best_other(ta, lags2)
        if g > gain2:
            tb, gain2, Aa, Ab = tb_new, g, A_a, A_b
    if not np.isfinite(gain2):
        out.update(chi2_2=np.nan, delta2=np.nan, delta2_limit=np.nan, amp1=np.nan, amp2=np.nan, t1=np.nan, t2=np.nan,
                   amp_sigma=float(1 / np.sqrt(2 * n)))
    else:
        # the trigger is the LARGER of the two (the filter triggers on the larger one)
        if Ab > Aa:
            ta, tb, Aa, Ab = tb, ta, Ab, Aa
        chi2 = XX - gain2
        out.update(chi2_2=chi2, amp1=Aa, amp2=Ab, t1=float(ta), t2=float(tb),
                   delta2=float(np.sqrt(max(chi2 - nu, 0.0) / gain2)),
                   delta2_limit=float(F.nb ** 0.25 / np.sqrt(gain2)), amp_sigma=float(1 / np.sqrt(2 * n)))
    # ---- glitch: every template, the best one counts
    best: Optional[Tuple[float, float, float, int]] = None              # (gain, amp, lag, which template)
    for gi, G in enumerate(F.G):
        ng = float(np.sum(np.abs(G) ** 2 / E))
        cg = F.corr(np.conj(G) * X / E)[lags_g % F.N]
        k = int(np.argmax(cg))
        gain_g = float(cg[k] ** 2 / ng) if cg[k] > 0 else 0.0
        if best is None or gain_g > best[0]:
            best = (gain_g, float(cg[k] / ng), float(lags_g[k]), gi)
    if best is not None:
        gain_g, amp_g, lag_g, gi = best
        chig = XX - gain_g
        best_pulse = np.nanmin([chi1, out["chi2_2"]])
        out.update(chi2_g=chig, amp_g=amp_g, t_g=lag_g, glitch_lr=float(best_pulse - chig), glitch_id=float(gi),
                   delta_g=float(np.sqrt(max(chig - nu, 0.0) / gain_g)) if gain_g > 0 else np.nan)
    return out


def classify(of: "OptimumFilter", rec: Union["SegmentLike", "Recording"], res: "FilterResults",
             glitch: Union[None, GlitchTemplate, Sequence[GlitchTemplate]] = None, noise: str = "segment",
             search_ms: float = 0.5,
             pileup_ms: Tuple[float, float] = (-35.0, 150.0), min_sep_ms: float = 1.0,
             glitch_ms: float = 40.0, verbose: bool = True) -> None:
    """Fit the pulse, pile-up and (with `glitch`) glitch models to every trigger of `res` and store the results in
    res.of(seg).info, aligned with trig_samples (see the module doc):
        delta1, delta1_limit   one pulse: shape error and its noise limit (= chi2_triggers' delta)
        delta2, delta2_limit   two pulses: shape error and its noise limit
        amp1, amp2 [V]         the two pulses' amplitudes (amp1: the larger, the trigger), amp_sigma [V] (1 sigma)
        dt2_ms                 time of the second pulse relative to the first [ms] (< 0: it came before)
        glitch_lr              min(chi2_1, chi2_2) - chi2_g: > 0 the glitch template fits better
        glitch_id              which glitch template fitted best (glitch: a list of templates; the best counts)
        amp_g [V], delta_g     the glitch fit's height (plateau) and shape error
    noise: the noise level, as chi2_triggers ("segment": the resolution of the hour; None: the PSD).
    search_ms: the one-pulse time is searched within +- this of the trigger.
    pileup_ms: where the second pulse may be, relative to the trigger [ms]: from just after the window starts to
        before the template's tail leaves it (the window is the filter's: 328 ms, the pulse at 40 ms).
    min_sep_ms: two pulses closer than this are one (they merge; a fit cannot separate them).
    glitch_ms: the glitch's edge is searched within +- this of the trigger (the trigger is on one of its comb peaks).
    Then res.categorize(...) and res.select(...)."""
    from .recording import Recording as _Rec, as_segment
    glitches = [] if glitch is None else ([glitch] if isinstance(glitch, GlitchTemplate) else list(glitch))
    F = _Fitter(of, glitches)
    rate = of.rate
    m = max(0, int(round(search_ms * 1e-3 * rate)))
    lags1 = np.arange(-m, m + 1)
    onset = int(np.argmax(of.template > 0.02))
    lo = max(int(round(pileup_ms[0] * 1e-3 * rate)), -(onset - int(0.002 * rate)))
    hi = min(int(round(pileup_ms[1] * 1e-3 * rate)), of.N - of.n_template)
    lags2 = np.arange(lo, hi + 1)
    gm = int(round(glitch_ms * 1e-3 * rate))
    lags_g = np.arange(-gm, gm + 1)                                      # the edge at tau_M + lag
    min_sep = max(1, int(round(min_sep_ms * 1e-3 * rate)))
    keys = ["delta1", "delta1_limit", "delta2", "delta2_limit", "amp1", "amp2", "amp_sigma", "dt2_ms", "chi2_1",
            "chi2_2"] + (["glitch_lr", "glitch_id", "amp_g", "delta_g", "chi2_g"] if glitches else [])
    for r in res:
        seg = rec.segment(r.segment) if isinstance(rec, _Rec) else as_segment(rec)
        if noise == "segment":
            scale = r.sigma / of.sigma_theory
        elif noise is None:
            scale = 1.0
        else:
            raise ValueError(f"noise must be 'segment' or None, not {noise!r}")
        info = {k: np.full(len(r.trig_samples), np.nan) for k in keys}
        for i, t in enumerate(np.asarray(r.trig_samples, dtype=np.int64)):
            a = int(t) - of.tau_M
            if a < 0 or a + of.N > seg.n_samples:
                continue
            x = np.asarray(seg.codes[a:a + of.N]).astype(np.float64) * seg.volts_per_code
            X = np.fft.rfft(x)[of.band]
            f = _fit_window(F, X, scale, lags1, lags2, min_sep, lags_g)
            f["dt2_ms"] = (f["t2"] - f["t1"]) / rate * 1e3 if np.isfinite(f.get("t2", np.nan)) else np.nan
            for k in keys:
                info[k][i] = f.get(k, np.nan)
        for k in ("glitch_lr", "glitch_id", "amp_g", "delta_g", "chi2_g", "category"):   # from an earlier run
            r.info.pop(k, None)
        r.info.update(info)
    if verbose:
        n = sum(len(r.trig_samples) for r in res)
        log(WHO, f"{n} triggers fitted with one pulse, two pulses"
                 + (f", {len(glitches)} glitch template(s)" if glitches else ""), True)


def _unexplained(res: "FilterResults", min_delta: float, max_delta: float, n_noise: float,
                 min_lr: float) -> List[Tuple[int, int]]:
    """Triggers no model explains: not saturated, one pulse fits badly (delta1 > min_delta), two pulses too, and no
    glitch template yet (glitch_lr <= min_lr). The candidates for a new glitch template."""
    out = []
    for r in res:
        I = r.info
        n = len(r.trig_samples)
        sat = np.asarray(r.trig_saturated, dtype=bool) if len(r.trig_saturated) == n else np.zeros(n, bool)
        bad2 = ~(I["delta2"] <= np.fmax(max_delta, n_noise * I["delta2_limit"]))
        lr = I.get("glitch_lr", np.full(n, -np.inf))
        m = ~sat & (I["delta1"] > min_delta) & bad2 & ~(lr > min_lr)
        out += [(r.segment, int(t)) for t in r.trig_samples[m]]
    return out


def auto_glitches(of: "OptimumFilter", rec: Union["SegmentLike", "Recording"], res: "FilterResults",
                  library: Sequence[GlitchTemplate] = (), min_delta: float = 1.2, min_count: int = 5,
                  max_templates: int = 3, max_delta: float = 0.4, n_noise: float = 3.0, min_lr: float = 25.0,
                  min_explained: float = 0.5, verbose: bool = True, **kw: Any) -> List[GlitchTemplate]:
    """Find the glitches of this measurement BY THEMSELVES, also when they are not all alike:

        1. fit every trigger with one pulse, two pulses and the glitch templates known so far (`library`: e.g. the
           ones saved from earlier measurements)
        2. the triggers NOTHING explains (not saturated, delta1 > min_delta, two pulses neither, no template with
           glitch_lr > min_lr) are glitches of a kind not known yet: if there are at least min_count, their average
           is a new template
           - kept only if it then explains at least min_explained (half) of them (and >= min_count): leftovers with
             no common shape (burst pairs, jumps of the baseline) give an average that fits none, and stay 'bad'
        3. again from 1., up to max_templates new templates, until fewer than min_count are left unexplained

    No glitches in the measurement: no template, nothing removed (the pulse models explain everything).
    Returns the templates (library + new); classify() has been run with all of them, so res is ready for
    res.categorize(...). kw: as build_glitch_template (pre_ms, post_ms, ...)."""
    templates = list(library)
    classify(of, rec, res, glitch=templates or None, verbose=False)
    for k in range(max_templates):
        picks = _unexplained(res, min_delta, max_delta, n_noise, min_lr)
        if len(picks) < min_count:
            if verbose:
                log(WHO, f"{len(picks)} triggers left that nothing explains (< {min_count}): no new glitch template",
                    True)
            break
        g = build_glitch_template(of, rec, picks, **kw)
        g.name = f"auto {len(templates) + 1}"
        classify(of, rec, res, glitch=templates + [g], verbose=False)
        explained = len(picks) - len(_unexplained(res, min_delta, max_delta, n_noise, min_lr))
        if explained < max(min_count, min_explained * len(picks)):
            # the leftovers have no common shape (pairs, baseline jumps...): this average explains too few of them
            if verbose:
                log(WHO, f"a template of the {len(picks)} unexplained triggers explains only {explained}: not kept "
                         f"(they have no common shape; they stay 'bad')", True)
            classify(of, rec, res, glitch=templates or None, verbose=False)
            break
        templates.append(g)
    if verbose:
        log(WHO, f"{len(templates)} glitch template(s): " + ", ".join(
            f"{g.name or i} ({g.n_used} glitches, {np.median(g.widths_ms):.1f} ms)" for i, g in enumerate(templates)),
            True)
    return templates


def auto_classify(of: "OptimumFilter", rec: Union["SegmentLike", "Recording"], res: "FilterResults",
                  library: Sequence[GlitchTemplate] = (), max_delta: float = 0.4, n_noise: float = 3.0,
                  min_lr: float = 25.0, limit_v: Optional[float] = 1.0, add_second: bool = True,
                  verbose: bool = True, **kw: Any) -> Tuple["FilterResults", List[GlitchTemplate]]:
    """Everything in one call, for a new measurement:

        res = of.apply(rec, events, k=K_OF)
        final, glitches = auto_classify(of, rec, res)          # final: the clean events; res: every trigger, categorized

    1. chi2_triggers: shape error delta and the saturated (clipped) triggers
    2. truncated_fit_triggers (limit_v; None: skip): the amplitude of the saturated ones
    3. auto_glitches: one-pulse, two-pulse and glitch fits; glitch templates learned from THIS measurement (plus
       `library`, e.g. GlitchTemplate.load of earlier ones)
    4. categorize (max_delta, n_noise, min_lr) and select pulse / pileup / saturated, with_refit (add_second: the
       second pulse of each pile-up becomes an event)
    Returns (final results, glitch templates). kw: as auto_glitches (min_delta, min_count, max_templates...)."""
    of.chi2_triggers(rec, res)
    if limit_v is not None and any(np.any(r.trig_saturated) for r in res):
        of.truncated_fit_triggers(rec, res, limit_v=limit_v)
    templates = auto_glitches(of, rec, res, library=library, max_delta=max_delta, n_noise=n_noise, min_lr=min_lr,
                              verbose=verbose, **kw)
    res.categorize(max_delta=max_delta, n_noise=n_noise, min_lr=min_lr if templates else None, verbose=verbose)
    final = res.select(("pulse", "pileup", "saturated", "edge")).with_refit(add_second=add_second)
    if verbose:
        log(WHO, f"{sum(len(r.trig_samples) for r in final)} events kept of {sum(len(r.trig_samples) for r in res)} "
                 f"triggers", True)
    return final, templates
