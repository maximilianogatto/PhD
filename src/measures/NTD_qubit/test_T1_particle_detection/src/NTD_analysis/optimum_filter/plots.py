"""Figures. Kept apart from the computing classes, so those stay fast and can run without a display.

Every function takes the objects of the package and an optional matplotlib Axes, and returns the Axes.
Several NoiseLayouts (e.g. two voltage sources) can be drawn on the same axes to compare them.

Style: extra keyword arguments go to the MAIN curve of each plot and override the defaults, with matplotlib's usual
names and aliases (color/c, lw/linewidth, ls/linestyle, alpha, label, marker, zorder, ...):

    plot_noise_asd(nl, color="red", lw=1.5, label="commercial")
    ax = plot_noise_asd(nl1, color="tab:blue"); plot_noise_asd(nl2, ax=ax, color="tab:red", ls="--")
    plot_noise_asd(nl1, nl2, colors=["k", "r"])          # one colour per layout
Titles, limits and scales: change them on the returned Axes (ax.set_title(...), ax.set_xlim(...)).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Type, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.cbook import normalize_kwargs
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

if TYPE_CHECKING:                                   # only for the type hints: no import at run time
    from .noise_layout_maker import NoiseLayout
    from .optimum_filter import OptimumFilter
    from .peak_layout_maker import PeakLayout
    from .pretrigger import Events
    from .recording import Recording, SegmentLike
    from .spectral_lines import LineModulation


def _ax(ax: Optional[Axes], figsize: Tuple[float, float] = (10, 4.5)) -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def _style(defaults: Dict[str, Any], user: Dict[str, Any], artist: Type[Artist] = Line2D) -> Dict[str, Any]:
    """defaults overridden by the user's keywords; aliases unified first (lw = linewidth), so they do not clash."""
    return {**normalize_kwargs(defaults, artist), **normalize_kwargs(user, artist)}


def _minmax_blocks(codes: np.ndarray, n_blocks: int, chunk: int = 5_000_000) -> Tuple[np.ndarray, np.ndarray, int]:
    """(min, max, block) of codes in n_blocks equal blocks, reading chunk by chunk (no full copy in memory)."""
    block = max(1, len(codes) // n_blocks)
    m = len(codes) // block
    lo, hi = np.empty(m), np.empty(m)
    step = max(1, chunk // block) * block
    for s0 in range(0, m * block, step):
        x = np.asarray(codes[s0:min(s0 + step, m * block)])
        x = x.reshape(-1, block)
        lo[s0 // block:s0 // block + len(x)] = x.min(axis=1)
        hi[s0 // block:s0 // block + len(x)] = x.max(axis=1)
    return lo, hi, block


def plot_events(rec: Union[SegmentLike, Recording], events: Union[Events, Sequence[Events]], ax: Optional[Axes] = None,
                n_blocks: int = 3000, unit: str = "mV", segments: Optional[Sequence[int]] = None,
                start_s: float = 0.0, stop_s: Optional[float] = None, **kw: Any) -> Axes:
    """The signal with the events marked. Signal in mV (absolute voltage) or unit="codes".

    One segment: plot_events(seg, events).
    Several segments one after the other: plot_events(rec, [events0, events1], segments=[0, 1]) (a Recording and one
    Events per segment; segments defaults to 0, 1, ...). Time counts from the start of the first one.
    A time range: start_s / stop_s [s, from the start of the first segment], e.g. start_s=600, stop_s=1200. Only
    that range is read and drawn at full resolution (ax.set_xlim would only enlarge the coarse overview).
    Time axis in minutes, or in seconds for ranges shorter than 10 min.

    The range is split into n_blocks blocks (about one per pixel across the figure) and each block is drawn as a
    vertical line from its minimum to its maximum: a pulse is always the maximum of its block, so every pulse shows
    as a spike however long the range. **kw: style of the signal (color, lw, alpha, label, ...).
    Returns the Axes: change the title, labels, limits... on it (ax.set_title(...), ax.set_xlim(...))."""
    from .recording import Recording as _Rec, as_segment
    if isinstance(events, (list, tuple)):
        if not isinstance(rec, _Rec):
            raise TypeError("several Events need the Recording they come from")
        idx = list(range(len(events))) if segments is None else list(segments)
        pairs = [(rec.segment(i), e) for i, e in zip(idx, events)]
        name = rec.name
    else:
        pairs = [(as_segment(rec), events)]
        name = pairs[0][0].name
    total = sum(seg.duration_s for seg, _ in pairs)
    t_a, t_b = max(0.0, start_s), min(total, total if stop_s is None else stop_s)
    if t_b <= t_a:
        raise ValueError(f"empty time range {start_s}..{stop_s} s (the data last {total:.0f} s)")
    per, tunit = (1.0, "s") if t_b - t_a < 600 else (60.0, "min")
    ax = _ax(ax, (14, 3.5))
    t0, n_ev, first = 0.0, 0, True
    style = _style(dict(color="tab:blue", lw=0.8), kw, LineCollection)
    for seg, ev in pairs:
        a = max(0, seg.s2n(t_a - t0)); b = min(seg.n_samples, seg.s2n(t_b - t0))
        if b > a:
            scale, offset = (seg.volts_per_code * 1e3, seg.offset_v * 1e3) if unit == "mV" else (1.0, 0.0)

            def conv(c: Any, scale: float = scale, offset: float = offset) -> np.ndarray:
                return offset + np.asarray(c, dtype=np.float64) * scale
            nb = max(1, int(n_blocks * (b - a) / seg.rate / (t_b - t_a)))
            lo, hi, block = _minmax_blocks(seg.codes[a:b], nb)
            t = (t0 + (a + (np.arange(len(lo)) + 0.5) * block) / seg.rate) / per
            ax.vlines(t, conv(lo), conv(hi), **(style if first else {k: v for k, v in style.items() if k != "label"}))
            pk = ev.peaks[(ev.peaks >= a) & (ev.peaks < b)]
            ax.plot((t0 + pk / seg.rate) / per, conv(seg.codes[pk]), "x", color="red", ms=5,
                    label="events" if first else "_nolegend_")
            n_ev += len(pk)
            first = False
        t0 += seg.duration_s
    for line in ax.get_lines():                                     # the count of all events in the legend
        if line.get_label() == "events":
            line.set_label(f"{n_ev} events")
    ax.set_xlabel(f"time [{tunit}]"); ax.set_ylabel("signal [mV]" if unit == "mV" else "code")
    ax.set_title(name); ax.legend()
    return ax


def plot_noise_asd(*layouts: NoiseLayout, labels: Optional[Sequence[str]] = None, ax: Optional[Axes] = None,
                   kind: str = "asd", peaks: bool = False, prominence: float = 1.0, max_labels: int = 15,
                   colors: Optional[Sequence[str]] = None, **kw: Any) -> Axes:
    """Noise spectrum of one or more NoiseLayouts (e.g. two voltage sources), log-log.
    kind="asd": amplitude spectral density [V/sqrt(Hz)];  kind="psd": power spectral density [V^2/Hz] (= asd^2).
    peaks=True: mark the spectral lines (NoiseLayout.lines, `prominence` in decades of power) with an x, and write
    the frequency of the `max_labels` strongest above them.
    colors: one colour per layout.  **kw: style of the spectrum curve(s) (color, lw, ls, alpha, label, ...)."""
    if kind not in ("asd", "psd"):
        raise ValueError("kind must be 'asd' or 'psd'")
    ax = _ax(ax)
    for i, nl in enumerate(layouts):
        label = labels[i] if labels else nl.seg.name
        y = nl.asd if kind == "asd" else nl.psd
        df = nl.freq[1] - nl.freq[0]
        style = _style(dict(lw=0.8, label=f"{label} ({nl.n_psd:,} windows, step {df:.2f} Hz)"), kw)
        if colors is not None:
            style["color"] = colors[i]
        (line,) = ax.loglog(nl.freq[1:], y[1:], **style)
        if peaks:
            lf, lp = nl.lines(prominence)
            ly = np.sqrt(lp) if kind == "asd" else lp
            mark = line.get_color() if (len(layouts) > 1 or "color" in style) else "red"
            ax.plot(lf, ly, "x", color=mark, ms=6, mew=1.2, label="_nolegend_")          # marks: not in the legend
            for x_, y_ in zip(lf[:max_labels], ly[:max_labels]):
                ax.annotate(f"{x_:.0f}", (x_, y_), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7)
    ax.grid(True, which="both", alpha=0.3)
    ax.set_xlabel("frequency [Hz]")
    ax.set_ylabel("noise ASD [V/$\\sqrt{Hz}$]" if kind == "asd" else "noise PSD [V$^2$/Hz]")
    ax.legend()
    return ax


def plot_noise_psd(*layouts: NoiseLayout, labels: Optional[Sequence[str]] = None, ax: Optional[Axes] = None,
                   peaks: bool = False, prominence: float = 1.0, max_labels: int = 15,
                   colors: Optional[Sequence[str]] = None, **kw: Any) -> Axes:
    """Power spectral density [V^2/Hz] of one or more NoiseLayouts: plot_noise_asd(..., kind="psd")."""
    return plot_noise_asd(*layouts, labels=labels, ax=ax, kind="psd", peaks=peaks, prominence=prominence,
                          max_labels=max_labels, colors=colors, **kw)


def plot_noise_selection(*layouts: NoiseLayout, labels: Optional[Sequence[str]] = None,
                         axes: Optional[Sequence[Axes]] = None, bins: int = 120, **kw: Any) -> Sequence[Axes]:
    """Histogram of the rms of every candidate noise window (its std, in mV), one panel per NoiseLayout:
    kept windows in blue, dropped ones in grey, the band limits mean +- n_std * std as dashed lines.

    A clean noise sample is one narrow peak. A long tail to the right means windows that still hold pulses, glitches
    or steps; the threshold should cut that tail without biting into the peak.
    **kw: style of the KEPT histogram (color, alpha, ...)."""
    if axes is None:
        _, ax_arr = plt.subplots(1, len(layouts), figsize=(6.5 * len(layouts), 4), squeeze=False)
        axes = list(ax_arr[0])
    for i, (nl, ax) in enumerate(zip(layouts, axes)):
        to_mv = nl.seg.volts_per_code * 1e3
        rms, keep = nl.stds * to_mv, nl.keep
        hi = np.percentile(rms, 99.5) if len(rms) else 1.0                  # cut the far tail so the peak stays readable
        edges = np.linspace(rms.min() if len(rms) else 0.0, max(hi, nl.limit * to_mv * 1.15), bins)
        pm = "+-" if nl.two_sided else "+"
        n_out = int((rms > edges[-1]).sum())
        ax.hist(rms[keep], list(edges),
                **_style(dict(color="tab:blue", label=f"kept {keep.sum():,} ({100 * keep.mean():.0f}%)"), kw, Patch))
        ax.hist(rms[~keep], list(edges), color="0.7", label=f"dropped {(~keep).sum():,}"
                + (f" ({n_out:,} beyond the axis)" if n_out else ""))
        band = (f"{nl.limit_low * to_mv:.2f} .. " if nl.two_sided else "< ") + f"{nl.limit * to_mv:.2f} mV"
        ax.axvline(nl.limit * to_mv, color="k", ls="--", lw=1.2, label=f"kept {band} (mean {pm} {nl.n_std:g} std)")
        if nl.two_sided:
            ax.axvline(nl.limit_low * to_mv, color="k", ls="--", lw=1.2)
        ax.axvline(rms.mean(), color="k", ls=":", lw=1.2, label=f"mean {rms.mean():.2f} mV" + (" (centre of the band)" if nl.two_sided else ""))
        ax.set_yscale("log")
        ax.set_xlabel("window rms [mV]"); ax.set_ylabel("windows")
        ax.set_title(f"{labels[i] if labels else nl.seg.name}: {nl.nsl / nl.seg.rate * 1e3:.0f} ms windows")
        ax.legend(fontsize=8)
    return axes


def plot_pulses(peak: PeakLayout, n: int = 9, ax: Optional[Axes] = None, **kw: Any) -> Axes:
    """The kept pulses (grey, normalised to peak 1) and the template (black). **kw: style of the template curve."""
    ax = _ax(ax)
    t = (np.arange(peak.nsl) - peak.pre) / peak.seg.rate * 1e3
    for k in np.linspace(0, len(peak.amps) - 1, min(n, len(peak.amps))).astype(int):
        ax.plot(t, peak.pulses[k] / peak.amps[k], color="0.75", lw=0.6)
    ax.plot(t, peak.template_raw, color="tab:blue", lw=0.9, label="average")
    ax.plot(t, peak.template, **_style(dict(color="k", lw=1.3, label="template"), kw))
    ax.set_xlabel("time from the peak [ms]"); ax.set_ylabel("amplitude / peak"); ax.legend()
    ax.set_title(f"{peak.seg.name}: template from {len(peak.amps)} pulses")
    return ax


def plot_pulse_vs_noise(peak: PeakLayout, noise: NoiseLayout, amplitude: Optional[float] = None,
                        ax: Optional[Axes] = None, **kw: Any) -> Axes:
    """Template power spectrum (scaled to a pulse of `amplitude` V) against the noise PSD: where they cross is where
    the pulse stops carrying information. **kw: style of the pulse curve."""
    ax = _ax(ax)
    a = np.median(peak.amps) if amplitude is None else amplitude
    f = np.fft.rfftfreq(peak.nsl, 1 / peak.seg.rate)
    ax.loglog(f[1:], peak.template_psd(a)[1:], **_style(dict(color="navy", lw=0.8, label=f"pulse of {a * 1e3:.1f} mV"), kw))
    ax.loglog(noise.freq[1:], noise.psd[1:], color="k", lw=0.8, label="noise")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_xlabel("frequency [Hz]"); ax.set_ylabel("PSD [V$^2$/Hz]"); ax.legend()
    ax.set_title(peak.seg.name)
    return ax


def plot_filter(of: OptimumFilter, ax: Optional[Sequence[Axes]] = None, **kw: Any) -> Sequence[Axes]:
    """|H(f)|^2 normalised (left) and the filter response to the template (right; must peak at 1 at lag 0).
    **kw: style of the |H|^2 curve."""
    if ax is None:
        _, ax = plt.subplots(1, 2, figsize=(14, 4))
    h2 = np.abs(of.H) ** 2
    ax[0].loglog(of.freq[1:], h2[1:] / h2.max(), **_style(dict(color="tab:green", lw=0.8), kw))
    ax[0].axvline(of.f_max, color="r", ls=":", label=f"f_max {of.f_max:.0f} Hz")
    ax[0].set_xlabel("frequency [Hz]"); ax[0].set_ylabel("|H|$^2$ (normalised)"); ax[0].legend()
    r = np.roll(of.response(), of.N // 2 - of.tau_M)                  # t = tau_M in the middle
    lag_ms = (np.arange(of.N) - of.N // 2) * of.dt * 1e3                # time from tau_M
    ax[1].plot(lag_ms, r, color="k", lw=0.8)
    ax[1].axvline(0, color="r", ls=":")
    ax[1].set_xlabel("t - tau_M [ms]"); ax[1].set_ylabel("filter output / A"); ax[1].set_title("response to the template")
    return ax


def plot_line_modulation(mods: Sequence[LineModulation], references: Optional[Dict[str, float]] = None,
                         ax: Optional[Axes] = None, **kw: Any) -> Axes:
    """Envelope spectrum of each line (how its amplitude changes in time), with the slow references and their
    harmonics as dotted lines. Each curve stops at the fastest modulation its band-pass can see (valid_Hz). A sharp peak on a reference names the source (e.g. the pulse tube at 1.4 Hz).
    **kw: style of the curves."""
    from .spectral_lines import REFERENCES
    references = REFERENCES if references is None else references
    ax = _ax(ax)
    for m in mods:
        cut = f" (valid to {m.valid_Hz:.1f} Hz)" if m.valid_Hz < float(m.freq[-1]) + 0.5 and m.valid_Hz < 9.5 else ""
        ax.semilogy(m.freq, m.psd, **_style(dict(lw=0.9, label=f"{m.f0:.1f} Hz line{cut}"
                                                  + (f": {m.match()}" if m.match() else "")), kw))
    fmax = max(float(m.freq[-1]) for m in mods) if mods else 10.0
    for j, (name, ref) in enumerate(references.items()):
        if ref > fmax:
            continue
        for h in range(1, int(fmax / ref) + 1):
            ax.axvline(h * ref, color=f"C{(j + 5) % 10}", ls=":", lw=0.8, label=name if h == 1 else "_nolegend_")
    ax.set_xlabel("modulation frequency [Hz]"); ax.set_ylabel("envelope PSD (normalised)")
    ax.set_title("how the amplitude of each line changes in time"); ax.legend(fontsize=8)
    return ax


def plot_slow_psd(freq: np.ndarray, psd: np.ndarray, references: Optional[Dict[str, float]] = None,
                  fmax: float = 15.0, prominence: float = 0.7, ax: Optional[Axes] = None, **kw: Any) -> Axes:
    """The slow part of the noise from spectral_lines.slow_psd (fine resolution), lines marked with their frequency,
    the slow references and their harmonics as dotted lines. **kw: style of the curve."""
    from .spectral_lines import REFERENCES, find_lines
    references = REFERENCES if references is None else references
    ax = _ax(ax)
    m = (freq > 0) & (freq <= fmax)
    f, p = freq[m], psd[m]
    ax.semilogy(f, p, **_style(dict(lw=0.8, color="tab:blue", label=f"step {freq[1] - freq[0]:.3f} Hz"), kw))
    pk, _ = find_lines(np.r_[0.0, f], np.r_[p[0], p], prominence)       # find_lines skips index 0
    pk = pk - 1
    ax.plot(f[pk], p[pk], "rx", label="_nolegend_")
    for k in pk:
        ax.annotate(f"{f[k]:.2f}", (f[k], p[k]), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7)
    for j, (name, ref) in enumerate(references.items()):
        if ref > fmax:
            continue
        for h in range(1, int(fmax / ref) + 1):
            ax.axvline(h * ref, color=f"C{(j + 5) % 10}", ls=":", lw=0.8, label=f"{name} x n" if h == 1 else "_nolegend_")
    ax.set_xlabel("frequency [Hz]"); ax.set_ylabel("PSD [V$^2$/Hz]"); ax.legend(fontsize=8)
    return ax


def plot_heights(events: Union[Events, Sequence[Events]], rec: Optional[Union[SegmentLike, Recording]] = None,
                 bins: Union[int, Sequence[float]] = 60,
                 mirror: bool = True, threshold: bool = True, ax: Optional[Axes] = None,
                 range_mv: Optional[Tuple[float, float]] = None, **kw: Any) -> Axes:
    """Histogram of the pre-trigger heights, with LOG bins and log axes (the heights span decades; linear bins put
    almost everything in the first one). In mV if `rec` is given, else in codes.

    Several segments in one histogram: pass a list of Events (one per segment) and the Recording, e.g.
        plot_heights([events0, events1], rec)                  # the first 2 hours

    mirror=True also draws the depth of the MIRROR triggers (the same search on the inverted signal: pure noise,
    since pulses only go up). Where the two histograms overlap, the events are as large as noise excursions:
    probably noise triggers. Real pulses are where the events go on and the mirror has stopped.
    The dashed line is the median threshold k * sigma (threshold=False: not drawn).

    To compare two data sets on one plot, give both the SAME bin edges and the same axes:
        edges = np.geomspace(30, 3000, 50)                     # in mV (or codes without rec)
        ax = plot_heights(ev_free, seg_free, bins=edges, mirror=False, threshold=False, label="free")
        plot_heights(ev_source, seg_source, bins=edges, mirror=False, threshold=False, ax=ax,
                     histtype="step", lw=2, color="tab:red", label="source")
    range_mv: (from, to) only the heights in this range, e.g. (20, 500) for 20..500 mV (codes without rec); an int
    `bins` is then spread over that range, and the counts in the legend are of the events inside it.
    **kw: style of the events histogram (color, alpha, histtype, lw, label, ...). Returns the Axes: change the
    title, labels, limits... on it.
    Optimum-filter amplitudes: the same plot with dataclasses.replace(events, heights=amplitudes / volts_per_code)."""
    from .pretrigger import Events as _Events
    from .recording import Recording as _Rec, as_segment
    n_seg = 1
    if isinstance(events, (list, tuple)):                         # several segments: one histogram of all of them
        n_seg = len(events)
        events = _Events.join(list(events), [0] * n_seg)          # only heights/sigma are used here
    assert isinstance(events, _Events)
    src = rec if isinstance(rec, _Rec) and len(rec) > 1 else (as_segment(rec) if rec is not None else None)
    ax = _ax(ax)
    scale, unit = (src.volts_per_code * 1e3, "mV") if src is not None else (1.0, "codes")
    h = np.asarray(events.heights, dtype=float) * scale
    neg = np.asarray(events.false_heights, dtype=float) * scale if mirror else np.zeros(0)
    h, neg = h[np.isfinite(h) & (h > 0)], neg[np.isfinite(neg) & (neg > 0)]
    if range_mv is not None:
        lo_r, hi_r = float(range_mv[0]), float(range_mv[1])
        h, neg = h[(h >= lo_r) & (h <= hi_r)], neg[(neg >= lo_r) & (neg <= hi_r)]
    both = np.r_[h, neg]
    if len(both) == 0:
        ax.set_title("no events" + (f" in {range_mv[0]:g}..{range_mv[1]:g} {unit}" if range_mv else "")); return ax
    lo_e, hi_e = (max(lo_r, 1e-12), hi_r) if range_mv is not None else (both.min(), both.max() * 1.001)
    edges = (np.geomspace(lo_e, hi_e, bins + 1) if isinstance(bins, (int, np.integer))
             else np.asarray(bins, dtype=float))
    ax.hist(h, list(edges), **_style(dict(color="tab:blue", label=f"{len(h):,} events"), kw, Patch))
    if mirror and len(neg):
        ax.hist(neg, list(edges), histtype="step", color="0.3", lw=1.3,
                label=f"{len(neg):,} mirror triggers (noise)")
    if threshold and len(events.sigma):
        thr = float(events.params.get("k", np.nan)) * float(np.median(events.sigma)) * scale
        ax.axvline(thr, color="k", ls="--", lw=1, label=f"threshold k sigma = {thr:,.1f} {unit} (median)")
    ax.set_xscale("log"); ax.set_yscale("log")
    if range_mv is not None:
        ax.set_xlim(lo_e, hi_e)
    ax.set_xlabel(f"height above the local baseline [{unit}]"); ax.set_ylabel("events per bin")
    ax.set_title((src.name + ": " if src is not None else "") + "pre-trigger heights"
                 + (f", {n_seg} segments" if n_seg > 1 else "")); ax.legend(fontsize=8)
    return ax


def plot_pretrigger(rec: SegmentLike, events: Optional[Events] = None, start_s: float = 0.0, duration_s: float = 10.0,
                    window_s: float = 0.5, max_points: int = 3000, unit: str = "mV", ax: Optional[Axes] = None,
                    **kw: Any) -> Axes:
    """The raw data of a stretch with what the pre-trigger used on it: the local baseline, the threshold
    baseline + k sigma, the mirror threshold baseline - k sigma, the events and the mirror triggers.

    With `events`, baseline and thresholds are the EXACT curves of the search (Events.view). Without, only the raw
    data and a local baseline computed on this stretch (blocks of window_s) are drawn. Long stretches are drawn as
    one vertical min..max line per block (~one per pixel), so no pulse disappears when thinning. y axis in mV (absolute
    voltage, as plot_events) or unit="codes"; time in seconds from the start of the segment.
    **kw: style of the raw-data trace."""
    from .recording import as_segment
    rec = as_segment(rec)
    from .pretrigger import local_baseline
    ax = _ax(ax, (14, 4))
    start, n = rec.s2n(start_s), rec.s2n(duration_s)
    n = min(n, rec.n_samples - start)
    if events is not None and len(events.chunks):
        v = events.view(rec, start, n)
    else:
        raw = rec.window(start, n)
        v = dict(sample=np.arange(start, start + n), raw=raw, baseline=local_baseline(raw, rec.rate, window_s))
    if unit == "mV":                                                # same affine scale for every curve
        v = {key: (val if key == "sample" else rec.to_volts(val) * 1e3) for key, val in v.items()}
    conv = (lambda c: rec.to_volts(c) * 1e3) if unit == "mV" else (lambda c: np.asarray(c, dtype=np.float64))
    t = v["sample"] / rec.rate
    block = max(1, n // max_points)
    if block > 1:                                                   # min..max band per block
        m = n // block
        tb = t[:m * block].reshape(m, block).mean(axis=1)
        rb = v["raw"][:m * block].reshape(m, block)
        ax.vlines(tb, rb.min(axis=1), rb.max(axis=1), **_style(dict(color="0.6", lw=0.8, label="raw (min..max)"),
                                                               kw, LineCollection))
        thin = slice(None, None, block)
    else:
        ax.plot(t, v["raw"], **_style(dict(color="0.5", lw=0.6, label="raw"), kw))
        thin = slice(None)
    ax.plot(t[thin], v["baseline"][thin], color="tab:orange", lw=1.4, label="local baseline")
    if "threshold" in v:
        k = events.params.get("k") if events is not None else None
        ax.plot(t[thin], v["threshold"][thin], color="tab:red", ls="--", lw=1, label=f"threshold (+{k} sigma)")
        ax.plot(t[thin], v["mirror"][thin], color="0.3", ls="--", lw=0.8, label=f"mirror threshold (-{k} sigma)")
    if events is not None:
        inside = (events.peaks >= start) & (events.peaks < start + n)
        p = events.peaks[inside]
        ax.plot(p / rec.rate, conv(rec.codes[p]), "rv", ms=7, label=f"{inside.sum()} events")
        fi = (events.false_peaks >= start) & (events.false_peaks < start + n)
        q = events.false_peaks[fi]
        if len(q):
            ax.plot(q / rec.rate, conv(rec.codes[q]), "k^", ms=6, label=f"{fi.sum()} mirror triggers")
    ax.set_xlabel("time in the segment [s]"); ax.set_ylabel("signal [mV]" if unit == "mV" else "code")
    ax.set_title(f"{rec.name}: {start_s:g} .. {start_s + n / rec.rate:g} s"); ax.legend(fontsize=8, loc="upper right")
    return ax


def plot_pulse_fits(rec: Union[SegmentLike, Recording], fits: Any,
                    events_idx: Union[Sequence[int], Dict[int, Sequence[int]]], ncols: int = 3, unit: str = "mV",
                    seed: bool = True, residual: bool = True, xlim_ms: Optional[Tuple[float, float]] = (-5.0, 40.0),
                    axes: Optional[Sequence[Axes]] = None) -> Sequence[Axes]:
    """One panel per event: the RAW data (grey), the fit (red), the seed it started from (blue dashed, seed=True) and
    a dotted vertical line at the fitted onset t0; below it the residual data - fit with a band of +-3 x the noise
    before the pulse (residual=True). Baseline (fitted) removed; time in ms from the pre-trigger peak.
    Title: fitted height, time constants, chi2_red, shape error, and which seed won.
    axes: give your own list of top axes (then no residual panels). Returns the top axes.

    Several segments (e.g. the best of 24 hours): the Recording, the list of PulseFits (fit_segments) and
    {segment: [events]} (best_of):
        plot_pulse_fits(rec, fits_24h, best_of(fits_24h, 10, max_shape_dev=0.3))"""
    from .pulse_fit import pulse_model
    from .recording import Recording as _Rec, as_segment
    items: List[Tuple[Any, Any, int, str]] = []                  # (segment, its PulseFits, event, title prefix)
    if isinstance(events_idx, dict):
        by_seg = {int(f.segment): f for f in (fits if isinstance(fits, (list, tuple)) else [fits])}
        for s, evs in events_idx.items():
            sg = rec.segment(int(s)) if isinstance(rec, _Rec) else as_segment(rec)
            items += [(sg, by_seg[int(s)], int(e), f"seg {s} ") for e in evs]
    else:
        sg = as_segment(rec)
        items = [(sg, fits, int(e), "") for e in events_idx]
    n = len(items)
    res_axes: List[Optional[Axes]] = [None] * n
    if axes is None:
        nrows = int(np.ceil(n / ncols))
        fig = plt.figure(figsize=(5.2 * ncols, (4.2 if residual else 3.2) * nrows))
        if residual:
            gs = fig.add_gridspec(2 * nrows, ncols, height_ratios=[3, 1] * nrows)
            axes = [fig.add_subplot(gs[2 * (j // ncols), j % ncols]) for j in range(n)]
            res_axes = [fig.add_subplot(gs[2 * (j // ncols) + 1, j % ncols], sharex=axes[j]) for j in range(n)]
        else:
            gs = fig.add_gridspec(nrows, ncols)
            axes = [fig.add_subplot(gs[j // ncols, j % ncols]) for j in range(n)]
    for ax, rax, (seg, fits, e, prefix) in zip(axes, res_axes, items):
        scale = seg.volts_per_code * 1e3 if unit == "mV" else 1.0
        pre, post = seg.s2n(fits.window_ms[0] * 1e-3), seg.s2n(fits.window_ms[1] * 1e-3)
        r = fits.row(int(e))
        p = int(fits.peaks[r])
        lo, hi = max(0, p - pre), min(seg.n_samples, p + post)
        t = (np.arange(lo, hi) - p) / seg.rate
        y = seg.window(lo, hi - lo)
        ok = bool(fits.ok[r])
        base = fits.params[r, -1] if ok else float(np.median(y[:max(1, pre // 2)]))
        ax.plot(t * 1e3, (y - base) * scale, color="0.6", lw=0.6, label="data")
        if seed and len(fits.seeds) and np.isfinite(fits.seeds[r]).all():
            ax.plot(t * 1e3, (pulse_model(t, *fits.seeds[r]) - base) * scale, "--", color="tab:blue", lw=1, label="seed")
        if ok:
            model = pulse_model(t, *fits.params[r])
            ax.plot(t * 1e3, (model - base) * scale, color="tab:red", lw=1.3, label="fit")
            ax.axvline(fits.params[r, 0] * 1e3, color="k", ls=":", lw=0.9, label="t0")
            if rax is not None:
                res = (y - model) * scale
                nz = fits.noise_pre[r] * scale if len(fits.noise_pre) and np.isfinite(fits.noise_pre[r]) else np.std(res)
                rax.axhspan(-3 * nz, 3 * nz, color="0.9")
                rax.plot(t * 1e3, res, color="tab:purple", lw=0.6)
                rax.axhline(0, color="k", lw=0.5)
                rax.set_ylabel("residual", fontsize=8)
                rax.set_xlabel("time from the peak [ms]")
        pr = fits.params[r]
        who = f", seed: {fits.seed_used[r]}" if len(fits.seed_used) and fits.seed_used[r] else ""
        ax.set_title(f"{prefix}#{e}: H {pr[1] * scale:.0f} {unit}, rise {pr[3] * 1e3:.2f}, tau_n {pr[4] * 1e3:.2f}, "
                     f"tau_t {pr[5] * 1e3:.0f} ms\nchi2_red {fits.chi2_red[r]:.2f}, shape err {100 * fits.shape_err[r]:.1f}%"
                     + (f", pile-up {fits.pileup[r]}" if fits.pileup[r] else "") + who, fontsize=8)
        ax.set_ylabel(f"signal - baseline [{unit}]", fontsize=8)
        if rax is None:
            ax.set_xlabel("time from the peak [ms]")
        if xlim_ms is not None:
            ax.set_xlim(*xlim_ms)
        ax.legend(fontsize=7)
    return axes


def plot_peaks(rec: SegmentLike, events: Events, idx: Optional[Sequence[int]] = None, n: int = 10,
               pre_ms: float = 5.0, post_ms: float = 50.0, unit: str = "mV", normalize: bool = False,
               ax: Optional[Axes] = None, **kw: Any) -> Axes:
    """The shape of several pulses on one plot, aligned on their peak (time 0, in ms).

    idx         event numbers to draw (e.g. events.heights.argsort()[::-1][:5], fits.best(5)); default: the n largest
    pre_ms, post_ms   window before / after the peak [ms]
    unit        "mV" or "codes"
    normalize   True: every pulse divided by its height (peak = 1), to compare SHAPES whatever the amplitude
    Each pulse has its own baseline (median of the first half of the pre-peak window) subtracted, so they all start
    at 0. **kw: style of the curves (lw, alpha, ...). Returns the Axes: change title, labels, limits on it."""
    from .recording import as_segment
    rec = as_segment(rec)
    ax = _ax(ax, (12, 6))
    if idx is None:
        idx = list(np.argsort(events.heights)[::-1][:n])
    pre, post = rec.s2n(pre_ms * 1e-3), rec.s2n(post_ms * 1e-3)
    scale = rec.volts_per_code * 1e3 if unit == "mV" else 1.0
    for i in idx:
        p = int(events.peaks[i])
        lo, hi = max(0, p - pre), min(rec.n_samples, p + post)
        y = rec.window(lo, hi - lo)
        y = y - np.median(y[:max(1, (p - lo) // 2)])                # baseline before the pulse
        t = (np.arange(lo, hi) - p) / rec.rate * 1e3
        h = y[p - lo]
        ax.plot(t, y / h if normalize else y * scale,
                **_style(dict(lw=0.8, label=f"#{i}: t = {p / rec.rate:.1f} s, {h * rec.volts_per_code * 1e3:.0f} mV"), kw))
    ax.axvline(0, color="k", ls=":", lw=0.8)
    ax.set_xlabel("time from the peak [ms]")
    ax.set_ylabel("signal / peak height" if normalize else f"signal - baseline [{unit}]")
    ax.set_title(f"{rec.name}: {len(idx)} pulses" + (", normalised to peak 1" if normalize else ""))
    if len(idx) <= 15:                                              # more curves: a legend would hide the plot
        ax.legend(fontsize=8)
    return ax


def plot_baseline(rec: Union[SegmentLike, Recording], block_s: float = 10.0, segments: Optional[Sequence[int]] = None,
                  unit: str = "mV", ax: Optional[Axes] = None, **kw: Any) -> Axes:
    """The baseline level over time: the median of every block_s block (pulses do not move a median).
    A Segment: that segment. A Recording: the whole run (or `segments`), one after the other, with dotted lines where
    a segment starts. Time in minutes (hours for runs longer than 3 h). **kw: style of the curve.
    Returns the Axes: change title, labels, limits on it."""
    from .recording import Recording as _Rec, as_segment
    ax = _ax(ax, (14, 3.5))
    if isinstance(rec, _Rec) and (len(rec) > 1 or segments is not None):
        t, med, which = rec.baseline(block_s, segments)
        conv_src: Any = rec
        name = rec.name
    else:
        seg = as_segment(rec)
        t, med = seg.baseline(block_s)
        which = np.full(len(t), seg.index)
        conv_src, name = seg, f"{seg.name}, segment {seg.index}"
    y = conv_src.to_volts(med) * 1e3 if unit == "mV" else med
    per, tunit = (3600.0, "h") if t[-1] > 3 * 3600 else (60.0, "min")
    ax.plot(t / per, y, **_style(dict(color="tab:blue", lw=1.0, label=f"median of {block_s:g} s blocks"), kw))
    for j in np.flatnonzero(np.diff(which)) + 1:                    # segment starts
        ax.axvline(t[j] / per, color="0.6", ls=":", lw=0.8)
    ax.set_xlabel(f"time [{tunit}]"); ax.set_ylabel(f"baseline [{unit}]")
    ax.set_title(f"{name}: baseline"); ax.legend(fontsize=8)
    return ax


def plot_template_fit(peak: PeakLayout, axes: Optional[Sequence[Axes]] = None,
                      xlim_ms: Optional[Tuple[float, float]] = (-10.0, 80.0)) -> Sequence[Axes]:
    """After peak.fit_template(): the averaged pulse (grey), the Eq. 36 fit (red) and t0 (dotted); below, the residual
    average - fit with a band of +-3 x the noise of the average. Flat residual: the fit can be the template."""
    if not len(peak.template_fit):
        raise ValueError("call peak.fit_template() first")
    if axes is None:
        _, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
    fr = peak.fit_result
    t = (np.arange(peak.nsl) - peak.pre) / peak.seg.rate * 1e3
    avg = peak.template_fit + fr["residual"]
    axes[0].plot(t, avg, color="0.55", lw=0.8, label=f"average of {len(peak.amps)} pulses")
    axes[0].plot(t, peak.template_fit, color="tab:red", lw=1.3, label="fit Eq. 36")
    axes[0].axvline(fr["params"]["t0"] * 1e3, color="k", ls=":", lw=0.9, label="t0")
    p = fr["params"]
    axes[0].set_title(f"{peak.seg.name}: template. Fit: rise {p['tau_rise'] * 1e3:.2f} ms, tau_n {p['tau_n'] * 1e3:.2f} ms, "
                      f"tau_t {p['tau_t'] * 1e3:.0f} ms; residual rms {fr['rms_ratio']:.2f} x noise", fontsize=9)
    axes[0].set_ylabel("amplitude / peak"); axes[0].legend(fontsize=8)
    axes[1].axhspan(-3 * fr["noise"], 3 * fr["noise"], color="0.9", label="+-3 x noise of the average")
    axes[1].plot(t, fr["residual"], color="tab:purple", lw=0.7)
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].set_xlabel("time from the peak [ms]"); axes[1].set_ylabel("average - fit"); axes[1].legend(fontsize=8)
    if xlim_ms is not None:
        axes[0].set_xlim(*xlim_ms)
    return axes


def plot_pulse_spectra(peak: PeakLayout, noise: Optional[NoiseLayout] = None, ax: Optional[Axes] = None,
                       max_pulses: int = 50) -> Axes:
    """The composition of the peak layout in frequency: the amplitude spectral density of every pulse in the template
    (grey), the template scaled to the median pulse (blue) and, if given, the noise ASD (black), all in V/sqrt(Hz)
    with the same convention as the noise PSD. Where the pulses stand above the noise, the filter has information."""
    ax = _ax(ax)
    dt, T = 1 / peak.seg.rate, peak.nsl / peak.seg.rate
    f = np.fft.rfftfreq(peak.nsl, dt)
    asd = np.sqrt(2 * (np.abs(np.fft.rfft(peak.pulses.astype(np.float64), axis=1)) * dt) ** 2 / T)
    for k in np.linspace(0, len(asd) - 1, min(max_pulses, len(asd))).astype(int):
        ax.loglog(f[1:], asd[k, 1:], color="0.75", lw=0.5, label="_nolegend_")
    ax.plot([], [], color="0.75", lw=0.5, label=f"{len(asd)} pulses of the template")
    ax.loglog(f[1:], np.sqrt(peak.template_psd())[1:], color="tab:blue", lw=1.2,
              label=f"template x median pulse ({np.median(peak.amps) * 1e3:.0f} mV)")
    if noise is not None and len(noise.psd):
        ax.loglog(noise.freq[1:], noise.asd[1:], color="k", lw=0.8, label=f"noise ({noise.n_psd:,} windows)")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_xlabel("frequency [Hz]"); ax.set_ylabel("ASD [V/$\\sqrt{Hz}$]"); ax.legend(fontsize=8)
    ax.set_title(f"{peak.seg.name}: pulses vs noise ({peak.nsl} samples = {T * 1e3:.0f} ms windows)")
    return ax


def plot_filtered_events(rec: Union[SegmentLike, Recording], of: OptimumFilter, picks: Sequence[Tuple[int, int]],
                         pre_ms: float = 30.0, post_ms: float = 120.0, ncols: int = 5, unit: str = "mV",
                         res: Any = None, axes: Optional[Sequence[Axes]] = None) -> Sequence[Axes]:
    """Every picked event twice, one above the other: the RAW signal (baseline = median before it, removed) and the
    FILTER OUTPUT around it (the amplitude the filter reads for a pulse peaking at each sample; its maximum is the
    event's amplitude, at the event's time). Only a short stretch around each event is filtered.

    picks: [(segment, sample), ...], e.g. events.largest(10), res.largest_triggers(10), res.filter_only(10).
    res (FilterResults, optional): draws the trigger threshold k x sigma of that segment on the filtered panel.
    Returns the axes: [raw_0, filtered_0, raw_1, filtered_1, ...]."""
    from .recording import Recording as _Rec, as_segment
    n = len(picks)
    if n == 0:
        raise ValueError("nothing to plot")
    if axes is None:
        nrows = int(np.ceil(n / ncols))
        fig = plt.figure(figsize=(3.6 * min(n, ncols), 4.8 * nrows))
        gs = fig.add_gridspec(3 * nrows, min(n, ncols), height_ratios=[1, 1, 0.45] * nrows, hspace=0.1)
        axes = []
        for j in range(n):
            r, c = 3 * (j // ncols), j % ncols                             # raw, filtered, then a spacer row
            a_raw = fig.add_subplot(gs[r, c])
            axes += [a_raw, fig.add_subplot(gs[r + 1, c], sharex=a_raw)]
    q = of._quiet()
    for j, (s, p) in enumerate(picks):
        seg = rec.segment(int(s)) if isinstance(rec, _Rec) else as_segment(rec)
        scale = 1e3 if unit == "mV" else 1.0
        pre, post = seg.s2n(pre_ms * 1e-3), seg.s2n(post_ms * 1e-3)
        lo, hi = max(0, p - pre), min(seg.n_samples, p + post)
        t = (np.arange(lo, hi) - p) / seg.rate * 1e3
        raw = seg.window(lo, hi - lo, volts=True)
        raw = (raw - np.median(raw[:max(1, (p - lo) // 2)])) * scale
        fs = q._filter_segment(seg, lo / seg.rate, min(seg.n_samples, hi + of.N) / seg.rate, 60.0, 1)
        a, b = lo - fs.first, hi - fs.first                                  # the same samples in the output
        v = np.full(hi - lo, np.nan)
        ok = slice(max(0, a), min(len(fs.values), b))
        v[ok.start - a:ok.stop - a] = fs.values[ok] * scale
        a_raw, a_f = axes[2 * j], axes[2 * j + 1]
        a_raw.plot(t, raw, color="0.35", lw=0.6)
        k = int(np.nanargmax(np.where(np.abs(t) <= 3, v, np.nan))) if np.isfinite(v).any() else 0
        a_f.plot(t, v, color="tab:red", lw=0.9)
        a_f.plot(t[k], v[k], "v", color="tab:red", ms=6)
        a_f.axhline(0, color="0.6", lw=0.5)
        if res is not None:
            try:
                r = res.of(int(s))
                a_f.axhline(r.k * r.sigma * scale, color="k", ls="--", lw=0.8)
            except ValueError:
                pass
        a_raw.set_title(f"seg {s}, {p / seg.rate:.1f} s\nraw max {np.max(raw[np.abs(t) <= 3]):.1f}, "
                        f"filter {v[k]:.1f} {unit}", fontsize=8)
        a_raw.tick_params(labelbottom=False, labelsize=7); a_f.tick_params(labelsize=7)
        if j % ncols == 0:
            a_raw.set_ylabel(f"raw [{unit}]", fontsize=8); a_f.set_ylabel(f"filtered [{unit}]", fontsize=8)
        a_f.set_xlabel("time from the event [ms]", fontsize=8)
    return axes


def plot_padded_template(of: OptimumFilter, axes: Optional[Sequence[Axes]] = None, **kw: Any) -> Sequence[Axes]:
    """The template the filter uses, over the whole noise window: the measured part and the zeros added after it
    (shaded), on a linear scale (left) and as |template| on a log scale (right, to see that the pulse has reached
    ~0 where the padding starts: what is cut there is lost). Time in ms from the template peak (tau_M).
    **kw: style of the template curve. Returns the axes."""
    if axes is None:
        _, ax_arr = plt.subplots(1, 2, figsize=(14, 4))
        axes = list(ax_arr)
    t = (np.arange(of.N) - of.tau_M) * of.dt * 1e3
    end = (of.n_template - of.tau_M) * of.dt * 1e3                     # where the measured template ends [ms]
    padded = of.n_template < of.N
    tail = abs(of.template[of.n_template - 1]) / np.max(np.abs(of.template))
    for ax, log in zip(axes, (False, True)):
        y = np.abs(of.template) if log else of.template
        ax.plot(t, y, **_style(dict(color="k", lw=1, label=f"template ({of.n_template} samples measured)"), kw))
        if padded:
            ax.axvspan(end, t[-1], color="tab:orange", alpha=0.15,
                       label=f"zero padding: {of.N - of.n_template} samples ({(of.N - of.n_template) * of.dt * 1e3:.0f} ms)")
            ax.axvline(end, color="tab:orange", lw=1.2, ls="--",
                       label=f"end of the measured template, +{end:.0f} ms ({100 * tail:.2f} % of the peak)")
        ax.axvline(0, color="0.5", lw=0.6, ls=":")
        ax.set_xlabel("time from the template peak [ms]")
        if log:
            ax.set_yscale("log"); ax.set_ylim(1e-5, 2); ax.set_ylabel("|template|")
        else:
            ax.axhline(0, color="0.5", lw=0.5); ax.set_ylabel("template (peak = 1)")
        ax.legend(fontsize=8)
    axes[0].set_title(f"template of the filter: N = {of.N} samples ({of.N * of.dt * 1e3:.0f} ms)")
    axes[1].set_title("|template|, log: ~0 where the zeros start?")
    return axes


def plot_filter_composition(of: OptimumFilter, axes: Optional[Sequence[Axes]] = None) -> Sequence[Axes]:
    """What the optimum filter is made of, 4 panels:
      1  |S|^2 / N(f): the pulse-to-noise ratio at each frequency = the information it brings (noise lines are dips)
      2  the cumulative information: which frequencies give the resolution; f_max = 99.9 % (the band kept)
      3  |H(f)| = K |S| / N: the gain of the filter at each frequency (normalised), band edge at f_max
      4  the filter in time: the FIR weights given to each sample around the peak (kernel), t - tau_M [ms]"""
    if axes is None:
        _, arr = plt.subplots(2, 2, figsize=(15, 8))
        axes = list(arr.flat)
    f = of.freq
    info = np.where(of.band, of.info, 0.0)
    pos = f > 0
    axes[0].loglog(f[pos], of.info[pos] / of.info[pos].max(), color="tab:blue", lw=0.7)
    axes[0].axvline(of.f_max, color="r", ls=":", lw=1, label=f"f_max {of.f_max:.0f} Hz")
    axes[0].set_ylabel("|S|$^2$ / N  (normalised)"); axes[0].set_title("information per frequency")
    cum = np.cumsum(info) / info.sum()
    axes[1].semilogx(f[pos], cum[pos], color="tab:blue", lw=1.2)
    for frac in (0.5, 0.9, 0.999):
        fq = float(f[min(int(np.searchsorted(cum, frac)), len(f) - 1)])
        axes[1].axvline(fq, color="0.5", ls=":", lw=0.8)
        axes[1].text(fq, frac, f" {frac * 100:g}% below {fq:.0f} Hz", fontsize=8, va="bottom")
    axes[1].set_ylabel("cumulative information"); axes[1].set_title("which frequencies give the resolution")
    hmag = np.abs(of.H)
    axes[2].loglog(f[pos & of.band], hmag[pos & of.band] / hmag.max(), color="tab:green", lw=0.7)
    axes[2].axvline(of.f_max, color="r", ls=":", lw=1, label=f"band edge f_max {of.f_max:.0f} Hz (H = 0 above)")
    axes[2].set_ylabel("|H(f)|  (normalised)"); axes[2].set_title("gain of the filter: K |S| / N")
    for a_ in axes[:3]:
        a_.set_xlabel("frequency [Hz]"); a_.grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8); axes[2].legend(fontsize=8)
    q = of.kernel()
    t = (np.arange(of.N) - 0) * of.dt * 1e3 - of.tau_M * of.dt * 1e3   # kernel[n] weighs sample n of the window
    axes[3].plot(t, q, color="k", lw=0.6)
    axes[3].axvline(0, color="r", ls=":", lw=1, label="the pulse peak (tau_M)")
    axes[3].set_xlabel("time of the sample relative to the peak [ms]"); axes[3].set_ylabel("weight (FIR coefficient)")
    axes[3].set_title(f"the filter in time: {of.N} FIR weights (sum {q.sum():.1e})"); axes[3].legend(fontsize=8)
    return axes
