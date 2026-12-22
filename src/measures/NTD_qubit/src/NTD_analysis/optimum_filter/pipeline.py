"""The two steps of the analysis, from a config file:

    build(config)                  the filter from the segments of the config -> build_dir/filter.npz
    apply(filter_file, config)     that filter on every segment -> apply_dir/results.h5 (load_results opens it)

Each writes, in its folder, a log of everything it printed (build.log / apply.log) and its figures (NN_name.png,
numbered in the order they are made). The console runs these (python -m optimum_filter build / apply); a notebook
can call them too:

    from optimum_filter.pipeline import build, apply
    filter_file = build("configs/calibration_2h.jsonc")
    results = apply(filter_file, "configs/calibration_2h.jsonc")
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional, Union

import numpy as np

from .config import Config, PathLike
from .report import banner


# ============================================================================================================ build
def build(config: Union[PathLike, Config], out: Optional[PathLike] = None, verbose: bool = False) -> Path:
    """The filter from every segment of analysis.segments: pre-trigger -> noise of
    every segment (average PSD) -> pulse fits -> template from the best pulses of ALL segments -> filter and its
    resolution. Writes to `out` (default: build_dir of the config) filter.npz, build.log, events.npz and the
    figures. verbose: the statistics of every segment and the pre-trigger's detailed printout. Returns the path
    of filter.npz."""
    cfg = _config(config)
    out = Path(out).resolve() if out else Path(cfg.build_dir)
    with _logged(out / "build.log"):
        banner("build")
        save = _figures(out)
        rec = _recording(cfg, verbose)
        _plot_signal(rec, cfg.segment_list()[0], save)
        events = _pretrigger(cfg, rec, save, out / "events.npz", verbose)
        noises = _noise(cfg, rec, events, cfg.analysis.N, save)
        peak, best = _template(cfg, rec, events, noises, save)
        path = _filter(cfg, rec, peak, best, noises, save, out / "filter.npz")
        _plot_drift(rec, save)
        _report(cfg, rec, events, path, out)
        _summary(cfg)
    return path


def _plot_drift(rec: Any, save: Callable[[str], None]) -> None:
    """The baseline level and the noise of every segment, in mV: how much they move over the run (a fridge event
    shows as a step). Quick statistics from a subsample of each segment."""
    import matplotlib.pyplot as plt
    print("\n==== baseline and noise per segment")
    idx = list(rec.segments)
    st = [rec.segment(i).sample_stats() for i in idx]
    base = [rec.segment(i).to_volts(s["median"]) * 1e3 for i, s in zip(idx, st)]
    noise = [s["std"] * rec.volts_per_code * 1e3 for s in st]
    print(f"baseline {min(base):.2f} .. {max(base):.2f} mV (range {max(base) - min(base):.2f} mV); "
          f"noise std {min(noise):.3f} .. {max(noise):.3f} mV")
    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(9, 5))
    ax[0].plot(idx, base, "o-"); ax[0].set_ylabel("baseline median [mV]")
    ax[1].plot(idx, noise, "o-"); ax[1].set_ylabel("noise std [mV]"); ax[1].set_xlabel("segment")
    ax[0].set_title(f"{rec.name}: baseline and noise of each segment")
    save("baseline_drift")


def _report(cfg: Config, rec: Any, events: Any, filter_file: Path, out: Path) -> Path:
    """report.md in the build folder: the settings, the resolution, the pulses used, and every figure in order."""
    from .optimum_filter import OptimumFilter
    of = OptimumFilter.load(filter_file, verbose=False)
    meta, ana, r = of.metadata, cfg.analysis, rec
    figs = sorted(out.glob("[0-9][0-9]_*.png"))
    best = "; ".join(f"segment {k}: {v}" for k, v in meta.get("best", {}).items())
    lines = [
        f"# Optimum filter build: {r.name}", "",
        f"Made {time.strftime('%Y-%m-%d %H:%M')} from `{cfg.path.name if cfg.path else 'the config'}`. "
        f"Log: [build.log](build.log).", "",
        "## Result", "",
        "| | |", "|---|---|",
        f"| Resolution, expected (theory) | {of.sigma_theory * 1e3:.3f} mV |",
        f"| Resolution, measured on noise | {of.sigma_measured * 1e3:.3f} mV |",
        f"| Pulses in the template | {meta.get('n_pulses')} |",
        f"| Template window | {meta.get('template_window_ms')} ms |",
        f"| Noise window | {meta.get('noise_window_ms')} ms ({meta.get('N_noise')} samples) |",
        f"| Best pulses used | {best or '-'} |",
        f"| Triggers per segment (pre-trigger) | {', '.join(f'{k}: {len(e)}' for k, e in zip(meta.get('segments', []), events))} |",
        "",
        "## Settings", "",
        f"- Data: {r.name}, {len(r)} segment(s), {r.n_samples:,} samples = {r.duration_s / 3600:.2f} h at "
        f"{r.rate:,.0f} S/s, {r.dtype.str}, 1 code = {r.volts_per_code * 1e6:.3f} uV",
        f"- Segments: {meta.get('segments')} (`{ana.segments}`), from {ana.start_s} s to "
        f"{'the end' if ana.stop_s is None else f'{ana.stop_s} s'}",
        f"- Window: {ana.window_ms if ana.window_ms is not None else ''} ms = N {ana.N} samples",
        f"- Pre-trigger: k = {ana.k} sigma, distance {ana.distance_s} s, max width {ana.max_width_ms} ms",
        f"- Template: min SNR {ana.min_snr}, n_best {ana.n_best}, max shape deviation {ana.max_shape_dev}, "
        f"refine {ana.refine}",
        f"- Filter: info fraction {ana.info_fraction}, {ana.n_noise_check} noise windows to check the resolution",
        "",
        "## Figures", "",
    ]
    for f in figs:
        lines += [f"### {f.stem[3:].replace('_', ' ')}", "", f"![{f.stem}]({f.name})", ""]
    path = out / "report.md"
    path.write_text("\n".join(lines))
    print(f"report -> {path}")
    return path


def _plot_signal(rec: Any, segment: int, save: Callable[[str], None]) -> None:
    """The raw signal of one segment (min/max per 0.1 s, so every pulse shows) and its baseline."""
    import matplotlib.pyplot as plt
    seg = rec.segment(segment)
    b = max(1, int(0.1 * seg.rate))
    env = np.asarray(seg.codes[:seg.n_samples // b * b]).reshape(-1, b)
    lo, hi = seg.to_volts(env.min(axis=1)), seg.to_volts(env.max(axis=1))
    del env
    t_env = (np.arange(len(lo)) + 0.5) * b / seg.rate
    t_bl, med = seg.baseline()
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
    ax[0].fill_between(t_env, lo, hi, color="k", lw=0.3)
    ax[0].set_ylabel("Signal [V]"); ax[0].set_title(f"{rec.name}: segment {segment}")
    ax[1].plot(t_bl, seg.to_volts(med), "o-", color="red", lw=0.5, ms=2)
    ax[1].set_ylabel("Baseline [V]"); ax[1].set_xlabel("Time [s]")
    save("signal_baseline")


def _pretrigger(cfg: Config, rec: Any, save: Callable[[str], None], events_file: Optional[Path] = None,
                verbose: bool = False) -> Any:
    """Pre-trigger on every segment of the config; the histogram of its heights."""
    from .plots import plot_heights
    from .pretrigger import PreTrigger
    print("\n==== pre-trigger")
    ana = cfg.analysis
    events = PreTrigger(k=ana.k, distance_s=ana.distance_s, window_s=ana.window_s, sigma=ana.sigma,
                        chunk_s=ana.chunk_s, n_workers=ana.n_workers, sigma_window_s=ana.sigma_window_s,
                        max_width_ms=ana.max_width_ms, verbose=verbose).run(rec, ana.start_s, ana.stop_s,
                                                                          segments=cfg.segment_list())
    if events_file is not None:
        events.save(events_file)
    ax = plot_heights(events, rec, bins=ana.bins)
    ax.set_title(f"{rec.name}: pre-trigger heights, {len(events)} segment(s)")
    save("pretrigger_heights")
    return events


def _noise_layouts(cfg: Config, rec: Any, events: Any, N: int) -> Any:
    from .noise_layout_maker import NoiseLayout
    ana = cfg.analysis
    return NoiseLayout.of_recording(rec, events, nsl=N, margin_before=ana.margin_before,
                                    margin_after=ana.margin_after, n_std=ana.n_std, two_sided=ana.two_sided,
                                    references=ana.references, n_workers=ana.n_workers)


def _noise(cfg: Config, rec: Any, events: Any, N: int, save: Callable[[str], None]) -> Any:
    """The noise of every segment (windows of N samples), its spectrum and how stable it is."""
    import matplotlib.pyplot as plt
    from .plots import plot_noise_psd, plot_noise_selection
    print("\n==== noise")
    noises = _noise_layouts(cfg, rec, events, N)
    segs = noises.segments
    print(f"{noises.n_windows.sum():,} noise windows of {noises[0].window_ms:.1f} ms ({noises[0].nsl} samples); "
          f"per segment {noises.n_windows.min()}..{noises.n_windows.max()}")
    mid = len(noises) // 2
    plot_noise_selection(noises[0], noises[mid], noises[-1],
                         labels=[f"segment {segs[0]}", f"segment {segs[mid]}", f"segment {segs[-1]}"])
    save("noise_selection")
    ax = plot_noise_psd(noises[0], peaks=True)
    ax.set_title(f"segment {segs[0]}: noise PSD, {noises[0].window_ms:.0f} ms windows")
    save("noise_psd")
    noises[0].report_lines(n=15)
    if len(noises) > 1:
        plt.figure(figsize=(8, 3.5))
        plt.plot(segs, noises.stability(), "o-"); plt.axhline(1, color="k", lw=0.5)
        plt.xlabel("segment"); plt.ylabel("noise ASD / average"); plt.title("noise stability over the run")
        save("noise_stability")
    return noises


def _template(cfg: Config, rec: Any, events: Any, noises: Any, save: Callable[[str], None]) -> Any:
    """Fit the pulses >= min_snr, take the n_best of all segments, and average them into the template."""
    from .peak_layout_maker import PeakLayout
    from .plots import plot_pulse_fits, plot_pulse_spectra, plot_pulses
    from .pulse_fit import best_of, fit_segments
    print("\n==== fits and template")
    ana = cfg.analysis
    fits = fit_segments(rec, events, min_snr=ana.min_snr, processes=ana.n_workers)
    best = best_of(fits, ana.n_best, min_snr=ana.min_snr, max_shape_dev=ana.max_shape_dev)
    print("the best pulses, per segment:", {k: v.tolist() for k, v in best.items()})
    for f in fits:
        if f.segment in best:
            f.report(best[f.segment], rec.volts_per_code * 1e3, "mV")
    plot_pulse_fits(rec, fits, best)
    save("best_pulse_fits")
    peak = PeakLayout.from_segments(rec, events, fits, only=best, baseline="fit", amplitude="fit", weights="snr2",
                                    refine=ana.refine, noise_psd=noises.psd_filter)
    plot_pulses(peak, n=len(peak.amps))
    save("template")
    plot_pulse_spectra(peak, noises[0])
    save("pulse_spectra")
    return peak, best


def _filter(cfg: Config, rec: Any, peak: Any, best: Dict[int, Any], noises: Any, save: Callable[[str], None],
            path: Path) -> Path:
    """The filter from the template and the average noise; its resolution on noise windows of up to 5 segments
    spread over the run; saved to `path`."""
    from .optimum_filter import OptimumFilter
    from .plots import plot_filter_composition, plot_padded_template, plot_resolution
    print("\n==== the filter")
    ana = cfg.analysis
    of = OptimumFilter(peak.template, noises.psd_filter, rec.rate, ana.info_fraction)
    use = [k for k in np.unique(np.linspace(0, len(noises) - 1, min(5, len(noises))).astype(int))
           if noises[k].n_psd > 0]
    per = max(1, ana.n_noise_check // max(1, len(use)))
    of.resolution_from(np.concatenate([noises[k].traces(per, volts=True) for k in use]))
    for plot, name in ((plot_resolution, "resolution"), (plot_filter_composition, "filter_composition"),
                       (plot_padded_template, "padded_template")):
        plot(of)
        save(name)
    of.save(path, name=rec.name, segments=cfg.segment_list(), best={int(k): v.tolist() for k, v in best.items()},
            n_pulses=len(peak.amps), template_window_ms=peak.window_ms, N_noise=noises[0].nsl,
            noise_window_ms=noises[0].window_ms, weights=peak.weights_mode)
    print(f"resolution: expected {of.sigma_theory * 1e3:.3f} mV, measured {of.sigma_measured * 1e3:.3f} mV")
    print(f"filter -> {path}")
    return path


# ============================================================================================================ apply
def apply(filter_file: PathLike, config: Union[PathLike, Config], out: Optional[PathLike] = None,
          verbose: bool = False) -> Path:
    """A saved filter on every segment of analysis.segments: pre-trigger -> the
    filter on every segment (the amplitude of every event; triggers on the filtered signal at analysis.trigger_k).
    Writes to `out` (default: apply_dir of the config) results.h5 (open it with load_results), apply.log and the
    figures. Returns the path of results.h5."""
    from .optimum_filter import OptimumFilter
    from .results_h5 import save_results
    cfg = _config(config)
    filter_file = Path(filter_file).resolve()
    if not filter_file.exists():
        raise FileNotFoundError(f"filter file not found: {filter_file}")
    out = Path(out).resolve() if out else Path(cfg.apply_dir)
    with _logged(out / "apply.log"):
        banner("apply")
        save = _figures(out)
        rec = _recording(cfg, verbose)
        of = OptimumFilter.load(filter_file)
        print(f"filter {filter_file}")
        events = _pretrigger(cfg, rec, save, verbose=verbose)
        res = _filter_all(cfg, rec, of, events)
        # the results first: a figure that fails (or Ctrl-C) must not cost the filtered run
        path = save_results(out / "results.h5", rec, events, res, of, filter_file=str(filter_file),
                            config=str(cfg.path))
        print(f"results -> {path}")
        _plot_resolution(cfg, rec, of, events, res, save)
        _plot_histograms(cfg, rec, events, res, save)
        _plot_pulses(rec, of, events, res, save)
        _summary(cfg)
    return path


def _summary(cfg: Config) -> None:
    """The time and memory report at the end of a run (the data on disk, as it is memory-mapped)."""
    from .report import summary
    files = cfg.recording.files
    summary(sum(os.path.getsize(f) for f in files), len(files))


def _filter_all(cfg: Config, rec: Any, of: Any, events: Any) -> Any:
    print("\n==== the filter on every segment")
    ana = cfg.analysis
    res = of.apply(rec, events, k=ana.trigger_k, start_s=ana.start_s, stop_s=ana.stop_s, n_workers=ana.n_workers)
    res.report()
    return res


def _plot_resolution(cfg: Config, rec: Any, of: Any, events: Any, res: Any, save: Callable[[str], None]) -> None:
    """The filter's resolution per segment; with several segments, the noise each one has as the filter feels it."""
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 3.5))
    plt.plot(res.segments, res.sigma * 1e3, "o-")
    plt.xlabel("segment"); plt.ylabel("filter resolution [mV]"); plt.title("resolution of the filter over the run")
    save("resolution_per_segment")
    if len(res) < 2:
        return
    noises = _noise_layouts(cfg, rec, events, of.N)
    broadband, weighted = noises.stability(), noises.stability(of=of)
    plt.figure(figsize=(9, 3.8))
    plt.plot(noises.segments, broadband, "o-", label="broadband (median over 1-3000 Hz)")
    plt.plot(noises.segments, weighted, "s-", label="filter-weighted (expected)")
    plt.plot(res.segments, res.sigma / np.median(res.sigma), "x--", color="k", label="measured resolution / its median")
    plt.axhline(1, color="0.5", lw=0.5)
    plt.xlabel("segment"); plt.ylabel("noise / average"); plt.legend(fontsize=8)
    plt.title("noise stability over the run: what the filter feels")
    save("noise_stability")
    print(f"correlation with the measured resolution: filter-weighted {np.corrcoef(weighted, res.sigma)[0, 1]:.2f}, "
          f"broadband {np.corrcoef(broadband, res.sigma)[0, 1]:.2f}")


def _plot_histograms(cfg: Config, rec: Any, events: Any, res: Any, save: Callable[[str], None]) -> None:
    """The triggers on the filtered signal; the same events raw vs filtered on the same bins."""
    from .plots import plot_heights
    print("\n==== histograms")
    bins, events_of = cfg.analysis.bins, res.events()
    ax = plot_heights(res.triggers(), rec, bins=bins)
    ax.set_xlabel("optimum-filter amplitude [mV]")
    ax.set_title(f"{rec.name}: triggers on the filtered signal, {cfg.analysis.trigger_k:g} sigma, "
                 f"{len(res)} segment(s)")
    save("triggers_heights")
    mv = rec.volts_per_code * 1e3
    allv = np.r_[np.concatenate([e.heights for e in events]), np.concatenate([e.heights for e in events_of])] * mv
    allv = allv[np.isfinite(allv) & (allv > 0)]
    if not len(allv):
        return
    edges = np.geomspace(allv.min(), allv.max() * 1.001, bins + 1)
    rng = (edges[0], edges[-1])
    ax = plot_heights(events, rec, bins=edges, mirror=False, threshold=False, range_mv=rng,
                      color="tab:blue", alpha=0.5, label="pre-trigger height (raw)")
    plot_heights(events_of, rec, bins=edges, mirror=False, threshold=False, range_mv=rng, ax=ax,
                 histtype="step", lw=2, color="tab:red", label="optimum-filter amplitude")
    ax.set_xlabel("amplitude [mV]"); ax.set_title(f"{rec.name}: the same events, raw vs filtered"); ax.legend()
    save("raw_vs_filtered")


def _plot_pulses(rec: Any, of: Any, events: Any, res: Any, save: Callable[[str], None]) -> None:
    """The 10 largest events raw and filtered: of the pre-trigger, of the filter, and those only the filter finds."""
    import matplotlib.pyplot as plt
    from .plots import plot_filtered_events
    print("\n==== pulses: raw and filtered")
    only = res.filter_only(None)
    print(f"{len(only)} filter triggers without a pre-trigger event")
    for picks, title, name in [
            (events.largest(10), "the 10 largest pre-trigger events (raw search)", "largest_pretrigger"),
            (res.largest_triggers(10), "the 10 largest triggers on the filtered signal", "largest_triggers"),
            (only[:10], "the 10 largest triggers found only with the filter", "filter_only"),
            (res.filter_only(10, smallest=True), "the 10 lowest triggers found only with the filter", "filter_lowest")]:
        if len(picks):
            plot_filtered_events(rec, of, picks, res=res)
            plt.suptitle(title)
            save(name)


# ============================================================================================================ helpers
def _config(config: Union[PathLike, Config]) -> Config:
    cfg = config if isinstance(config, Config) else Config.load(config)
    cfg.validate()
    return cfg


def _recording(cfg: Config, verbose: bool = False) -> Any:
    """The recording, with its summary: one line per segment (with mean, std and median when verbose)."""
    from .recording import Recording
    rec = Recording(cfg, verbose=False)
    rec.report(stats=verbose)
    return rec


class _Tee:
    """Writes to several streams: the terminal and the log file."""

    def __init__(self, *streams: Any) -> None:
        self.streams = streams

    def write(self, s: str) -> int:
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self) -> None:
        for st in self.streams:
            st.flush()

    def isatty(self) -> bool:
        return False


@contextmanager
def _logged(path: Path) -> Iterator[None]:
    """Everything printed (and every warning) also goes to `path`; an error too, with its traceback."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh, redirect_stdout(_Tee(sys.stdout, fh)), redirect_stderr(_Tee(sys.stderr, fh)):
        print(f"# {' '.join(sys.argv)}\n# {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        try:
            yield
        except BaseException:                                 # Ctrl-C too: the log says where it stopped
            traceback.print_exc()
            raise
        finally:
            print(f"\n# end {time.strftime('%Y-%m-%d %H:%M:%S')}")


def _figures(out: Path) -> Callable[[str], None]:
    """save(name): the current figure to out/NN_name.png, numbered in the order they are made, then closed."""
    import matplotlib
    import matplotlib.pyplot as plt
    if "ipykernel" not in sys.modules:                        # a console has no display; a notebook keeps its own
        matplotlib.use("Agg")
    count = [0]

    def save(name: str) -> None:
        count[0] += 1
        fig = plt.gcf()
        fig.tight_layout()
        path = out / f"{count[0]:02d}_{name}.png"
        fig.savefig(path, dpi=110)
        plt.close("all")
        print(f"  figure -> {path.name}")
    return save
