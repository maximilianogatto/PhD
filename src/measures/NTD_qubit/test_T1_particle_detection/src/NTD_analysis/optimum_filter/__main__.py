"""Console interface. Run from the folder that CONTAINS optimum_filter/ (src/NTD_analysis):

    python -m optimum_filter template  my_config.jsonc                     # blank config to fill in by hand
    python -m optimum_filter from-daq  RUN_DIR -o configs/manel.jsonc      # config from a DAQ long-run folder
                                       [--channel ai9] [--segments 0 1 2] [--name "manel source"] [--results DIR]
    python -m optimum_filter info      configs/manel.jsonc                 # check the config and the files
    python -m optimum_filter run       configs/manel.jsonc [--segments 0 1 | all]   # the whole analysis, to disk
                                       [--filter results/filters/my_filter.npz]   # apply a saved filter instead

With analysis.filter_file (or --filter), `run` LOADS that filter (OptimumFilter.save, e.g. made in a notebook) and
applies it: pre-trigger -> noise layout with the filter's window (to measure its resolution on this segment) ->
the filter along the whole segment -> the filter amplitude and time of every event. Without it, `run` builds the
template and the filter from each segment's own data and applies that one.

`run` analyses every segment of analysis.segments on its own (--segments overrides it), and writes
<output_dir>/summary_segments.json   one row per segment, to compare them; and for every segment <output_dir>/segment_NNN/:
    summary.json         the numbers of the run: events, noise level, template shape, resolution, run time
    events.npz           pre-trigger: peaks, heights, widths, left, right, sigma (Events.load reads it back)
    noise_layout.json    the noise-layout recipe (N, margins, selection) + a check; NoiseLayout.load(folder, rec,
                         events) rebuilds the same windows and PSD from it in ~1 s
    noise_lines.csv      the spectral lines of the noise: frequency, step, height, x above, rms, % power, source
    template.npz         template (peak 1), raw average, pre (peak index), and for every template pulse: position,
                         raw amplitude, optimum-filter amplitude, correlation with the template, and the raw
                         windows (pulses_raw, uint32 codes) with the baseline of each
    filter.npz           the optimum filter: template, noise PSD, H, band, resolutions (OptimumFilter.load);
                         with a loaded filter: that filter, with the resolution measured on THIS segment
    amplitudes.npz/.csv  every event: pre-trigger sample, time, raw height [mV], filter amplitude [mV], filter time
    triggers.npz/.csv    events found ON THE FILTERED SIGNAL (analysis.trigger_k x its local noise, dead time one
                         window): sample, time, filter amplitude, local sigma, also found by the pre-trigger;
                         and the mirror triggers (the same on -output: noise only). triggers - mirror ~ real pulses
    *.png                noise spectrum, noise-window selection, template, template vs noise, filter, amplitudes,
                         triggers
    config_used.jsonc    the exact configuration of this run (with the segment), to reproduce it
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import TEMPLATE_PATH, Config
from .daq import config_from_daq_run


def _check_new(path: str, force: bool) -> Path:
    p = Path(path)
    if p.exists() and not force:
        sys.exit(f"{p} exists; use --force to overwrite")
    return p


def cmd_template(args: argparse.Namespace) -> None:
    path = _check_new(args.path, args.force)
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(TEMPLATE_PATH, path)
    print(f"wrote {path}: fill 'recording' (files, rate, datatype, volts_per_code), then run it")


def cmd_from_daq(args: argparse.Namespace) -> None:
    out = _check_new(args.output, args.force)
    cfg = config_from_daq_run(args.run_dir, channel=args.channel, segments=args.segments, name=args.name,
                              output_dir=args.results or f"../results/{out.stem}")
    cfg.save(out)
    r = cfg.recording
    print(f"wrote {out}: {len(r.files)} file(s), {r.rate:,.2f} S/s, {r.datatype}, 1 code = {r.volts_per_code * 1e6:.3f} uV")


def cmd_info(args: argparse.Namespace) -> None:
    cfg = Config.load(args.config)
    cfg.validate()
    r, n = cfg.recording, cfg.n_samples()
    print(f"{r.name}: {len(r.files)} file(s), {r.rate:,.2f} S/s, {r.datatype}, "
          f"volts = {cfg.offset_v:+g} + code * {r.volts_per_code:.6g}")
    for f, k in zip(r.files, n):
        print(f"  {Path(f).name}: {k:,} samples = {k / r.rate / 60:.1f} min")
    print(f"  total {sum(n) / r.rate / 3600:.2f} h; analysis of segments {cfg.segment_list()}, N = {cfg.analysis.N}; "
          f"output -> {cfg.output_dir}")
    if cfg.metadata:
        print("  metadata: " + ", ".join(f"{k}={v}" for k, v in cfg.metadata.items() if not isinstance(v, (list, dict))))


def _plot_amplitudes(ax: Any, height_mv: np.ndarray, amp_mv: np.ndarray, sigma_mv: float, name: str) -> None:
    """Histogram of the filter amplitudes of the events (log bins), the 5 sigma line of the filter."""
    a = amp_mv[np.isfinite(amp_mv) & (amp_mv > 0)]
    if len(a):
        ax.hist(a, bins=np.geomspace(max(a.min(), sigma_mv), a.max() * 1.01, 40), label=f"{len(a)} events")
    ax.axvline(5 * sigma_mv, color="k", ls="--", lw=0.8, label=f"5 sigma of the filter ({5 * sigma_mv:.1f} mV)")
    ax.set_xscale("log"); ax.set_xlabel("optimum-filter amplitude [mV]"); ax.set_ylabel("events per bin")
    ax.set_title(f"{name}: filter amplitudes"); ax.legend()


def _plot_triggers(ax: Any, amp_mv: np.ndarray, mirror_mv: np.ndarray, k: float, name: str) -> None:
    """Amplitudes of the triggers on the filtered signal against those of the mirror triggers (noise only)."""
    allv = np.r_[amp_mv, mirror_mv]
    allv = allv[allv > 0]
    if len(allv):
        bins = np.geomspace(allv.min(), allv.max() * 1.01, 50)
        ax.hist(amp_mv, bins, label=f"{len(amp_mv)} triggers")
        ax.hist(mirror_mv, bins, histtype="step", color="k", lw=1.3, label=f"{len(mirror_mv)} mirror (noise)")
        ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("filter amplitude [mV]"); ax.set_ylabel("triggers per bin")
    ax.set_title(f"{name}: triggers on the filtered signal, {k:g} x local sigma"); ax.legend()


def run_segment(cfg: Config, segment: int) -> Dict[str, Any]:
    """The whole analysis of one segment; results to <output_dir>/segment_NNN/. Returns the summary."""
    import matplotlib
    matplotlib.use("Agg")                                     # no display needed in a console
    import matplotlib.pyplot as plt

    from . import (NoiseLayout, OptimumFilter, PeakLayout, PreTrigger, Recording,
                   plot_filter, plot_noise_asd, plot_noise_selection, plot_pulses,
                   plot_pulse_vs_noise)

    ana = cfg.analysis
    out = Path(cfg.output_dir) / f"segment_{segment:03d}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    rec = Recording(cfg, verbose=False).segment(segment)
    rec.report()
    events = PreTrigger(k=ana.k, distance_s=ana.distance_s, window_s=ana.window_s, sigma=ana.sigma,
                        chunk_s=ana.chunk_s, n_workers=ana.n_workers,
                        sigma_window_s=ana.sigma_window_s, max_width_ms=ana.max_width_ms).run(rec, ana.start_s, ana.stop_s)
    loaded = ana.filter_file is not None
    if loaded:                                                # a saved filter: its window decides N
        of = OptimumFilter.load(str(ana.filter_file))
        n_win = of.N
    else:
        n_win = ana.N
    noise = NoiseLayout(rec, events, n_win, ana.margin_before, ana.margin_after, ana.n_std,
                        two_sided=ana.two_sided, n_workers=ana.n_workers, references=ana.references,
                        plot=False)              # the figure is saved below instead
    noise.compute_psd()
    peak = None
    if not loaded:                                            # build the template and the filter from this segment
        peak = PeakLayout(rec, events, ana.N, pre_fraction=ana.pre_fraction, quantiles=ana.quantiles,
                          keep_ms=ana.keep_ms, refine=ana.refine)
        of = OptimumFilter(peak.template, noise.psd_tukey, rec.rate, ana.info_fraction)   # Tukey r = 0.5: thesis 4.2.3
    of.resolution_from(noise.traces(ana.n_noise_check, volts=True))     # the resolution on THIS segment's noise

    # the filter along the whole segment, and its amplitude and time for every event
    fs = of.filter(rec, start_s=ana.start_s, stop_s=ana.stop_s, n_workers=ana.n_workers)
    assert not isinstance(fs, list)
    amp_of, pos_of = fs.at(events.peaks, ana.search_ms * 1e-3)
    trig: Optional[Tuple[np.ndarray, ...]] = None
    if ana.trigger_k is not None:                             # events found on the filtered signal, and the noise ones
        trig = fs.triggers(k=ana.trigger_k) + fs.triggers(k=ana.trigger_k, mirror=True)
    del fs                                                    # 4 bytes per sample: free it before the next segment

    # ---- results to disk -------------------------------------------------------------------------------------
    events.save(out / "events.npz")
    noise.save(out)
    mv = rec.volts_per_code * 1e3
    np.savez(out / "amplitudes.npz", peaks=events.peaks, time_s=events.peaks / rec.rate,
             height_mV=events.heights * mv, amplitude_mV=amp_of * 1e3, filter_sample=pos_of,
             sigma_mV=of.sigma_measured * 1e3)
    with open(out / "amplitudes.csv", "w") as fh:
        fh.write("event,peak_sample,time_s,height_mV,filter_amplitude_mV,filter_sample\n")
        for i, (p, h, a, q) in enumerate(zip(events.peaks, events.heights, amp_of, pos_of)):
            fh.write(f"{i},{int(p)},{p / rec.rate:.6f},{h * mv:.4f},{a * 1e3:.4f},{int(q)}\n")
    if trig is not None:
        t_s, t_a, t_sig, m_s, m_a, m_sig = trig
        tol = int(0.003 * rec.rate)
        in_pre = np.array([np.any(np.abs(events.peaks - q) < tol) for q in t_s], dtype=bool)
        np.savez(out / "triggers.npz", samples=t_s, time_s=t_s / rec.rate, amplitude_mV=t_a * 1e3,
                 local_sigma_mV=t_sig * 1e3, in_pretrigger=in_pre, mirror_samples=m_s,
                 mirror_amplitude_mV=m_a * 1e3, k=float(ana.trigger_k or 0))
        with open(out / "triggers.csv", "w") as fh:
            fh.write("trigger,sample,time_s,filter_amplitude_mV,local_sigma_mV,also_in_pretrigger\n")
            for i, (q, a, sg, ip) in enumerate(zip(t_s, t_a, t_sig, in_pre)):
                fh.write(f"{i},{int(q)},{q / rec.rate:.6f},{a * 1e3:.4f},{sg * 1e3:.4f},{int(ip)}\n")
    if peak is not None:
        a_of = of.amplitude(peak.pulses)
        corr = peak.shape_correlation()
        np.savez(out / "template.npz", template=peak.template, template_raw=peak.template_raw, pre=peak.pre,
                 positions=peak.positions, amps_raw=peak.amps, amps_of=a_of, shape_corr=corr,
                 pulses_raw=peak.pulses_raw, baselines=peak.baselines)
        of.save(out / "filter.npz", name=rec.name, segment=segment, pre=peak.pre, n_pulses=int(len(peak.amps)))
    else:
        of.save(out / "filter.npz", **{**of.metadata, "applied_to": rec.name, "segment_applied": segment,
                                       "loaded_from": str(ana.filter_file)})
    summary = dict(
        name=rec.name, segment=segment, duration_min=rec.duration_s / 60, rate=rec.rate,
        events=len(events), false_alarms_mirror=events.n_false,
        noise_windows=int(len(noise.starts)), noise_rms_mV=float(np.sqrt(noise.psd[1:].sum() * noise.freq[1]) * 1e3),
        filter=str(ana.filter_file) if loaded else "built from this segment",
        pulses_in_template=int(len(peak.amps)) if peak is not None else int(of.metadata.get("n_pulses", 0)),
        template_shape_corr_median=float(np.median(corr)) if peak is not None else float("nan"),
        events_above_5sigma_filter=int(np.sum(amp_of > 5 * of.sigma_measured)),
        filter_trigger_k=ana.trigger_k,
        filter_triggers=int(len(trig[0])) if trig is not None else None,
        filter_triggers_mirror=int(len(trig[3])) if trig is not None else None,
        filter_triggers_excess=int(len(trig[0]) - len(trig[3])) if trig is not None else None,
        f_max_Hz=float(of.f_max), resolution_expected_uV=of.sigma_theory * 1e6,
        resolution_measured_uV=of.sigma_measured * 1e6, runtime_s=time.time() - t0)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    used = Config(cfg.recording, replace(cfg.analysis, segments=[segment]), str(out), cfg.metadata)
    used.save(out / "config_used.jsonc")

    figures = [("noise_asd.png", lambda ax: plot_noise_asd(noise, ax=ax)),
               ("noise_selection.png", lambda ax: plot_noise_selection(noise, axes=[ax])),
               ("amplitudes.png", lambda ax: _plot_amplitudes(ax, events.heights * mv, amp_of * 1e3,
                                                              of.sigma_measured * 1e3, rec.name))]
    if trig is not None:
        figures.append(("triggers.png", lambda ax: _plot_triggers(ax, trig[1] * 1e3, trig[4] * 1e3,
                                                                   float(ana.trigger_k or 0), rec.name)))
    if peak is not None:
        figures += [("template.png", lambda ax: plot_pulses(peak, ax=ax)),
                    ("pulse_vs_noise.png", lambda ax: plot_pulse_vs_noise(peak, noise, ax=ax))]
    for fname, draw in figures:
        fig, ax = plt.subplots(figsize=(10, 4.5)); draw(ax); fig.tight_layout(); fig.savefig(out / fname, dpi=110)
        plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4)); plot_filter(of, ax=ax); fig.tight_layout()
    fig.savefig(out / "filter.png", dpi=110); plt.close(fig)

    print(f"\nsegment {segment}: results in {out}  ({summary['runtime_s']:.0f} s)")
    for k, v in summary.items():
        print(f"  {k:28s} {v:.4g}" if isinstance(v, float) else f"  {k:28s} {v}")
    return summary


def cmd_run(args: argparse.Namespace) -> None:
    cfg = Config.load(args.config)
    if args.segments:
        cfg.analysis.segments = "all" if args.segments == ["all"] else [int(x) for x in args.segments]
    if args.filter:                                             # relative to where the command runs
        cfg.analysis.filter_file = str(Path(args.filter).resolve())
    if cfg.analysis.filter_file and not Path(cfg.analysis.filter_file).exists():
        sys.exit(f"filter file not found: {cfg.analysis.filter_file}")
    cfg.validate()
    segments = cfg.segment_list()
    print(f"{cfg.recording.name}: analysing segment(s) {segments} -> {cfg.output_dir}\n")

    rows = []
    for k, seg in enumerate(segments, 1):
        print(f"\n#################### segment {seg} ({k} of {len(segments)}) ####################")
        rows.append(run_segment(cfg, seg))

    out = Path(cfg.output_dir) / "summary_segments.json"
    out.write_text(json.dumps(rows, indent=2))
    cols = ("segment", "events", "filter_triggers", "filter_triggers_mirror", "filter_triggers_excess",
            "noise_rms_mV", "resolution_expected_uV", "resolution_measured_uV")
    print(f"\n==================== {len(rows)} segment(s), table in {out} ====================")
    labels = dict(segment="segment", events="pretrig ev", filter_triggers="OF trig", filter_triggers_mirror="OF mirror",
                  filter_triggers_excess="OF excess", noise_rms_mV="noise mV", resolution_expected_uV="sig exp uV",
                  resolution_measured_uV="sig meas uV")
    print("  ".join(f"{labels.get(c, c):>12.12}" for c in cols))
    for r in rows:
        print("  ".join(f"{r[c]:>12.4g}" if isinstance(r[c], float) else f"{str(r[c]):>12}" for c in cols))


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="python -m optimum_filter", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("template", help="write a blank configuration file")
    s.add_argument("path"); s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_template)

    s = sub.add_parser("from-daq", help="configuration from a DAQ long-run folder (manifest.jsonl)")
    s.add_argument("run_dir"); s.add_argument("-o", "--output", required=True, help="the .jsonc to write")
    s.add_argument("--channel", default="ai9"); s.add_argument("--segments", type=int, nargs="*")
    s.add_argument("--name"); s.add_argument("--results", help="output_dir for 'run', relative to the config "
                                                               "(default: ../results/<config name>)")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_from_daq)

    s = sub.add_parser("info", help="check a configuration and its files")
    s.add_argument("config"); s.set_defaults(func=cmd_info)

    s = sub.add_parser("run", help="run the whole analysis from a configuration")
    s.add_argument("config"); s.add_argument("--segments", nargs="+", help="overrides analysis.segments: indices, or all")
    s.add_argument("--filter", help="a saved filter (.npz) to apply; overrides analysis.filter_file")
    s.set_defaults(func=cmd_run)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
