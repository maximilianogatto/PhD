"""Optimum filter for the NTD particle pulses, split into one module per step.

    config.py              Config = RecordingConfig + AnalysisConfig + output_dir + metadata   (.jsonc file)
    recording.py           Recording     the whole measurement: its Segments (one continuous file each)
                           Segment       raw codes + rate + code -> volts, stats(), report(); what the steps analyse
    daq.py                 config_from_daq_run(s) DAQ long-run folder(s) (manifest.jsonl) -> Config
    pretrigger.py          PreTrigger    -> Events: where the pulses are (local baseline + k sigma)
    noise_layout_maker.py  NoiseLayout   pulse-free windows -> noise PSD
    peak_layout_maker.py   PeakLayout    isolated, aligned pulses -> template and pulse spectra
    optimum_filter.py      OptimumFilter template + noise PSD -> amplitudes and resolution
    pulse_fit.py           fit_pulses: least-squares fit of each event with Eq. 36 of Probst et al. 1995, chi2
    plots.py               figures (kept apart from the computation)
    spectral_lines.py      lines of the noise: harmonics of references, modulation (pulse tube), slow PSD
    parallel.py            thread_map: the same function on many chunks/batches at once (threads)
    report.py              the printouts: time and memory of every step
    pipeline.py            build(config) -> filter.npz; apply(filter, config) -> results.h5
    results_h5.py          save_results / load_results: the results of apply in one .h5 file
    classify.py            pulse, pile-up, glitch, saturated: what every trigger is
    __main__.py            console: optimum_filter {template, info, build, apply}   (see README.md)

In a notebook:

    from optimum_filter import *

    cfg = Config.load("config.json")                   # or config_from_daq_run(run_dir, "ai9")
    rec = Recording(cfg)                               # all the files; or Recording(my_array, rate, volts_per_code)
    seg = rec.segment(0)                               # one Segment: rec.segments = {0: Segment, ...}
    events = PreTrigger(k=5).run(seg)
    N = 8192                                           # noise window [samples] (327 ms at 25 kS/s): >= the template window
    noise = NoiseLayout(seg, events, N);  noise.compute_psd()
    peak = PeakLayout(seg, events, (40, 120), quantiles=(0.1, 0.9))   # window [ms] around the peak
    of = OptimumFilter(peak.template, noise.psd_filter, seg.rate)   # psd_filter: no window, as the filter sees the data
    of.resolution_from(noise.traces(2000, volts=True))
"""
from .config import AnalysisConfig, Config, RecordingConfig, scale_from_range, strip_comments, TEMPLATE_PATH
from .daq import config_from_daq_run, config_from_daq_runs
from .recording import Recording, Segment, as_segment
from .pretrigger import PreTrigger, Events, SegmentEvents, local_baseline, local_sigma
from .noise_layout_maker import NoiseLayout, SegmentNoise, read_lines
from .spectral_lines import REFERENCES, LineModulation, find_lines, harmonic_of, line_modulation, modulations, slow_psd
from .peak_layout_maker import PeakLayout
from .optimum_filter import FilteredStream, FilterResult, FilterResults, OptimumFilter
from .results_h5 import StoredResults, load_results, save_results
from .classify import GlitchTemplate, auto_classify, auto_glitches, build_glitch_template, classify
from .pulse_fit import PulseFits, best_of, fit_pulses, fit_segments, fit_window, pulse_model, seed_crossings, seed_derivative
from .plots import plot_events, plot_noise_asd, plot_noise_psd, plot_noise_selection, plot_line_modulation, plot_slow_psd, plot_heights, plot_heights_compare, plot_hist_compare, plot_pretrigger, plot_pulse_fits, plot_peaks, plot_baseline, plot_template_fit, plot_pulse_spectra, plot_filter_composition, plot_padded_template, plot_filtered_events, plot_pulses, plot_pulse_vs_noise, plot_filter, plot_resolution, plot_chi2, plot_truncated_fits, plot_categories, plot_glitch_template

__all__ = ["GlitchTemplate", "auto_classify", "auto_glitches", "build_glitch_template", "classify", "Config", "RecordingConfig", "AnalysisConfig", "scale_from_range", "strip_comments", "TEMPLATE_PATH",
           "config_from_daq_run", "config_from_daq_runs",
           "Recording", "Segment", "as_segment", "PreTrigger", "Events", "local_baseline", "local_sigma", "NoiseLayout", "read_lines", "REFERENCES", "LineModulation", "find_lines", "harmonic_of",
           "line_modulation", "modulations", "slow_psd", "PeakLayout", "OptimumFilter", "FilteredStream", "FilterResult", "FilterResults", "StoredResults", "load_results", "save_results", "SegmentEvents", "SegmentNoise", "PulseFits", "best_of", "fit_pulses", "fit_segments", "fit_window", "pulse_model", "seed_crossings", "seed_derivative",
           "plot_events", "plot_noise_asd", "plot_noise_psd", "plot_noise_selection", "plot_line_modulation", "plot_slow_psd", "plot_heights", "plot_heights_compare", "plot_hist_compare", "plot_pretrigger", "plot_pulse_fits", "plot_peaks", "plot_baseline", "plot_template_fit", "plot_pulse_spectra", "plot_filter_composition", "plot_padded_template", "plot_filtered_events", "plot_pulses", "plot_pulse_vs_noise", "plot_filter", "plot_resolution", "plot_chi2", "plot_truncated_fits", "plot_categories", "plot_glitch_template"]
