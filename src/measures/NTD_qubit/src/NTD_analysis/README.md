# Optimum filter for NTD particle pulses

The `optimum_filter` package finds particle pulses in long NTD recordings and measures their energy with an
optimum filter (Gatti–Manfredi). In short:

1. **Pre-trigger.** Find the pulses on the raw signal: local baseline plus a k·σ threshold.
2. **Noise.** Take pulse-free windows and compute the noise power spectrum from them.
3. **Template.** Fit the pulses, keep the best ones from all the files, and average them into one template.
4. **Filter.** Build the filter from the template and the noise spectrum, then measure its resolution on the noise.
5. **Apply.** Run the filter over every file: the amplitude of every event, plus the triggers found on the filtered
   signal.

You can run it in two ways:
- **From the command line**, with a config file that holds every setting. This is the usual way for long runs.
- **From Python, in a notebook**, one step at a time. This is the way to look closely at something.

---

## 1. Setup

You need the `QAnalysis` conda environment (numpy, scipy, matplotlib, h5py). Go to the folder of this README
(`src/NTD_analysis`, wherever your copy of the repository is) and run:

```bash
conda activate QAnalysis
export PATH="$PATH:$PWD/bin"
optimum_filter --help
```

`$PWD` is the folder you are in, so run the `export` line from `src/NTD_analysis`. It lasts until you close the
terminal. To keep it, add it to the end of `~/.zshrc` with the full path written out (`$PWD` would be wherever a new
terminal starts), e.g. `export PATH="$PATH:/path/to/repo/src/measures/NTD_qubit/src/NTD_analysis/bin"`.

`bin/optimum_filter` is a small launcher, the same as `python -m optimum_filter`. With `bin` on your PATH it works
from any folder. The examples below run from `src/NTD_analysis`, because their paths start from there.

The shell examples below have no comments on purpose. zsh does not treat `#` as a comment when you paste commands,
so a pasted comment fails (for example `export: not valid in this context`).

---

## 2. Command line: quick start

1. Make a config with every key, explained:
   ```bash
   optimum_filter template config.json
   ```
2. Edit `config.json`: set at least `recording.daq_run` and `recording.channel`.
3. Check it (files, durations, volts scale, output folders):
   ```bash
   optimum_filter info config.json
   ```
4. Build the filter (written to `build_dir/filter.npz`):
   ```bash
   optimum_filter build config.json
   ```
5. Filter all the data (written to `apply_dir/results.h5`):
   ```bash
   optimum_filter apply results/filters/calibration_2h/filter.npz config.json
   ```

`build` and `apply` print what they do, and they also write it to a log in their output folder, warnings and
errors included. Their figures go to the same folder.

| Command | Does | Writes |
|---|---|---|
| `template PATH` | copies the commented example config | `PATH` |
| `info CONFIG` | checks the config and the data files | nothing |
| `build CONFIG [-o DIR]` | pre-trigger, noise, fits and template, filter | `filter.npz`, `report.md`, `build.log`, `events.npz`, 11 figures |
| `apply FILTER CONFIG [-o DIR]` | pre-trigger, then the filter on every file | `results.h5`, `apply.log`, up to 7 figures |

- `-v` (verbose) on `build` and `apply` adds the statistics of every segment (mean, std, median in codes and mV)
  and the pre-trigger's detailed printout, as in the notebook. Without it the log is shorter.
- `-o DIR` writes to another folder for one run. Without it, the folders are `build_dir` and `apply_dir` from the
  config.
- `apply` can use any saved filter: one built from another run, or one saved from a notebook with `of.save(...)`.
  So you can build the filter once, on a good calibration run, and apply it to every later measurement.

**A quick test before a long run:** set `"stop_s": 600` in `analysis`. Every file is then cut to its first
10 minutes, and `build` and `apply` finish in seconds.

### Figures

`build`, in `build_dir`:
`01_signal_baseline`, `02_pretrigger_heights`, `03_noise_selection`, `04_noise_psd`, `05_noise_stability`,
`06_best_pulse_fits`, `07_template`, `08_pulse_spectra`, `09_resolution`, `10_filter_composition`,
`11_padded_template`, `baseline_drift` as the last one (the baseline level and the noise of every segment, in mV: a fridge event shows as a step).

**`report.md`** (in `build_dir`) is written by `build` at the end: the result (resolution expected and measured,
pulses used, triggers per segment), the settings used, and every figure above in order. Open it in VS Code
(preview) or any Markdown viewer; it links to `build.log` and the PNG files in the same folder.

`apply`, in `apply_dir`:
`01_resolution_per_segment`, `02_noise_stability`, `03_triggers_heights`, `04_raw_vs_filtered`,
`05_largest_pretrigger`, `06_largest_triggers`, `07_filter_only`, `08_filter_lowest` (the 10 smallest triggers
the filter finds that the pre-trigger missed; they depend on `trigger_k`).

With only one file there is no noise-stability figure, so the later numbers shift down by one.

---

## 3. The config file

The config is JSON. `//` comments and trailing commas are allowed. Relative paths are read from the config file's
own folder. A key you leave out takes its default, and a misspelled key is an error, so a typo cannot pass
silently. Every key, with what it does: [`optimum_filter/config_template.jsonc`](optimum_filter/config_template.jsonc)
(the same file `optimum_filter template` copies).

The `analysis` settings are grouped by the module they belong to: `pretrigger`, `noise`, `template`, `filter` and
`apply`. The general ones (`segments`, `start_s`, `stop_s`, `window_ms`, `n_workers`, `bins`) sit directly in `analysis`.
`window_ms` is the filter window (noise windows and template) in milliseconds; it is turned into samples with the
recording's rate (328 ms at 25 kS/s = 8200 samples). You can give it in samples as `N` instead, but not both.
Each group is optional, and so is each key inside it: give only what you change. `n_workers` sets how many cores
every step uses: threads for the pre-trigger, noise and filter, processes for the pulse fits. `null` uses all the
cores; fewer workers use less memory. A key placed in the wrong group is
an error that names the right group.

A minimal config ([`configs/calibration_2h.jsonc`](configs/calibration_2h.jsonc)):

```jsonc
{
  "recording": {
    "daq_run": "../../../../../data/NTD_Qubit/NTD/calibration_NTD/calibration_test_source_2h",
    "channel": "ai9",
    "name": "calibration Usource 2h"
  },
  "analysis": {
    "segments": "all",
    "window_ms": 328,
    "n_workers": 8,
    "pretrigger": {"k": 8, "max_width_ms": 30},
    "apply": {"trigger_k": 10}
  },
  "build_dir": "results/filters/calibration_2h",
  "apply_dir": "results/calibration_2h/apply"
}
```

The full config, every setting with its default and a comment, is [`config.json`](config.json) (a copy of
[`optimum_filter/config_template.jsonc`](optimum_filter/config_template.jsonc)):

```jsonc
"analysis": {
  "segments": "all", "start_s": 0.0, "stop_s": null, "window_ms": 328, "n_workers": 8, "bins": 150,
  "pretrigger": {"k": 8, "sigma": "std", "window_s": 0.5, "distance_s": 0.2, "chunk_s": 100.0,
                 "sigma_window_s": 5.0, "max_width_ms": 30},                   // pretrigger.py
  "noise":      {"margin_before": 1.0, "margin_after": 5.0, "n_std": 1.0, "two_sided": true,
                 "references": {"mains": 50.0, "pulse tube": 1.4}},          // noise_layout_maker.py
  "template":   {"min_snr": 20, "n_best": 10, "max_shape_dev": 0.3, "refine": 3},  // pulse_fit.py, peak_layout_maker.py
  "filter":     {"info_fraction": 0.999, "n_noise_check": 3000},              // optimum_filter.py
  "apply":      {"trigger_k": 10}                                             // optimum_filter.py (apply)
}
```

**`recording`: the data.** You can give it in two ways:
- `daq_run` + `channel`: a folder written by the USB-6289 driver. The file list, sampling rate, data type and the
  code-to-volt conversion are read from its `manifest.jsonl`, using the card's own calibration. A file the driver
  never closed (after a crash or power cut) is still found.
- `daq_run` as a list of folders + `channel`: several measurements merged into one recording. The files of the
  first folder come first, then those of the second, and the segments are numbered 0, 1, 2, ... across all of them.
  The folders must have the same sampling rate, data type and code-to-volt conversion; otherwise `build` stops with
  an error naming the difference.
  ```jsonc
  "recording": {"daq_run": ["../data/run_monday", "../data/run_tuesday"], "channel": "ai9"}
  ```
  `optimum_filter info CONFIG` shows which segment number each file got. In Python: `config_from_daq_runs([a, b], "ai9")`.
- `files` + `rate` + `datatype` + `volts_per_code`: any raw binary files, for data from another instrument.

**`segments`: which files.** Each form below is a separate value; the results are shown after the arrows.
- `"all"`
- `3`
- `[0, 1, 2]`
- `"0:10"` → files 0 to 9. Slices work as in Python, but must be in quotes, since `[0:10]` is not valid JSON.
- `"::2"` → every second file
- `"-3:"` → the last three files
- `[0, "5:8"]` → files 0, 5, 6, 7

**`build_dir` / `apply_dir`** are where `build` and `apply` write. Without them, they are `<output_dir>/build` and
`<output_dir>/apply`.

---

## 4. Opening the results in a notebook

[`analyze_results.ipynb`](analyze_results.ipynb) is ready to use. Set `RESULTS` to your `results.h5` and run it. The
core:

```python
from optimum_filter import load_results, plot_heights, plot_filtered_events

r = load_results("results/calibration_2h/apply/results.h5")
rec = r.recording                  # the raw data (memory-mapped) if the files are reachable
of = r.optimum_filter()            # the filter that was applied

r.pretrigger                       # pre-trigger events, one Events per file (heights in ADC codes)
r.events_of                        # the same events, height = their filter amplitude
r.triggers                         # the triggers on the filtered signal (mirror triggers: noise)

ax, h = plot_heights(r.triggers, rec, bins=150, return_data=True)   # energy spectrum + the histogram data
plot_filtered_events(rec, of, r.triggers.largest(10))                # the 10 largest, raw and filtered
```

`h` holds `centres`, `counts` and `edges` in mV, so you can measure the distance between two peaks:

```python
import numpy as np
i = np.argsort(h["counts"])[-2:]
print(abs(np.diff(h["centres"][i])))
```

---

## 5. Python: the same steps by hand

**The whole pipeline from Python.** These are the same functions the command line runs:

```python
from optimum_filter.pipeline import build, apply

filter_file = build("config.json")                 # -> build_dir/filter.npz (+ log, figures)
results = apply(filter_file, "config.json")        # -> apply_dir/results.h5
```

**Step by step,** to inspect or change one step:

```python
from optimum_filter import *

cfg = Config.load("config.json")             # or: config_from_daq_run(run_dir, channel="ai9")
rec = Recording(cfg)                         # all the files, memory-mapped

events = PreTrigger(k=8, max_width_ms=30).run(rec, segments=[0, 1])        # where the pulses are
noises = NoiseLayout.of_recording(rec, events, nsl=8200)                    # noise of every file
fits = fit_segments(rec, events, min_snr=20)                                # fit the large pulses
best = best_of(fits, 10, max_shape_dev=0.3)                                 # the 10 best of all files
peak = PeakLayout.from_segments(rec, events, fits, only=best, baseline="fit", amplitude="fit",
                                weights="snr2", refine=3, noise_psd=noises.psd_filter)
of = OptimumFilter(peak.template, noises.psd_filter, rec.rate)              # the filter
of.save("results/filters/my_filter.npz")

of = OptimumFilter.load("results/filters/my_filter.npz")
res = of.apply(rec, events, k=10)            # FilterResults: one FilterResult per file
plot_heights(res.triggers(), rec)            # energy spectrum of the triggers on the filtered signal
save_results("results/my_run.h5", rec, events, res, of)   # what apply writes
```

**Classifying the triggers.** This sorts every trigger into a pulse,
pile-up, glitch, saturated pulse or bad shape, and measures saturated pulses with a truncated fit. It needs the
`res` object above, not `results.h5`:

```python
from optimum_filter.classify import auto_classify

final, glitch_templates = auto_classify(of, rec, res)    # learns the glitch shapes by itself
plot_categories(res)                                     # what each trigger is
plot_heights(final.triggers(), rec)                      # pulses + pile-ups + saturated (refitted)
```

The modules, one per step:

| Module | Content |
|---|---|
| `config.py`, `daq.py` | the config file; reading a DAQ run folder |
| `recording.py` | `Recording` / `Segment`: the raw data, memory-mapped |
| `pretrigger.py` | `PreTrigger` → `Events` |
| `noise_layout_maker.py` | `NoiseLayout`: noise windows and spectra |
| `pulse_fit.py` | pulse fits (Probst et al. 1995, Eq. 36) |
| `peak_layout_maker.py` | `PeakLayout`: the template |
| `optimum_filter.py` | `OptimumFilter`, `FilterResults` |
| `classify.py` | pile-up, glitch and saturated classification |
| `pipeline.py` | `build` / `apply` (the command line) |
| `results_h5.py` | `save_results` / `load_results` |
| `plots.py` | every figure |

---

## 6. Tests

```bash
python test_pipeline.py      # about 10 s: synthetic DAQ run -> build -> apply -> load_results, amplitudes within 1 %
```

The DAQ driver has its own tests in `src/drivers/DAQ/NIUSB-6289_v2/` (`test_longrun.py`, `test_endian.py`).
