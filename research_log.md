# Research Log

## 09/12/2026 - wednesday
**Done**
- Group meeting. #meeting
- Update research log. #doc
- [daq] `manifest.jsonl` has the start of the run and the close time of every segment (`wall`, UTC; Spain = UTC+1 in winter). Use it for the dates in the logs. #learn

## 07/12/2026 - monday
**Done**
- [ntd_qubit] change the Yebes' HEMT for Low Noise Amplifier (LNA).
  - Using the same bracket we have in Bluefors.
  - Change the alimentation PIN soldering the cables.
  - Change voltage source to 12 V.

**ToDo**
- [ntd_qubit] Check cavity's conenction (IN and OUT).

## 05/12/2026 - saturday
**Errors**
- [ntd_qubit] we cannot see the resonance, so we decide to warm up the fridge and change the Yebes HEMT for Low Noise Amplifier (LNA) because Yebes is not working properly.

## 04/12/2026 - friday
**Done**
- [ntd_qubit] Elia, Ari and I have a meeting with Hawraa to discuss about which type of source we should use for NTD calibration. The conclusion were:
  - We should try with alpha source (which we have in the lab, made by Hawraa) and put it facing the silicon (inside the fridge).
- [ntd_qubit] We place the source in the position but now we should't rotate the caity because the source is free, I mean it is not fixed to the cavity. So we should be careful with the cavity rotation. For that reason we add 90 degree SMA conector to the cavity ports and put it inside the 2 shields (mu metal and aluminium). Then, close the firdge and start cold down (we were in the lab on friday until 21 o'clock...).

**Errors**
- [ntd_qubit] We cannot see the cavity resonance at room temperature, but probably because the lines are not superconductor yet, so Niobium titanium lines have high losses. 

**ToDo**
- [ntd_qubit] Check the cavity resonance at low temperature ~4K (after cold down but before condensing).

## 03/12/2026 - thursday
**Done**
- [ntd_qubit] Finish the filter script and test it with the data along 1 day. We found that:
  - The filter works properly and we can see the pulses in the data  (also detect peaks which were not detected in pretriger).
  - The filter is not working properly with the noise, so we should check it and fix it.
- Presentation of the results of the NTD qubit project to Hawraa them. #presentation
- [ntd_qubit] `Recording.select([...])` and `Recording.merge(a, b)`: pick hours or join runs without copying data (same rate only: 25 031 ≠ 25 000 S/s). #feature
- [ntd_qubit] Filter 3x faster (24 h: 73 → 22.5 s): overlap-add + float32, same result. #feature
- [ntd_qubit] `comparation_free_source_24g.ipynb` with `plot_hist_compare` (same bins, reference, ratio, `density`). Filtered rate: 65 / 60 / 68 per hour (free+pulses / source / source+pulses): the source adds no events. #analysis

**Errors**
- [ntd_qubit] Pre-trigger + filter in one pass is not faster: reading the files takes ~0.15 s per hour, computing ~1 s. #learn

## 02/12/2026 - wednesday
**Done**
- [ntd_qubit] The package works on a whole `Recording`: `pretrigger.run(rec)`, `NoiseLayout.of_recording(rec, events, window_ms)`, `of.apply(rec, events)`; events save/load. The noise window is set in ms (328 ms → N = 8200). #feature
- [ntd_qubit] Fits in parallel processes: 24 h in 44 s. For the filter threads are better (limited by memory). #feature
- [ntd_qubit] Filter-weighted noise stability correlates 0.98-0.99 with the σ measured per hour (broadband 0.02-0.25); hours 15-23 are 14-19 % worse. #analysis

**Errors**
- [ntd_qubit] The filter output rings around big pulses (~10 % lobes, -20 % at -9 ms) and they were taken as triggers. Side-lobe veto `lobe_frac` = 0.15: 2178 → 1522 triggers. #learn

## 01/12/2026 - tuesday
**Done**
- [ntd_qubit] Calibration measurement: 
  - 1 day without the radioactive source and sending pulses to the qubit.
- [ntd_qubit] Fit quality: $\delta = \sqrt{\chi^2_{pulse}-1}/SNR$ over t0 to t0 + 3 τ, ranked by $\max(\delta, \text{noise}/\text{amplitude})$. Pile-up flag fixed; $\tau_t$ in the shape check. #feature
- [ntd_qubit] Windows in ms (fit 30 + 100 ms; template 40 ms + 7 τ); the filter zero-pads the template, so template and noise windows are independent. Template = average of the 10 best of all 24 h (`fit_segments`, `best_of`, `PeakLayout.from_segments`). #feature
- [ntd_qubit] `filter_24h.ipynb`: the full 24 h pipeline (noise, peaks in mV, PSD, build/save/load the filter, filtered peaks). Line rms bug fixed. #feature

**Errors**
- [ntd_qubit] PSD for the filter: rectangular window, not Hann (Hann: expected σ 0.95 mV, measured 1.14; rectangular 1.08 vs 1.08). Noise windows > 0.33 s are worse (best 328 ms). `f_min` cut: no gain. #learn

**ToDo**
- [ntd_qubit] The pre-trigger misses some big pulses (seg 10, 263 s, 167 mV): check the width cut.
- [ntd_qubit] `peak_layout.ipynb` still uses `noise.psd`: switch to `psd_filter`.
- [ntd_qubit] Rebuild the filter for other rates; threshold from the mirror count; keV calibration with the alpha source.

## 30/11/2026 - monday
**Done**
- [ntd_qubit] Finish peak layout in the optimum filter:
  - Modify PreTrigger: add a window parameter in which std of the signal is computed, then the trigger of k sigmas is applied. `sigma_window_s` = 5 s (default): std of 0.5 s blocks + running median, so a pulse does not raise its own threshold. In the burst at 1320-1388 s: 38 → 1 false triggers; injected 10σ pulses: 4 % → 74 % detected.
  - Width cut `max_width_ms` = 15 ms (default): noise humps are 20-60 ms wide, NTD pulses ~7 ms. At 3300-3484 s: 59 → 7 false peaks, no clear pulse lost.
  - `Recording` = whole measurement, `Segment` = one file (stats, baseline, report). #feature
  - Pulse fit with Eq. 36 of Pröbst 1995 (`fit_pulses`): least squares with soft_l1, seeds from level crossings and from derivatives, fitted with the peak height H and $\tau_n/\tau_{rise} \ge 1$ instead of $A_n$. #feature
  - Template from the best fits: clean, SNR ≥ 20, normal shape (±30 %), aligned with the OF (uses the noise PSD), N = 4096 (164 ms). 17 pulses in the first hour of `2khz_newsource`.
  - Optimum filter: phase factor $e^{-i\omega\tau_M}$ explicit, save/load (template + noise PSD), applied along the whole segment (FIR kernel, 1 h in 1.2 s), triggers on the filtered signal (local σ, dead time of one window, mirror test). Also in the console `run` (`filter_file`, `trigger_k`). #feature
- [ntd_qubit] `calibration.ipynb`: free vs source, first 2 h: 46 vs 102 events, the extra ones mostly < 500 mV. Baseline drifts ~20 mV in 24 h; noisier hours 10, 17, 19 (std 8-10 mV vs ~5 mV). #analysis
- [ntd_qubit] Calibration measurement: 
  - 1 day with the readioactive source and sending pulses to the qubit 
  
**Errors**
- [ntd_qubit] Local sigma with MAD fails with spiky noise (1044 triggers): it only sees the core of the noise. Use std.
- [ntd_qubit] Fit with $A_n$ diverges ($A_n \sim 10^7$, 700 evaluations): our pulses have $\tau_{rise} \approx \tau_n \approx$ 1.85 ms (Bessel filter?). Fit H instead of $A_n$.
- [ntd_qubit] Seeds: the derivative ones are closer (5 %) but the crossing ones reach the best fit more often and faster on the full window. Default derivative + crossings if $\chi^2_{red}$ > 2; `seed="crossings"` is the better choice for now.
- [ntd_qubit] Fit of the average template has structure in the residual (2.6x the noise). The filter from the fit is 4 % better in σ but reads amplitudes 6.6 % low. Use the average.
- [ntd_qubit] The largest pulses (≥ ~1.2 V) have another shape (rise 0.7 ms, $\tau_n$ 4.6 ms): non-linear or hits in the NTD. Keep them out of the template.
- [ntd_qubit] The noise of the filter output is not Gaussian: kσ does not give the false trigger rate. At 8σ: 372 triggers, 186 mirror (noise). Choose the threshold from the mirror count.
- [ntd_qubit] ~10 pre-trigger events have 40-60 mV raw but only 8-16 mV in the filter: not pulse-shaped, noise triggers.

**ToDo**
- [ntd_qubit] More pulses for the template (more hours): 17 is few, the template noise is visible above 1 kHz (no effect on σ).
- [ntd_qubit] Threshold of the filter triggers from the noise trigger rate (Mancuso 2019).
- [ntd_qubit] The pulse model misses 1-2 % of the shape: try the Bessel response in the model.
- [ntd_qubit] The console `run` still builds the filter with the old recipe; port the notebook pipeline (best fits, OF alignment).
- [ntd_qubit] Calibration line to keV.


## 27/11/2026 - friday
**Done**
- [ntd_qubit] Storage: `events.npz` + `noise_layout.json` (recipe + check) is enough. The noise layout is rebuilt in ~1 s and refused if it does not give the same windows. #feature
- [ntd_qubit] Line modulation (demodulation) streamed by blocks: 600 MB → 14 MB per line, same result.
- [ntd_qubit] Calibration measurement:
  - 2 hours without anything
  - 1 day with the radioactive source

**Errors**
- [daq] Rate: asked 25001 S/s, got 25031.29 S/s = 20 MHz / 799 (DAQmx coerces to the next faster rate). No aliased mains at 18.7, 31.3, 68.7, 81.3 Hz, so 25001 did not help with the harmonics. #learn

**ToDo**
- [daq] Next runs at 25000 S/s (20 MHz / 800): mains harmonics stay on multiples of 50 Hz.
- [ntd] Check the Bessel cutoff as anti-aliasing filter (the manel PSD rises above 8 kHz, folding?).
- [ntd_qubit] Measurement wit radioactive source and sending pulses to the qubit.


## 26/11/2026 - thursday
**Done**
- [ntd_qubit] `optimum_filter` package in `NTD_analysis/optimum_filter/`: config `.jsonc` (recording, analysis, output_dir, metadata), `from-daq`, console `run`, PreTrigger, NoiseLayout, PeakLayout, OptimumFilter. Type hints, mypy clean. #feature
- [ntd_qubit] Pretrigger and noise layout in parallel threads (1 h: 1.8 → 0.6 s).
- [ntd_qubit] Noise layout: margins in units of the pulse width (1 before, 5 after), selection band mean ± n_std·std, traces kept as uint32.
- [ntd_qubit] Spectral lines of the noise with references (mains 50 Hz, pulse tube 1.4 Hz): the non-mains lines (316, 443, 523, 613, 710, 980, 1113 Hz) are modulated at 1.4 Hz → pulse tube (1113 Hz: 21x). Same lines and size in both sources: cryostat, not the source. 50/100 Hz not modulated. #analysis
- [doc] Read Mancuso et al. 2019 (energy threshold from the noise trigger rate). #doc
- [ntd] Compare noise between comercial source and Manel source. I sent the data to Manel to modify the source.

**Errors**
- [ntd_qubit] Commercial source: the noise is not stationary, bursts of 10-20 mV for minutes (first 12 min, ~22, 36, 42, 48-60 min). mean ± std is centred between the quiet peak and the bursts, so its PSD mixes both: the source comparison was unfair.
- [ntd_qubit] Manel source: half of the noise power is in lines. 5.8 Hz line only in this run, and the 50 Hz pickup is modulated at ~5.7 Hz (microphonics?).

**ToDo**
- [ntd] Check the pulse tube frequency on its controller; short run with the PT off.
- [ntd] Identify the 5.8 Hz source.


## 25/11/2026 - wednesday
**Done**
- [ntd_qubit] Fixed the optimum filter (`ntd_optimal_filter.ipynb`): window of 82 ms, template weighted by amplitude and set to zero outside the pulse (-10 to +40 ms). #fix
  - First hour of data: $\sigma = 1.33$ mV, threshold $6.8\sigma$ = 9.0 mV, 84 events, 56 kept after the flags.
  - Flag events close to a pulse 5x larger (150 ms after, 60 ms before): 27 of 84. Events below $6.8\sigma$ of the local noise (10 s blocks) are also removed (1 event).

**Errors**
- [ntd_qubit] The 326 ms window of 24/11 was wrong: the "slow tail" was 33/50 Hz ripple left in the template. A noisy template gives a noisy filter ($\sigma$ went from 4.07 to 1.36 mV after the fix, first 30 min).
- [ntd_qubit] Many small events are artifacts of big pulses: their decay (after) and the non-causal filter response (before).
- [ntd_qubit] Small events on the ripple are ambiguous, they can't be classified by eye.

**ToDo**
- [ntd_qubit] Add a shape test (residual after subtracting $A \times$ template vs noise) for the small events.
- [ntd_qubit] Check pulse shape vs amplitude (linearity), since the filter assumes a fixed shape.
- [ntd_qubit] Calibrate to keV with a radioactive source line; until then amplitudes are in volts.


## 24/11/2026 - tuesday
**Done**
- [ntd_qubit] Read chapter 4.2 of Ferreiro Iachellini's thesis (CRESST-III) about the optimum filter: $H(\omega) = K \, \hat{s}^*(\omega) e^{-i\omega t_M} / N(\omega)$, template from averaged pulses and $N(\omega)$ from windows without pulses. #doc
- [ntd_qubit] First version of the optimum filter in `src/measures/NTD_qubit/test_T1_particle_detection/src/NTD_analysis/ntd_optimal_filter.ipynb`. #feature


## 20/11/2026 - friday
**Done**
- [ntd_qubit] Using the readout model to detect events with chains of $\ket{0}$ (simulation, $\tau$ = 370 ns, $T_1'$ = 100 ns, events longer than the window). #analysis
  - Moving the threshold helps only a few %: best about $-1.4\times10^{-4}$, now $-1.455\times10^{-4}$.
  - At a similar false-positive probability, detection goes from 0.44 (15 zeros in a row) to about 0.9 allowing some 1s in a window of 21 shots. A soft detector (log-likelihood per shot) adds a few % more.
- [ntd_qubit] The decay can't be deconvolved shot by shot (only one integrated value). We can get $P(e|x)$ per shot, or fit the $\ket{e}$ fraction of a set of shots.
- [doc] Cited Gambetta 2007 in the note (new `references.bib`, exported from Zotero). #doc
- [ntd_qubit] Change the Manel source to the commercial source. #feature
- [tenma] QCoDeS driver for the Tenma 72-2635 power supply (voltage, current limit, output on/off) and example notebook, in `src/drivers/tenma_72_2635/`. I didn't find an official driver. #feature
  - Serial 9600 8N1. `OUT1`/`OUT0` switches CH1 and CH2 together; the commands don't address CH3 (5 V).
  - Per-channel output, tracking and the status bits come from the 72-13300 series syntax: they may not work on this model.
  - For $\pm 12$ V: independent mode, CH1 (−) to CH2 (+) as GND. Set the current limit before turning the output on.

**Errors**
- [ntd_qubit] The +20 % by moving the threshold (18/11) was wrong: that model took all the event shots as $\ket{g}$.
- [ntd_qubit] The detection scripts were only temporary files, they are not in the repo.
- [tenma] The driver and the notebook are not tested yet: I only checked that the driver compiles and the notebook is valid JSON.

**ToDo**
- [ntd_qubit] Notebook for the detection (windowed count and soft detector) and test it on real data.
- [ntd_qubit] Check if the long runs store I for each shot or only the bit.
- [tenma] Test the driver on the supply: `*IDN?`, reply format, `STATUS?` and per-channel output. Check $\pm 12$ V with a multimeter, and that the GND terminal is not connected to CH1 (−).


## 19/11/2026 - thursday
**Done**
- [ntd_qubit] New model in the note: $f_e^{dec} = S\,\mathcal{N}_e + (1-S)\,P(x)$, with $S$ the probability of surviving the readout and $P$ the plateau normalised to 1. #analysis
  - $T_1$ = 3.72 µs and $\kappa$ fixed, $S$ free: $S = 0.823 \pm 0.005$ (deviance 328), while $e^{-t_m/T_1}$ = 0.764.
  - $S$ = 0.82-0.83 for any $T_1$ between 2 and 10 µs: the data fix $S$, not $T_1$. The 5.1 µs of before is the $T_1$ that gives this $S$.
  - Function `fit_decay_model_S` in `IQ_blobs_analysis.ipynb`; updated table and figures of the note.

**ToDo**
- [ntd_qubit] Understand why 17.7 % decay in 1 µs and not 23.6 %: $T_1$ during readout, or the 3.72 µs reference.


## 18/11/2026 - wednesday
**Done**
- [ntd_qubit] Modify Bessel filter of the circuit. Modify Bessel resistance to 200 $\Omega$ so the cuttoff in near to 2.2KHz as Hawraa suggested. #feature
- [doc] Search of papers about optimum filter for particle detection. #doc
- [doc] Installed Zotero MCP (`zotero-mcp-server`) with semantic search, local mode, without write access. Index with `zotero-mcp update-db --fulltext`. #feature
  - Install with `uv tool install --python 3.12 "zotero-mcp-server[semantic,pdf]"`.
  - Zotero must be open with "Allow other applications on this computer to communicate with Zotero" enabled.
- [ntd_qubit] IQ-blob model: added to the note how the blob routine sets means, angle and threshold, and why the mean of the $\ket{e}$ shots is shifted from the peak (decay during readout). #analysis
- [ntd_qubit] Run 127 with $T_1$ = 3.72 µs fixed: deviance 787, 645 with the resonator (328 with $T_1$ free). The gap is open.
- [ntd_qubit] The threshold already minimizes the wrong assignments. A crude model suggested +20 % detection of chains of zeros moving it towards $\ket{e}$ (checked on 20/11).
- [ntd_qubit] Model variants (`IQ_blobs_analysis.ipynb`): a plain Gaussian for the false positives of $\ket{g}$ is worse (328 $\to$ 368), so they also decay. With a free weight for the plateau, $T_1$ = 3.72 µs fits well (deviance 328). #analysis
- [ntd_qubit] Weights of the integral (Gambetta 2007) tested with simulated records in `qubit_analysis/readout_weights_test.ipynb`: optimal linear kernel gives about +1 % fidelity, best box car 600-700 ns. To check with real data. #analysis

**Errors**
- [ntd_qubit] **Cause of the 55.77 % fidelity of run 128 (see 29/10):** it used `Data/qm_config.json` (qubit IF 203.35 MHz, x180 40 ns) instead of the calibrated config (IF 214.613 MHz, x180 24 ns). The $\pi$ pulse was about 11 MHz off and $\ket{e}$ was barely prepared, so the run is not usable to check $T_1$.
- [ntd_qubit] The $T_1$ of run 151 (3.72 µs) used that same config. It can still be right, but it is the reference of the gap: measure it again.
- [doc] Zotero MCP: without the `[semantic]` extra `update-db` fails (`No module named 'chromadb'`), and with the local API disabled it gives error 403.
- [doc] Zotero semantic search matched only the table of contents of the thesis; better to find the section with the PDF outline.
- [doc] LaTeX in OneDrive: pdflatex can fail while syncing (`fflush() failed`, empty PDF). Build with `-output-directory` outside OneDrive.

**ToDo**
- Repeat `10.1` with the calibrated config (IF 214.613 MHz, x180 24 ns) and fit the slices: $T_1$ should not depend on the readout length.
- Repeat the $T_1$ measurement with the calibrated config.
- Merge `qm_config.json` and `qm_config_drag.json` (already pending).

## 17/11/2026 - tuesday
**Done**
- [ntd_qubit] Merged the 16 h run in one file (int16 and uint16) for Hawraa.
- [ntd_qubit] Hawraa's `all.ntp`: positions are byte offsets (sample = position / 2). It repeats the same 49 events in 15 hourly blocks: only the first hour is real.
- [doc] Papers about fits of IQ blobs with $T_1$ decay during readout (Gambetta 2007, Walter 2017). #doc
- [ntd_qubit] IQ blobs of run 127 fitted with $T_1$ decay during readout (two Gaussians + plateau, Poisson likelihood): deviance 5056 $\to$ 328. Fitted $T_1$ = 5.4 µs, **longer than the measured 3.72 µs**. #analysis
- [ntd_qubit] $\kappa/2\pi$ = 5.70 MHz from the punchout (run 18), ring-up $2/\kappa$ = 56 ns. With the resonator $T_1$ = 5.1 µs, small effect.
- [doc] Wrote the section "Relaxation during readout" in `doc/notes/probability_readout/probability_readout.tex`, with the contrast of the blobs. Figures from `code/readout_decay_figures.py`. #doc

**Errors**
- [ntd_qubit] The editor saved over a notebook cell added from outside: reload `IQ_blobs_analysis.ipynb` before saving.


## 16/11/2026 - monday
**Done**
- [daq] Stored formats: uint32 (18-bit codes), int16 and uint16, little-endian; `convert_u32` in `postprocess.py`. Converted the 16 h and the 1 h runs to int16 and uint16. #feature

**Errors**
- [daq] `volts_per_code` used 65535 for the 18-bit codes of the uint32 files: 4x too large. Use $2^{18} - 1$. #fix

## 04/11/2026 - wednesday
**Done**
- Complete FPU postulation
- Group meeting. #meeting

**Erros**
- [ntd] setup already too noisy, we detect a lot of spikes in the baseline, and it is too unestable based on fisher to box cable movement and connection.

## 03/11/2026 - tuesday
**Done**
- Tidy up NTD setup. 
  - move amplification box for stairs to the table next to the fridge
  - soldered connection cable (using heat-shrink tubing).
  - adding foil to reduce noise.

- [ntd] Commissioned the readout box (Pessina's differential chain: DVP with 2SK146 JFETs + 4-pole Bessel, floating 9 V battery bias, $R_L = 200\ \text{M}\Omega$). Switches: DVP gain 218 (I₁ OFF), Bessel output only (switch 1 position 3 ON, one output at a time). Total gain $G = 218 \times 1.95 = 425$. #measurement Full report (switch tables, all data, references): `doc/notes/ntd_readout_2026-11-03.md`.
  - Measuring the output with both bias polarities cancels the amplifier offset: $R = \dfrac{(V_+ - V_-) R_L}{G(|V_{b+}| + |V_{b-}|)}$. In the spreadsheet (shared by Elia, postdoc): $V_{bol} = (V_+ - V_-)/(2G)$, $I = (V_{bias} - V_{bol})/R_L$, $R = V_{bol}/I$.
  - **150 kΩ test resistor** (room temperature). First point gave 144 kΩ with a 3.18 V output offset (confirmed as amplifier offset with inputs to GND, 3.210 V). I trimmed it with T₁ down to 7 mV (minimum reachable; ~16 µV at the input); it then drifts a few mV/min while the JFETs settle. Sweep $V_b$ = 0.25-3 V: $R = 151.6 \pm 1.1\ \text{k}\Omega$, linear fit slope 152.7 kΩ and intercept $-3.7$ mV $\approx 0$, no dependence on the bias. The ~1% difference with 150 kΩ is compatible with the tolerances. **The box (G = 425, $R_L$ = 200 MΩ) works and is linear.**
  - **NTD connected** (cryostat at base, ~18-19 mK), $V_b$ sweep from 0.69 V down to 0.015 V. T from $R(T) = R_0 \exp\sqrt{T_0/T}$, with $R_0 \approx 4.5\ \Omega$, $T_0 \approx 4.0$ K, fitted on the "RT" sheet (18-179 mK, 10 mV bias):

    | $V_b$ (V) | R (MΩ) | P (pW) | $T_{NTD}$ (mK) |
    |---|---|---|---|
    | 0.015 | 10.4 | 0.05 | 18.6 |
    | 0.02 | 12.6 | 0.11 | 18.1 |
    | 0.05 | 10.6 | 0.6 | 18.6 |
    | 0.07 | 10.5 | 1.2 | 18.6 |
    | 0.10 | 9.1 | 2.1 | 19.0 |
    | 0.19 | 4.7 | 4.0 | ~21 |
    | 0.20 | 6.6 | 6.2 | 19.9 |
    | 0.21 | 5.9 | 6.1 | 20.2 |
    | 0.30 | 4.9 | 10.4 | 20.7 |
    | 0.41 | 3.8 | 15.4 | 21.5 |
    | 0.69 | 2.3 | 26.5 | 23.2 |

  - $R \approx 10$-$12\ \text{M}\Omega$ at low bias, consistent with the R(T) calibration (9.7 MΩ at 18 mK). Clear self-heating: R drops when the bias rises. The 0.02 V point is not reliable (bias resolution).
  - The load curve has its maximum ($V_{NTD} \approx 7.7$ mV) between 0.4 and 0.7 V. A one-body thermal model $P = K(T^n - T_b^n)$ with n = 2-4 gives $T_b \approx 18.2$-$18.5$ mK and $G \approx 2$-$5$ nW/K (n is not fixed by the data; the model ignores the electron-phonon decoupling).
  - Electrothermal loop gain $\mathcal{L} = |\alpha| P / (G T)$: 0.18 (0.1 V), 0.45 (0.2 V), 0.66 (0.3 V), 0.86 (0.41 V), 1.14 (0.69 V). The load-curve maximum must be at $\mathcal{L} = 1$ because $Z = R(1-\mathcal{L})/(1+\mathcal{L})$ vanishes there, and it matches the data. #learn
  - 0.19 V at 13 h gave 4.7 MΩ, 0.21 V at 15:40 gave 5.9 MΩ: probably the bath temperature changed. I need to write down the mixing chamber T at each point.

**Errors**
- [ntd] Output fluctuations of tens of mV (~1% of R, i.e. $\delta T \approx 30\ \mu\text{K}$ with $\alpha \approx -7$), not improved by the foil on the connector. With a fixed R the chain is stable to ~1 mV, so the hypothesis is real temperature fluctuations of the mixing chamber or the pulse tube, not electronics noise. To be confirmed.
- [ntd] A mobile phone near the box lowers and changes the output. It can be (1) rectification in the JFETs ($\propto v_{rf}^2$) or (2) RF heating of the NTD through the lines (the old spreadsheet had a "sending GHz to cavity" point where R dropped). Mitigation: phones away or in flight mode, closed box, foil to the box ground, ferrites, RF filters in the cold lines.
- [ntd] The offset in the NTD sweep went up to 150-270 mV (7-40 mV after the trim), looks like amplifier drift. It cancels with the polarity inversion, but I need to watch the margin before saturation. An anomalous $(V_+ + V_-)/2$ in a single point (e.g. $-150$ mV at 0.19 V) means the NTD changed between the two readings.

**Operating point**
- Thermometry / R(T) calibration: ohmic zone, bias $\le$ 50 mV (P < 1 pW, $\Delta T$ < 0.3 mK).
- Detector: responsivity $S = |\alpha| V / [G T (1+\mathcal{L})]$; empirical optimum at $\mathcal{L} \sim 0.3$-$1$, i.e. ~0.1-0.4 V for this NTD. To be determined measuring pulse amplitude and noise vs bias.

**ToDo**
- [ntd] Repeat the low-bias points with the BK in the 200 mV range (0.1 mV resolution).
- [ntd] Measure the 150 kΩ with an ohmmeter and calibrate the $G/R_L$ factor of the chain.
- [ntd] Re-measure and re-adjust the offset (blue switches 3 ON).
- [ntd] Check $R_{G1}/R_{G2}$ of the additional amplifier: the RT sheet uses G = 3910 ($A_{AD} \approx 9.2$) but the Paris sheet says $A_{AD} = 4$. If it were 4, the R(T) curve is wrong by a factor ~2.3.
- [ntd] Characterize the noise: Bessel output in the oscilloscope (thermal drift / 1-1.4 Hz of the PT / 50 Hz); short measurement with the PT off; compare with the mixing chamber thermometer.
- [ntd] RF test: with inputs to GND and with a fixed R, check if the phone affects the output, to separate rectification from heating.
- [ntd] Load curves at several bath temperatures to fix n and G(T).
- [ntd] Identify the function of the switches of the bias box (resistor ladder).
- [ntd] Choose the bias for the measurement from pulse amplitude and noise.


## 02/11/2026 - monday
**Done**
- [ntd_qubit] `99_conditional_play_timing`: a skipped pulse (condition False) takes exactly the same time as a played one (spacing 1147-1149 ns, difference 0.0 ns). So the conditional reset does not shift the timing of the later pulses.
- [QM] Created `postprocess/particle.py` (loading of the packed runs, shot timing, runs of consecutive $|0\rangle$, window events) and refined the v2.0 notebooks (including `T1_detection_v2.0_windows`). #feature
- [doc] FPU application: grades equivalences. #personal

**Errors**
- [ntd_qubit] `T1_detection_v2.0_windows` stopped with a `KeyboardInterrupt` in its last cell (I interrupted it by hand).

**ToDo**
- [ntd_qubit] Analyse the 30 min run of 30/10 (398.7 M shots). I found no saved results for it.
- [ntd_qubit] Fit P($|1\rangle$) vs $\tau$ from the tau scan (rough check from the end points: about 4 µs, in line with the measured T1 of 3.72 µs). The plateau at 640-870 ns and the step between 576 ns (0.785) and 640 ns (0.726) are not explained. #research
- [ntd_qubit] Correlate the events with time (cosmic rays? radioactivity? lab noise?), and repeat with the TWPA pump off to rule out pump-related jumps. #research
- [ntd_qubit] Finish the echo T2 (`14.1_echo_T2`).
- [QM] Add the wrapper's README and tests.
- To check (from the driver's own notes):
  - `drag_coef` is still -3.9 in `Data/qm_config.json`, but the DRAG calibration of 26/10 gave -3.043 (in `qm_config_drag.json`). Merge both configs into one calibrated config.
  - The driver log has no entries after 30/10, although code changed on 02/11 and 04/11.
  - The particle monitor writes JSON and binary files in `Data/particle_t1*`, not into the QCoDeS database or the log. Is that intentional?
  - ToF was detected at 320 ns (16/10), 336 and 325 ns (20/10); the saved config says 348 ns.
  - The resonance moved between 7.8746 GHz (19/10, run 10) and 7.84425 GHz (20/10, run 33); the config now has IF 75.342 MHz (7.8763 GHz). Which one is the real resonator frequency, and why did it move (TWPA on/off)?

## 30/10/2026 - friday
**Done**
- [ntd_qubit] **Detector v2.0:** active reset with two thresholds (thr_g = -1.897e-4, thr_e = -1.455e-4, max_tries = 3, depletion 500 ns), so a shot takes about 4.5 µs instead of 36 µs (about 10x more shots/s). #measurement
  - 10 s test (12:06): about 10.8 k shots.
  - 10 min run (12:17): 130.8 M shots, P($|1\rangle$) = 0.814, 17 runs of $\ge$ 16 consecutive $|0\rangle$ (0.00023 expected by chance).
  - 30 min run (13:17): **398.7 M shots**, 49.8 MB saved.
- [ntd_qubit] Window method (250 shots, 1.12 ms): **14 events** in the 10 min run vs 0.05 expected.
  - Deep events (fraction of $|1\rangle$ 0.12-0.34, depth -19 to -28 $\sigma$, 4-6 ms): 21.2 s, 168.5 s, 169.0 s, 239.6 s, 332.6 s, 352.1 s, 473.1 s, 478.4 s, 509.2 s.
  - Shallow events (fraction of $|1\rangle$ about 0.67, depth about -6 $\sigma$, about 1.2 ms): 193.6 s, 206.6 s, 228.2 s, 320.7 s, 543.0 s.
- [ntd_qubit] Analysed the 1 h run and the tau scan (`data_analysis`, `tau_sweep_analysis`).
- [ntd_qubit] Single-shot readout notes in LaTeX: `doc/notes/probability_readout/probability_readout.tex` ("Single-shot readout for particle detection": readout model, optimal waiting time, chain of $|0\rangle$; figures made on 29/10). #doc
- [QM] T1 series (run 152, 1501 repetitions) finished early in the morning.

**ToDo**
- [ntd_qubit] Decide if the shallow (-6 $\sigma$) events are real or a statistical tail. #research

## 29/10/2026 - thursday
**Done**
- [QM] Created `postprocess/iq_blobs.py` (IQ-blob fidelity, threshold and rotation analysis) and the notebooks `09.2_active_reset` and `09.3_IQ_blobs_active_reset`. Extended `qm_save.py` with block-streamed runs (`block_stream_run`) and `save_scan_extra`, to store the active-reset data (tries, pulses, herald, time per shot) in the database. Also created `tau_sweep_analysis`. #feature
- [ntd_qubit] Readout duration scan redone, then IQ blobs (run 146): **fidelity 92.7 %**, separation/width 2.92. Updated `rotation_angle = 4.81982 rad` and `ge_threshold = -1.45e-4 V`. #measurement
- Active reset (`09.2`, runs 130-136), four strategies compared: #measurement

  | method | reset time | mean measurements |
  |---|---|---|
  | thermalization | 8.73 µs | 0 |
  | fast | 0.36 µs | 1.00 |
  | one threshold | 0.70 $\pm$ 0.13 µs | 1.87 |
  | two thresholds | 0.71 $\pm$ 0.12 µs | 1.90 |

  Two-threshold reset gives about 93.6 % fidelity.
- IQ blobs with active reset (`09.3`, runs 137-150): F = 93.0 % (thermalization), 90.5 % (fixed 2 measurements), 93.0 % (one threshold), **93.1 % (two thresholds)**. Separation about 3.0 $\sigma$.
- **T1** (22:47, run 151) and a 1501-repetition series (run 152): mean **3.723 µs**, std 0.248 µs, SEM 0.006 µs, median 3.714 µs. Scatter / fit error = 1.5. Config `T1` set to 3782 ns.

**Errors**
- Readout-duration scan (`10.1`, run 128) reports a fidelity of only 55.77 % (g 95.6 %, e 16.0 %), identical at 1920 ns and 2000 ns. It looks like the qubit was not excited or the analysis saturates, while the IQ blobs of the same day give 92.7 %. To check. #bug
- The T1 run used `Data/qm_config.json` (qubit IF 203.35 MHz, x180 40 ns at 103.7 mV), not the calibrated `qm_config_drag.json` (IF 214.613 MHz, 24 ns). The T1 is still reasonable, but the two configs should be unified.

**ToDo**
- Merge `qm_config.json` and `qm_config_drag.json` into one calibrated config.

## 28/10/2026 - wednesday
**Done**
- [ntd_qubit] Tau scan finished at 08:54, with all 30 runs complete (about 49 M shots each). P($|1\rangle$) falls from 0.880 ($\tau$ = 52 ns) to about 0.70 ($\tau \ge$ 640 ns). The number of consecutive zeros needed to count as an event grows from 10 to 18. #measurement
- [doc] Scholarship application: CTT certificate and its legalization. #personal

## 27/10/2026 - tuesday
**Done**
- [ntd_qubit] 1 h run (13:38 to 14:39): $\tau$ = 100 ns, 99.7 M shots, P($|1\rangle$) = 0.860. 7 runs of $\ge$ 11 $|0\rangle$ (probability of at least one by chance 3.4 %). The longest was 15 shots (about 540 µs), at 730 s. #measurement
- [ntd_qubit] Launched `T1_tau_scan`: 30 runs of 30 min each ($\tau$ from 52 to 1000 ns), 15 h in total, starting at 17:53. #measurement

## 26/10/2026 - monday
**Done**
- [ntd_qubit] Power Rabi with the DRAG pulse: warning "pi amplitude beyond the swept range (0.1037 > 0.095)", then updated **x180_amp = 91.314 mV for a 24 ns DRAG pulse**. #measurement
- DRAG calibration, two methods:
  - Classic (`17.1`, runs 103-104): `drag_coef = 2.567`.
  - Google-style (`17.2`, runs 105-124): centre of the valley at **-3.043** (second scan -2.85).
- AC-Stark calibration (`18.1`, runs 110-125): **ac_stark_detuning = +1.1876 MHz**.
- IQ blobs (runs 123 and 127) with the new pulse. Saved the calibrated config as `Data/qm_config_drag.json`.
- [QM] Created `postprocess/drag.py` (DRAG-valley analysis) and the notebooks `17.1_DRAG_calibration`, `17.2_DRAG_calibration_google`, `18.1_AC_Stark_calibration` and the first `T1_detection`. #feature
- **Particle detection started** ([ntd_qubit]). The idea is to play $\pi$, wait $\tau$, read out, thousands of times per second, and look for stretches in which the qubit reads $|0\rangle$ instead of $|1\rangle$. #measurement
  - v1.0 (21:58): first test saved 0 words (`n_words_done = 0`). Second test (21:59): 270 096 shots in 12.7 s.
  - v1.1 (22:11): 10 min, $\tau$ = 300 ns, 35 µs thermalization, 16.5 M shots at 27 530 shots/s, P($|1\rangle$) = 0.829. The OPX state and the PC threshold agree on 100 % of the shots. Runs of $\ge$ 11 $|0\rangle$ in a row: 3 found vs 0.05 expected.
  - Data format: states packed 8 per byte, optional I/Q and per-shot time stamps, `meta.json` and `qm_config.json` next to each run.

**Errors**
- The 21:58 test saved nothing (`n_words_done = 0` after 2.5 s). The next run worked and also had `save_shot_times` on. Cause not recorded.
- DRAG scan: "valley reaches the edge of the scan" in both Google-style runs, so the minimum may not be well bracketed.

## 24/10/2026 - saturday
**Done**
- [ntd_qubit] Long Ramsey chevron (run 100, 5000 averages, about 300 000 points). #measurement

## 23/10/2026 - friday
**Done**
- Power Rabi (runs 90-92, 98) and amplitude Rabi chevron (93-94). #measurement
- **Ramsey chevron (runs 95-97): qubit offset +19.22 MHz from the configured IF, so the new IF is 214.613 MHz (f01 = 6.739613 GHz).** On the second pass the offset was -0.036 MHz, so it is converged. Slope of the V 1.000, rms 0.012 MHz.
- Ramsey with 1 MHz detuning (run 99): **T2\* = 1710 $\pm$ 51 ns**.
- [QM] Created `postprocess/ramsey.py` and `qubit_ops.py` (746 lines; Rabi, T1, chevron and Ramsey analysis), and the notebooks `07.1_time_rabi`, `13.1_ramsey_T2star` and `14.1_echo_T2`. Started the echo notebook, no result stored yet. #feature

## 22/10/2026 - thursday
**Done**
- First IQ blobs (runs 70-76, 83, 87-89; 60 000 shots per state). More Rabi chevrons (time and amplitude, runs 77-80) and time Rabi (81-82). #measurement
- Readout optimisation, amplitude sweep: **best 3.0 mV, fidelity 93.06 % (g 96.9 %, e 89.2 %)**.
- [cavity_pkg] `cavity3d` is now a standalone package: `cavity3d` imports, `pyproject.toml`, README, geometry tests. `cavity.py` split into cavity, rendering and CAD export. Tracked as a submodule of this repo. Notebook `simulation_class.ipynb` updated. #feature

## 21/10/2026 - wednesday
**Done**
- [QM] New `postprocess/qubit_spec.py` (line detection in qubit spectroscopy). `qm_save.py` recreated with the other measurement types (scans, repeated scans) together with `08.1_T1`. #feature
- Qubit spectroscopy vs amplitude with line detection (>8 $\sigma$). **Qubit frequency 6.7385 GHz (IF 213.5 MHz).** #measurement
- Time Rabi (runs 58-64, up to 10 000 averages):
  - $\pi$ pulse 19.0 ns at 50.92 mV, Rabi frequency 26.2 MHz.
  - $\pi$ pulse 24.9 ns at 40 mV, Rabi frequency 21.8 MHz.
- First T1 (runs 65-67, $\pi$ of 20 ns at 40 mV) and a 101-repetition T1 series. Rabi chevron in time (runs 68-69).

**Errors**
- The time-Rabi trace shows two frequencies with a difference of 1.255 MHz (beat period 797 ns), so the qubit was probably detuned or the sweep too coarse (step 4 ns). Not confirmed.

**ToDo**
- Recentre the qubit frequency (done on 23/10).

## 20/10/2026 - tuesday
**Done**
- [ntd_qubit] Finished the TWPA optimisation (runs 24, 31, 32). #measurement
  - Best pump point: **f = 6.48405 GHz, P = 0.917 dBm, gain 13.97 dB**.
  - SNR improvement 13.16 dB (raw best point); smoothed best 12.57 dB at 6.484 GHz, 0.91 dBm.
  - Pump-off baseline: SNR = 1.60 over 1000 shots.
- Resonator spectroscopy with the TWPA on: peak +13.73 dB, noise +0.81 dB, **SNR 44.9 to 198.6 (+12.9 dB)**.
- ToF repeated (runs 35-43). Signal found at 15:33 and 15:42 at samples 336 and 325. `time_of_flight` is 348 ns in the config.
- Punchout rerun with the TWPA (run 47), first qubit spectroscopy (run 48, -2.4 to 397.6 MHz IF), qubit spectroscopy vs amplitude overnight (runs 49 and 50, up to 252 601 points; mixer re-calibration in between).
- [QM] Revised `qm_config_model.py` and `qm_log.py` and extended `twpa.py`. #feature

**Errors**
- Many TWPA-sweep tracebacks in the morning (runs 25, 26, 28, 29, 30).
- Seven consecutive ToF runs (13:05-13:28) with "No sample above 5 sigma". They were solved by the 15:33 re-run; cause not recorded.
- [leiden] 12:20: the pulse tube was turned off because of an error during the chiller installation. 14:45: the mixture was condensed again.

## 19/10/2026 - monday
**Done**
- [ntd_qubit] Resonator spectroscopy (runs 4-16): wide first (0-1000 MHz, up to 90 001 points), then narrowed to IF 40-100 MHz. Resonance found at 7.8746 GHz (run 10, LO 7.6 GHz, IF 65.5 MHz) in the wide scans. #measurement
- Punchout (runs 17-18, resonator vs amplitude 1-5 mV and 1-10 mV, 5000 averages).
- First TWPA baseline (pump off) and first pump sweeps (frequency x power). Run 24 ran overnight, 16:55 to 03:16.
- [QM] Busiest day for analysis code (files rewritten or created today; the config model, `qm_save.py` and `resonator_spec.py` already existed from 05/10): #feature
  - `qm_config_model.py` (390 lines): all physical parameters as dataclasses (network, qubit, resonator, TWPA); `QMConfig.build()` regenerates the full QUA config; edit by dotted path; `to_json()` / `from_json()`; `QMConfigInstrument` exposes it to QCoDeS so the config lands in the snapshot of every dataset; `apply_pump` for the TWPA.
  - `postprocess/resonator_spec.py`, `probst_circle_fit.py` (circle fit of the resonator after S. Probst, arXiv:1410.3365, about 2400 lines), `resonator_fit.py`, `twpa.py` (baseline and sweep analysis).
  - Test saves of `twpa_sweep`, `qubit_spec`, `time_rabi`, `power_rabi`, `t1`, `chevron_time` and `chevron_amp` in a scratch database before using them on real data.

**Errors**
- TWPA sweeps crashed with tracebacks at 15:36 (run 20) and 16:01 (run 22), plus `FailedToAddJobToQueue` at 15:18 (pump off).

## 18/10/2026 - sunday
**Done**
- [cavity_pkg] Notebook `gmsh_examples/pillbox.ipynb` (pillbox cavity). #learn

## 16/10/2026 - friday
**Done**
- [ntd_qubit] Time-of-flight calibration (`01.1_tof_calib`, runs 1-3, 10 000 averages). Run 3 gave a clear signal, onset at sample 320 (the config still said 24 ns). Acquisitions take about 41 s. #measurement
- [QM] **First use of the driver on the hardware:** the log starts at 16:10 and run 1 went into the QCoDeS database through `qm_save` at 16:11, with the QM config in the run snapshot.
- [cavity_pkg] `cavity3d`: mill the pocket (rectangular cavity with corner radii), preview of a design before meshing, cavity sizes written on the picture, documented what length and depth mean in the ports. #feature

**Errors**
- 16:11 and 16:30: "No sample above 5 sigma" (threshold about 1.2e-4 V).
- 16:24: `FailedToAddJobToQueueException`, job failed to execute (0.13 s).
- [ntd_qubit] Yebes 1: the amplification doesn't depend on the gate voltage, and the gate voltage changes abruptly. If the setup doesn't work, we will change it for Leiden's amplifier. #bug

## 15/10/2026 - thursday
**Done**
- [doc] Created the eLabFTW entry "NTD - QUBIT Characterization" (device, lines, TWPA, electronics, measurements), plus the resources TWPA, Yebes 1, Elsa's cavity and Bluefors. Still to fill in. #doc
- [ntd_qubit] Started the resonator-spectroscopy notebook (`02_res_spec`), the first one to import the `qm_driver` package.
- [ntd] I wrote `src/drivers/battery_sensor/battery_sensor.py`. It checks every 15 s if the fridge PC is plugged in and sends a Discord / Gmail alert if the power goes off (the PC runs on battery). #feature

## 14/10/2026 - wednesday
**Done**
- [ntd_qubit] Blue Fors cooldown with the NTD + Ari's qubit in Elsa's cavity (3 washers on the readout, expected cavity f0 = 7.868 GHz); base temperature < 19 mK. Operators: Ariadna and Maximiliano.

## 08/10/2026 - thursday
**Done**
- [cavity_pkg] First version of the 3D cavity code: design and simulate 3D cavities with Palace or COMSOL, and export the metal part for CAD, not only the vacuum. (It lived in the toolkit until 22/10.) #feature


## 07/10/2026 - tuesday
**Done**
- Group meeting. #meeting

**In Progess**
- Pol is changing the setup to measure NTD + Transmon because DC lines are disconnected and a Hebbes amplification is broken. He change it and connect the other Hebbes amplification to 4K. 


## 06/10/2026 - tuesday
**Done**
- Read paper for group meeting tomorrow. #meeting
- Make the presentation. #meeting

## 05/10/2026 - monday
**Done**
- I wrote a class to store the configuration of the QM driver in a .json file. Also, A wrapper to storage it in a .db using `qcodes` library. 
- The library also allows to storage result for: 
  - TOF calibration
  - Resonator spectroscopy
  - Punchout

- I printed the plot for 1st NTD particle detection measurement.
- Start reading the paper "Parametric two-qubit gates via Landau-Zener interference" (arXiv:2609.15604v2). #meeting
- [QM] Built the first version of the `qm_driver` QCoDeS wrapper in one session (11:41-12:25), without hardware (tested with synthetic data): #feature
  - Config as dataclasses (`QMConfig`: network, qubit, resonator) whose `build()` reproduces the original QUA config dict; edit by dotted path, `copy`, `diff`, JSON save and load.
  - `QMConfigInstrument`: every numeric parameter becomes a QCoDeS parameter, and the full config plus the generated QUA dict go into the station snapshot of every run.
  - `qm_save.py` (raw I/Q stored as numeric rows; IF stored instead of the absolute frequency), post-processing (`tof.py`, `punchout.py`, `resonator_spec.py`), `run_info.py` (`print_run_config`, `diff_runs`, `list_runs`), logging (`qm_log.py`, rotating file), and the package `qm-qcodes-driver` v0.1.0 (`pyproject.toml`, editable install).
  - Notebooks `01.1_tof_calib`, `02.1_res_spec`, `03.1_punchout` rewritten on top of the wrapper.

**ToDo**
- Understand how LZ transitions works and how they used it to implement a two-qubit gate. #learn


## 02/10/2026 - friday
**Done**
- [QM] I wrote `src/drivers/QM/qm_driver_ideas.md` with the errors/issues I detected using QM (TOF calibration, resonator spectroscopy, config file imports) and ideas to fix them. #doc
- I performed measurements in Blue Fors fridge for the NRD+Qubit experiment. Pol told me to focused on this experiment for octuber because Ari will be in France.
- Meeting with Pol at 10 am.
- [QM] First plain-QM notebooks, before any driver: `01_tof_calib` (ToF with the R&S source and a `detect_tof` function), `02_res_spec` (peak finding and phase correction), `03_punchout` (bifurcation and punch-out analysis). 

## 01/10/2026 - thursday
**Done**
- [leiden] T3 = 15.88 mK. 11:00: added 4He (P6 = 129, P7 = 4). #measurement
- [rfsoc] Measure TOF of the setup using the `TOF_calibration` program.
- [rfsoc] I measured the same resonance as the readout did at $f = 7.331484$ GHz.

**Errors**
- [rfsoc] Qubit spectroscopy has a bug. If we add a odd numbers of attenuator, the resonance is a peak. Instead, if we add a even number of attenuators, the resonance is a dip. I need to understand why this happens. Also doesn't matter the attenuation value. For that reason, I added a 1 dB attenuator to the DAC's output. #bug
- [rfsoc] The measurement of punchot is working, but the system doesn't detect the punchout. May be the power is too low

## 30/09/2026 - wednesday
**Done**
- [leiden] P6 = 169, P7 = 4, T3 = 15.98 mK. Added 4He (P6 = 148), still heater 16 mA. #measurement

**Errors**
- [leiden] The pulse tube ("pingüi") stopped during the night. I turned it on again at 9:49.

## 29/09/2026 - tuesday
**Done**
- Setting up Leiden setup to measure transmon qubit (diferent from the one we used to measure NTD).
- [leiden] 4He calibration: 9:45 T3 = 15.86 mK, injected 4He (P6 227 -> 200). 13:34 still heater 20 mA, T3 = 16.07 mK. 15:20 added 4He (P6 = 169), still heater 10 -> 16 mA. #measurement
- [rfsoc] Driver: finished qubit spectroscopy, added two-tone spectroscopy (vs drive power and vs any parameter), T1, and a readout SNR measured from the core of each blob. Qubits now remember their readout resonator. #feature
- [rfsoc] OLED display messages in the punchout, TOF and resonator spectroscopy programs. #feature
- group meeting. 

## 28/09/2026 - monday
**Done**
- [rfsoc] Tracked the RFSoC 4x2 driver as a submodule of this repo. #feature
- [rfsoc] Driver: rfsoc4x2 config layer over qickodes, resonator spectroscopy and punchout, run-time estimates, Rabi and chevron, single-shot readout (IQ to probability), save/load of setups and calibrations, README for the new API. #feature
- [doc] Scholarship application: added the Spanish grades equivalence. #personal
- [leiden] Over the weekend the fridge room reached ~30 °C, so Ps went over 1150 mbar and the fridge turned on the S6 pump automatically. 10:14 T3 = 17.74 mK (P6 = 227, P7 = 4). 13:00 I turned on the "pingüino" to cool the room and refilled the traps. 15:00 I opened valve 7 and both traps, so I could switch off the S6 pump and keep a controlled pressure. 22:00 still heater to 18 mA, T3 went down. #measurement

**Errors**
- [leiden] ~16:00 the clean air line was switched off, the flow dropped to 0 and T3 rose to ~400 mK. I switched to the dirty air line and it works.
- [leiden] Valve 6 is blocked, so we use valve 7.

## 25/09/2026 - friday
**Done**
- [leiden] Auto mode on, valves 15-16 (trap) off. T3 = 16.75 mK (P6 = 267, P7 = 4). Added 4He in steps: P6 = 248 (10:45), 227 (~17:00). I kept the aux trap open to bring Ps down to ~1030 mbar. #measurement

**Errors**
- [leiden] The air conditioning fails and is reset every hour (Tamb = 27 °C). It keeps failing, so I kept both traps open.

## 23/09/2026 - wednesday
**Done**
- [leiden] 00:40 turned off the S6 pump, T3 = 19 mK. 11:00 T3 = 16.88 mK (P6 = 306, P7 = 4). 16:45 T3 = 16.8 mK. Injected 4He (P6 = 288), still heater 5 mA (8 mA is too much). 17:41 T3 = 17 mK, injected more 4He (P6 = 267). #measurement

## 22/09/2026 - tuesday
**Done**
- [leiden] Warm-up and re-condensation to calibrate 4He. Turned off pulse tube and turbo (S1, S2); recovered all the 3He (~19:50 to 23:30) and then the 4He. 14:45 everything at ~20 K. We used all the 3He and 4He, so P6 was below the minimum required in auto mode (P6 low = 125, high = 1230; P7 low = 5, high = 1300). #measurement
- [leiden] 16:00 started manual condensation of 3He (we want to calibrate the 4He). 17:03 P6 = 1230, P7 = 4, T3 = 550 mK. Then I started condensing 4He until P6 = 401 (T3 = 452 mK), and added more until P6 = 300 (18:23). The fridge was too hot, so I activated normal circulation in auto mode with P6 low = 300 and P7 low = 4. #measurement

## 21/09/2026 - monday
**Done**
- [leiden] Run #9: transmon in Al box. The switch was off, I turned it on at ~9:00. The automatic condensation script didn't condense the 4He (T3 ~ 3.6 K), so we switched off the switch (Leiden's interface) and condensed manually: 4He at ~15:00 (T3 ~ 800 mK), 3He at ~15:30 (T3 ~ 700 mK). Opened valve 12 to finish draining 3He and then 4He (T3 ~ 250 mK, P6 = 10, P7 = 7). ~17:00 turned off S6, turned on S1 and S2 (normal circulation), then activated the circulation script in auto mode. #measurement

## 14/09/2026 to 17/09/2026
**Done**
- [cylinder_cavity] Cavity with coax ports in `gmsh_examples/coax_ports` (S21 vs eigenmode check), cylindrical cavity test, and `simulation_class` notebook to wrap the gmsh + pypalace workflow. #learn
- [doc] Scholarship application (Ramon Areces): gathered certificates (CAA, ranking, subjects approved, degree/grades equivalence). #personal
- [doc] TIE paperwork. #onboarding

## 10/09/2026 to 11/09/2026
- Nothing recorded.

## 09/09/2026 - wednesday
**Done**
- [cylinder_cavity] I return simulations abou cylindrical cavity but using `gmsh` and `pypalace` Python libraries to control the simulation. The notebook is in `gmsh_examples` folder. #learn



## 08/09/2026 - tuesday

**Done**
- [SQDMetal] I added documentation to the `circTransmon_sim_functions.ipynb` notebook about the magnetostatic solver in Palace. Also, I added the explanation of all the simulation types and the equations used in the notebook. #doc
- [SQDMetal] I wrote a notebook `circTransmon_sim_sqdmetal.ipynb` to simulate the same transmon but using SQDMetal functions, I men not using my wrappers. I also add documentation to the notebook. #doc
- Paul's mock test for the master Thesis Presentation. #personal

**ToDo**
- I need to talk with guille about the Master's thesis project to Simone. I was thinking in design a transmon qubit (we don't have the plassys to fabricate one, but Pol said that qubits will be made in another lab) made in alimunium to test the double cavity design. I made the cavity, but we need to make the setup and characterize the qubit and cavity. I need to talk with Pol and Guille about this. #personal


## 07/09/2026 - monday
**Done**
- Elba's mock test for the master Thesis Presentation. #personal
- [NTD] I ran more test. The NTD works prefectly, but is still the noise in the baseline. We turn off the pulse but the noise is still present. #bug
- [doc] I rebuilt the CV (LaTeX) for the scholarship application. #personal
- [doc] I read conditions to apply for Ramon Areces scholarship. #personal
- [SQDMetal] I organized the circTransmon jupyer notebook to keep clear simulation types and results. #doc

**Errors**
- [SQDMetal] I don't understand how to set the boundary conditions and how to set the current sources in palace. I need to understand how magnetostatic solver works in palace. #learn
- [NTD] Something in the qubit setup doesn't work. We think there is the amplifier because Ari hasn't seen enough signal.

**ToDo**
- [SQDMetal] I need to understand how magnetostatic solver works in palace. I need to understand how to set the boundary conditions and how to set the current sources. #learn



## 04/09/2026 - friday

**Done**
- [SQDMetal] I added `check_solver_convergence()` to `_common.py` and made the runners call it right after `sim.run()`. Palace only WARNS when a linear solve runs out of iterations: it still exits 0 and still writes `terminal-M.csv`, `domain-E.csv`, ... filled with whatever the stalled Krylov iterate happened to be. Nothing downstream notices, so the numbers look perfectly plausible while being meaningless. Strict by default, and it reports the residual of every failed solve. #fix
- [SQDMetal] I raised `solver_maxits` from 200 to 5000 in `InductanceSimOptions`. AMS on thin PEC sheets with a floating island converges SLOWLY, and 200 is nowhere near enough - it just hands back a stalled iterate. #fix
- [SQDMetal] `run_inductance_sim()` now returns the WHOLE magnetostatic result - the inductance matrix in henries, the terminal names in the matrix's own order, the currents Palace actually imposed, the surface flux, the flux per amp and the output directory - instead of only the flux-per-amp reduction. The matrix was always there in `terminal-M.csv`; `mag_sim.run()` simply did not hand it back, so every caller had to go and read the file itself. #feature
- [SQDMetal] I wrote `circTransmon_sim_functions.ipynb`: the four simulation types run end to end on the circular transmon through my toolkit functions, each one preceded by the closed-form CPW numbers it should reproduce (conformal mapping, `L' = (mu0/4) K(k')/K(k)`, `C' = 4 eps0 eps_eff K(k)/K(k')`). Knowing what to expect BEFORE the run is the only defence against a stalled solve, because a stalled solve still writes a full output file.
- [SQDMetal] I wrote down how the DC mutual becomes the coupling of the MODE: `M_dc` assumes a uniform current, while the lambda/4 mode weights each bit of the coupler by its local current, so `M_mode = w_I * M_dc` with `w_I` the average of `cos(pi s / 2 l)` over the coupling stretch. The same geometry also couples capacitively, weighted by `sin(pi s / 2 l)` instead - which is why a coupler near the shorted end is inductive and one near the open end is capacitive.
- [doc] Certificates for the scholarship application. #personal
- [NTD] First measure of the NTD placed in the same place as the qubit using Elba's copper cavity. To measure it, Elia and me used python class I developed ([daq_driver]). We measure successfully the NTD, we can see the signal in the oscilloscope also.
- [doc] I found Ramon Areces scholarship application and I read the conditions. I think I can apply for it. #personal

**Errors**
- [NTD] There is a 5 second periodic noise in the baseline of the NTD signal. We need to understand what is the source of this noise. #bug
- [NTD] I tried to change sample rate frequency from 25 kHz to 25101 Hz, but the noise in the baseline of the NTD signal is still present. #bug

**ToDo**
- [SQDMetal] Make the magnetostatic run converge: check that every current-source terminal cuts a galvanically CLOSED loop, refine the mesh, and re-run now that `solver_maxits` is 5000.
- [NTD] Try to turn off the pulse tube to see if the noise in the baseline of the NTD signal is still present. If it is not present, we can conclude that the source of the noise is the pulse tube. If it is still present, we need to understand what is the source of this noise. #bug
- [NTD] We think the noise is a TTL clock. Someone said it to Elia. #bug


## 03/09/2026 - thursday

**Done**
- [SQDMetal] I built the full circular transmon in `make_circTransmon.ipynb`: a `CircTransmon` with a 120 um pad radius, a through-feedline between two driven launchpads, a third launchpad routed to the qubit's `charge_line` pin, and a lambda/4 `RouteMeander` readout resonator between a `ShortToGround` and the qubit's `claw_a` pin, sized for 7 GHz with `eff = (11.9+1)/2`. Saved to `circTransmon.json` with `save_design`, so the simulations load the design instead of re-running the builder.
- [SQDMetal] I added `adjust_design()`, which shrinks the chip to the real bounding box of the drawn circuit (plus a margin) before export. Otherwise the mesh and the compute are spent on empty substrate. #feature
- [palace] Eigenmode of the bare meander (only `meandro_1` + `stg1` kept in the sub-design): 6.820 GHz with a fixed mesh, 6.859 GHz with 3 AMR iterations, against a 7 GHz design target.
- [palace] S21 of the resonator coupled to the feedline: the dip sits at 6.688 GHz. The coarse sweep (1 GHz bandwidth, 1001 points) reports it as -2.61 dB with a 13 MHz "3 dB bandwidth", which is not the resonance - it is the frequency grid. Re-running over 3x that bandwidth with 4001 points gives -12.82 dB and 1.52 MHz. Same lesson as 28/07 from the other side: the sweep has to resolve the linewidth before any number read off it means anything.
- [palace] Capacitance of the resonator to the feedline: 5.62 fF. Capacitance matrix of the qubit alone: 97.2 fF to ground, 5.21 fF to the claw, 1.70 fF to the charge line.
- [SQDMetal] I renamed the two `PortOptions` to `EigenmodePortOptions` and `DrivenModalPortOptions`, and exported the whole sim API from `toolkit.tools.sim.__init__`. They were two different dataclasses sharing one name - importing both in one notebook meant one silently shadowed the other. #fix

**Errors**
- [palace] The resonator inductance run does NOT converge. Two linear solves stalled (relative residuals 2.5e+01 and 1.5e-01) at `MaxIts = 200`, and Palace wrote a complete `terminal-M.csv` anyway: 306 nH of self-inductance for a straight feedline that should be a couple of nH, and a mutual of 6.6 nH against a resonator self-inductance of 1.6 nH, i.e. a coupling `k ~ 0.3` for a side coupler. Every number in that file is meaningless, and nothing in the output says so. #bug

**ToDo**
- [SQDMetal] Catch this automatically instead of by reading `out.log` by hand.


## 02/09/2026 - wednesday

**Done**
- [palace] I ran the cylindrical cavity end to end BY HAND, outside SQDMetal: gmsh from the command line into a msh2 mesh, a Palace config written as JSON, Palace launched as a subprocess, and the results read back from `eig.csv`. This is the "try simulate it in Palace" task - worth doing once, because it is the layer SQDMetal hides, and the 3D storage cavity is not a planar design SQDMetal can build. #learn
- [palace] I then did the same through `pypalace` (`Config` / `Simulation` / `get_frequency_eigenmode`), with gmsh driven from its Python API instead of the CLI. That is the version worth keeping.
- [palace] I wrote `plot_paraview.py` and read the eigenmode fields back with pyvista: clip the volume, take `|E| = norm(E_real)`, and resample onto a regular grid to get a clean 2D map of the mode instead of a 3D render.
- [palace] Geometry check on the cavity: `H/R = 1.83 < 2.03`, which is what puts TM010 lowest. `target` in the eigenvalue search has to sit just BELOW the fundamental, or the solver converges onto the wrong end of the spectrum.

**Errors**
- [palace] The hand-written run produced an `eig.csv` with a header and no rows. The config was missing `L0` (the length unit, mm), and `n_modes` did not match the number of solutions saved. #bug
- [SQDMetal] A OneDrive folder rename (`OneDrive-Personal` -> `OneDrive-Personal 2`) broke the absolute path to the Palace binary in the notebooks. Now resolved relative to the notebook, with an assert on the binary BEFORE the run instead of a failure ten minutes in. #fix

**ToDo**
- [comsol_sim] Simulate the same cylindrical cavity in COMSOL and compare the eigenfrequency with Palace - this was the point of designing it.
- [palace] Learn to build the real 3D storage cavity in gmsh; this was a plain cylinder.


## 01/09/2026 - tuesday

**Done**
- [palace] I wrote `cavity.geo`: a parametric cylindrical cavity in gmsh (OpenCASCADE), with radius, height and mesh size declared through `DefineConstant` so a sweep is just a `-setnumber` on the command line, and with the physical volume ("vacuum") and surface ("wall") named so Palace can attach boundary conditions to them. This is the "design a simple cavity" task.

**Errors**
- 

**ToDo**
- [palace] Run it through Palace and check the eigenfrequency against the analytic TM010.


## 31/08/2026 - monday




## 28/08/2026 - friday

**Done**
- [biblio] Literature search on nitride-based transmons (NbN/AlN/NbN). Main line is NICT/Terai: 2011 on MgO (T1 ~0.5 us) -> 2021 on Si + TiN buffer (T1 = 16.3 us). The junction never changed, only the substrate. #learn
- [biblio] LinkedIn post from a conference (Michaela Eichinger) with NICT slides on the "Epimon" (all-nitride epitaxial transmon), unpublished:
  - Chip1Q4: T1 = 1.016 ms, f01 = 2.938 GHz, Q = 1.875e7.
  - Chip1Q2: T1 distribution over 40 h, mean 523 us with sigma = 4% of the mean. The Al reference on the same slide spreads ~20%.
  - The interesting number is the 4% stability, not the millisecond.

- [HMM] Add documentation to the HMM notebook, explaining the forward and backward algorithms. #doc

**ToDo**
- [biblio] Watch arXiv for the Epimon preprint (NICT: Terai, Kim). Keyword "Epimon".
- [biblio] Check the citation on the slide, "Appl. Phys. Express 10, 060102 (2026)" - volume 10 would be 2017, so the volume or the year is wrong.

## 27/08/2026 - thursday
**Done**
- [HMM] I performed `soft simulation`, it means using normal distribution to calculate probability of the readout. How I don't have the full IQ data, I did the following:

  - Assume that the threshold is located in the middle of the two centers of the Gaussian distribution, which are reported on supplementary material. 
  - Assume the probabilities $\mathcal{F}_{g\mathcal{G}}$ and $\mathcal{F}_{e\mathcal{E}}$ are calculated using $\Phi(\frac{threshold - \mu_g}{\sigma_g})$ and $\Phi(\frac{threshold - \mu_e}{\sigma_e})$, where $\Phi$ is the cumulative distribution function of the normal distribution, $\mu_g$ and $\mu_e$ are the centers of the Gaussian distribution for ground and excited state, respectively, and $\sigma_g$ and $\sigma_e$ are the standard deviations of the Gaussian distribution for ground and excited state, respectively. $\mu_g$, $\mu_e$ are reported on supplementary material and I calculated the threshold as the middle point between $\mu_g$ and $\mu_e$. So, I can calculate $\sigma_g$ and $\sigma_e$ using the reported values of $\mathcal{F}_{g\mathcal{G}}$ and $\mathcal{F}_{e\mathcal{E}}$ in the paper.
  - I define the Emission Matrix using normal distribution density function. In script `HMM_readout.ipynb` I define D(R) as: $$D(R) = \text{diag} \left[p_g(R), p_e(R), p_g(R), p_e(R)\right]$$ where $p_g(R)$ and $p_e(R)$ are the probability density function of the normal distribution for ground and excited state.
  - Use the same algorithm by using the Emission Matrix defined above instead of using the threshold to assign the measurement to ground or excited state.

- [HMM] I compare the results of the `soft simulation` with the results of the paper "Searching for Dark Matter with Superconducting Qubit", Akash V. Dixit et al. 2021. I obtained better discrimination of detection of photons.

## 26/08/2026 - wednesday
**Done**
- [HMM] I simulate the backward algorithm to estimate the number of photons in the cavity. I compare my results with the results of the paper "Searching for Dark Matter with Superconducting Qubit", Akash V. Dixit et al. 2021. I obtain the same result as the paper, so I can use my code to estimate the number of photons in the cavity using the backward algorithm. #learn

**TODO**:
- [HMM] They use a threshold to assign the measurement to ground or excited state, and then they use a constant probability of being ground and read ground ($\mathcal{F}_{g\mathcal{G}}$) or excited and read excited ($\mathcal{F}_{e\mathcal{E}}$). I think that measures near to the center point of the Gaussian distribution are more likely to be correct than measures near to the threshold. Ideally, I would like to fit a 2D Gaussian (or make a cumulant expansion) to the IQ data instead of assigning a threshold to each shot and use IQ data measurement as an input to the algorithm. However, I don't have the IQ data. 

## 25/08/2026 - tuesday
**Done**
- [HMM] I understand that we use a backward algorithm to estimate the number of photons in the cavity. It means, $X_i$ is the hidden state of the qubit and $\mathbf{R} = \{R_1, R_2, ..., R_n\}$ is the sequence of measurements. What I need to calculate is:

$$
P(\mathbf{R} | X_i) = P(R_1, R_2, ..., R_n | X_i)
$$

it means, the probability of the sequence of measurements given the hidden state of the qubit, not the probability of the hidden state given the sequence of measurements.

Yesterday I thought I need to calculate:

$$
P(X_i | \mathbf{R}) = P(X_i | R_1, R_2, ..., R_n)
$$

but forward algotithm calculates $X_f = \prod_{i=1}^{N} D(R_k) T D(R_0) X_0$$, so in each step I calculate the evolution of the hidden state, which add uncertainty in the hidden state, and then I calculate the probability of the measurement given the hidden state, which give me knowledge about the hidden state. So, it's a trade off between uncertainty and knowledge, and the final result is the probability of the sequence of measurements given the hidden state of the qubit. On the other hand, the backward algorithm, the state $X_0$ is fixed and I have the measurement vector. So the probability to obtain the sequence of measurements given the hidden state of the qubit is just the product, which reduce exponentially the uncertainty in the hidden state, and give me a better estimation of the number of photons in the cavity.

**ToDo**
- [HMM] Continue with *Detector characterization* section.


## 24/08/2026 - monday
**Done**
- [biblio] I read about Hidden Markov Processes. #learn
- [HMM] I made a notebook to simulate Ramsey interferometry and photon counting in a cavity. I tested forward algorithm and Viterbi algorithm to estimate the number of photons in the cavity. #learn

**Errors**
- [HMM] I didn't replicate the figure 2c of the paper "Searching for Dark Matter with Superconducting Qubit", Akash V. Dixit et al. 2021. I need to understand better how photons are counted.

**ToDo**
- [HMM] I need to understand better how photons are counted in the paper "Searching for Dark Matter with Superconducting Qubit", Akash V. Dixit et al. 2021. #learn

## 21/08/2026 - friday

**Done**
- [HMM] Notebook simulating Ramsey interferometry and photon counting in a cavity. Compare between RAW and numerical solution of Schrodinger equation. #learn
- [biblio] First read of Hidden Markov Processes. #learn

**Errors**
- OneDrive is still not fully synchronize.

## 20/08/2026 - thursday

**Done**
- Understand how Ramsey interferometry works. #learn
- Understand how to use Ramsey interferometry to count photons in a cavity. #learn
- I made maths for both, Ramsey interferometry and photon counting in a cavity. #learn
- Crush course about Quantum Machine uses. #learn

**Errors**
- Synchronization of OneDrive. I can't access to my files in OneDrive, I need to wait until fully download necessary files to my computer. #software

**ToDo**
- Make a notebook to simulate Ramsey interferometry and photon counting in a cavity. #learn
- Make a package from quantum system I made in my thesis to easily simulate quantum systems. #software
- [biblio] Read about punch out in readout of a cavity. Ari shows me a measurement of punch out in readout of a cavity, varying the power of the readout pulse and frequency, and I need to understand how it works. She said that we can detect if qubit is alive or dead using that. Read  David Lopez thesis. #learn
- [SQDMetal] Try to connect HFSS and Q3D icons from quantum Metal to palace or comsol to simulate. #feature

## 19/08/2026 - wednesday

**Done**
- Cite for TIE card. #onboarding

## 18/08/2026 - tuesday

**Done**
- [biblio] Read paper "Searching for Dark Matter with Superconducting Qubit", Akash V. Dixit et al. 2021. 

**Errors** 
- 

**ToDo**
- [biblio] Fully understand paper.

## 17/08/2026 - monday

**Done**
- [daq_driver] I tested sucessfully the DAQ driver using markers and define the first as a trigger.
- 

**Errors** 
- 

**ToDo**
- [daq_driver] Wait until measure cavity with transmon and NTD to test the DAQ driver in real conditions.



## 14/08/2026 - friday

**Done**
- [daq_driver] I added `ao.reset()`, so the thing that accumulates can be cleared. Roles accumulate because `ao.setup()` only touches the channels you name - which is the right default for outputs, and is also why a later `setup({"ao0": ...})` can return two channels and break an unpacking. `reset()` writes 0 V to every driven pin BEFORE switching it off, because 'off' does not mean 0 V: an untimed output holds its last value indefinitely, so switching a 5 V line off leaves 5 V on the screw.

**Errors**
- 

**ToDo**
- [daq_driver] Leave the driver alone and go and read about Quantum Machines.


## 13/08/2026 - thursday

**Done**
- [daq_driver] I added the MARKER counter: a second counter that records the scan index of every pulse on a PFI line. It is the same mechanism as the 1 pps - I pulled it out into `_stamper.py` and both inherit from it - pointed at a different wire. Point one at the rubidium and you get the ruler; point the other at the OPX and you get events, in the same units.
- [daq_driver] I put the trigger and the markers on ONE line. A PFI input fans out inside the board, so one wire can feed the start trigger and a counter at once: the pulse that starts the acquisition is also its first marker, and it lands at scan 0 - which is where the trigger is BY DEFINITION. So `marks[0] == 0` is the answer, not an artefact. One cable fewer.
- [daq_driver] Only two counters exist and it looked like three things wanted one. It is two: a start trigger is not timestamped, it DEFINES scan 0, so the timing engine handles it directly and it consumes no counter.
- [daq_driver] Markers are NOT filtered, unlike the 1 pps. There is no test a marker can fail - events are irregular, so every interval is plausible and any filter would be guessing. Repeats are kept and reported.
- [daq_driver] I added `daq.terminals()`, `daq.terminal_roles()` and the board pinout on the instrument, with the ground pin listed next to each terminal. PFI 8-15 each sit next to a D GND pin.
- [daq_driver] I moved the 1 pps to PFI 9 (screw terminal 83) and drive PFI 8 from ao1 everywhere. I dropped the AO trigger arrangement that cannot work.
- [daq_driver] I fixed a trigger near a second boundary shifting the time axis, and made `long_run` survive a trigger wait and record when the trigger actually fired.
- [daq_driver] I fixed the two artefacts on a triggered waveform. The SPIKE is a re-range: the whole AO task shares one output range, so changing a DC level while generating re-sizes it, the task is rebuilt, and the DAC code it was holding is reinterpreted in the new scale - a +1 V sample on +/-1.2 V becomes +5 V on +/-6 V. That is a real spike on a real output. `ao.v_range` pins the range so it cannot happen.
- [daq_driver] `ao_use_only_on_brd_mem` has to be set on ALL channels at once via `.all`, never one at a time in a loop. DAQmx requires it to hold the same value for every channel on the device (-200106), so the moment the loop has set it on the first of two the task is in a state the driver rejects - and it raises on the NEXT access, which is the loop's own iteration, so the traceback points at the iteration rather than at the assignment. Only bites with two or more AO channels, which is why a single-channel waveform never showed it.
- [daq_driver] I made `ao.setup()`'s return predictable and fixed the notebooks that relied on it.
- [daq_driver] I wrote `usb6289_tutorial.ipynb` - the driver explained, easiest thing first - annotated the working notebook in place keeping its cells and outputs, and added a marker section to both notebooks built around a 10-minute bench trial with three plots that check it.
- [daq_driver] I stopped `long_run` writing an empty final segment, added whole-run readers, and made `load_segment` say which segments DO exist when it cannot find one.

**Errors**
- [daq_driver] A marker sent before the AI task arms triggers nothing and STILL latches a 0 into the marker table - a mark with no acquisition behind it. Whatever emits the pulse has to be launched from `ai.set_on_armed()`.

**ToDo**
- [daq_driver] Clear the roles that accumulate across `ao.setup()` calls.


## 12/08/2026 - wednesday

**Done**
- [daq_driver] I added `livescope`: navigate a run's files while they are still being written.
- [daq_driver] I built `acquire()` on top of `acquire_chunks()`, so there is one streaming path instead of two, and kept the two things that made them separate.
- [daq_driver] I summarised the in-RAM live buffer by min/max per block instead of striding. Striding hides a dropout; min/max keeps the EXTREMES of each block, which is what "did the signal ever drop out?" actually asks.
- [daq_driver] I documented `live_decimate`, dropped the attribute nothing reads, fixed the deque length, and made the live plot actually redraw on the inline backend.
- [daq_driver] `clean_edges()` now runs by DEFAULT on read, and I added `edge_report()` to check the 1 pps table before trusting it.
- [daq_driver] I flipped `start_armed` to True by default and added a `long_run` notebook.
- [daq_driver] The OPX callback arms on the FIRST `long_run` task only - a DaqError restarts the acquisition, which builds a new task, which arms, which would otherwise call it again.

**Errors**
- [daq_driver] A duplicate first edge stopped the cleaning from happening at all - so the filtering silently did not run and the ppm came out enormous. Fixed.

**ToDo**
- [daq_driver] Mark WHEN things happen, not just how many samples elapsed. The 1 pps gives a ruler; it does not say where the interesting moments are.


## 11/08/2026 - tuesday

**Done**
- [daq_driver] I rewrote the USB-6289 driver as QCoDeS submodules with multichannel AI - the ToDo from yesterday. The rule for where a setting lives is "who does the hardware let decide it?": decided per pin -> on the channel (`ai0.v_max`, `ao0.dc`), decided once per task -> on the subsystem (`ai.rate`, `ao.freq`), because there is one ADC and one AO clock.
- [daq_driver] I fixed four defects found reviewing the v2 driver.
- [daq_driver] I retired the AI consumption ledger and added `daq.check()`, which validates the whole configuration and returns the problems WITHOUT touching hardware.
- [daq_driver] `long_run()` now writes one file per channel by default, and I added a runnable example.
- [daq_driver] The 1 pps counter now REJECTS values that are not whole atomic seconds. Every acquisition ends with one latched value that is not a second - when the AI task stops the sample clock stops and the count freezes - and a triggered one adds several at the start for the same reason. Left in they destroy the rate estimate: on a 60 s record a 16 ms straggler turned +14 ppm into +16,403 ppm. The raw table is kept for forensics and `edges.i64` is still written raw, so nothing is thrown away.
- [daq_driver] `long_run()` writes the 1 pps edges still queued when the run ends.

**Errors** 
- [daq_driver] The `long_run()` trouble from yesterday was structural - it is what the submodule rewrite was for.

**ToDo**
- [daq_driver] Be able to look at a long run while it is still being written.


## 10/08/2026 - monday

**Done**
- [daq_driver] I decide to use DAQ internal counter to measure how many samples are acquired in 1PPS from rubidium clock.
- [daq_driver] I tested the counter using the DAQ internal clock, it works fine. I can see the number of samples acquired in 1PPS.
- [daq_driver] I compared the timestamp of the 1PPS from rubidium clock and the timestamp from the DAQ internal clock. In a minute we have an error in order to 140 ppm.

**Errors** 
- [daq_driver] Function `long_run()` doesn't work well. This function is used to acquire data for a long time in a thread and store the data in the disk at the same time. 

**ToDo**
- [daq_driver] Split code in QCoDeS submodules to make it more readable and easy to maintain.


## 07/08/2026 - friday

**Done**
- [daq_driver] I testes v1 of the driver to measure a square wave in loopback using QCoDeS adapted driver. It works fine, I can see the square wave in the output. 

**Errors** 
- .

**ToDo**
- [daq_driver] I will figure out timestamp and syncronization of the measurements using QCoDeS adapted driver.


## 06/08/2026 - thrursday

**Done**
- [daq_driver] Measure square wave in loopback using measure and wave_out functions written in python
**Errors** 
- .

**ToDo**
- [daq_driver] I will adapt driver to QCoDeS package to use it in the lab.


## 05/08/2026 - wednesday

**Done**
- [daq_driver] I installed NI driver to connect with the DAQ card
**Errors** 
- .

**ToDo**
- [daq_driver] I will try to connect with the DAQ card using the NI driver.

## 04/08/2026 - tuesday

**Done**
- I read the documentation of Quantum Machine User https://docs.quantum-machines.co/latest/

**Errors** 
- .

**ToDo**
- I will try to run the example of Quantum Machine.

## 03/08/2026 - monday

**Done**
- LinkedIn post about end of "licenciatura". #personal
- Paid to lawyer Luciano for farm lease. #personal
- Sent email to fly refund. #personal
- I chose a work computer, I will use the one from the lab. #personal
- I filled in factorial the schedule of the last week. #doc
- I sent an email to give another drive license document. #personal

**Errors** 
- .

**ToDo**
- 

## 31/07/2026 - friday

**Done**
- [comsol_sim] Run simulation of S21 in PIC

**Errors** 
- .

**ToDo**
- .

## 30/07/2026 - thursday

**Done**
- Meeting with Pol. #meeting
- [comsol_sim] I tested COMSOL with a simple resonator.
- [palace] I tested palace with a SQDMetal design in resonator to obtain S21. It works fine, I can see the resonance in S21, also with 2001 point in a bw = 10 MHz centerer in the resonance. For that, I used order 1, because order 2 doesn't work well with the resonance.
- [SQDMetal] I added 4 funtion to easily run simulations using Palace. #feature

**Errors** 
- [comsol_sim] We can't be more than one connected to COMSOL at the same time because it uses a license. 

**ToDo**
- [comsol_sim] Test COMSOL with a SQDMetal design in resonator to obtain S21.
- [palace] Compare AdapatativeTol with brute force in S21 simulation.
- [palace] [comsol_sim] Compare COMSOL and palace results in S21 simulation.
- [SQDMetal] Test the new functions to run simulations using Palace.


<!-- ------------------------------------------------------------------ -->
## 29/07/2026 - wednesday

**Done**
- Add save and load functionality to SQDMetal to save and load designs, without the need to run the whole notebook or export to GDS. #fix
- [palace] Tested palace with resonator using bw = 1GHz and 501 points, it works fine. I can see the resonance in S21.
- Group meeting with Biel, we discussed how rfsoc works. #meeting
- I made functions in toolkit/sim to easily run eigenmode, dirvenmodal, capacitance and inductance simulations. #feature

**Errors** 
- [palace] Problems using order 2 un drivenmodal simulation: doesn't detect the resonance. 

**ToDo**
- [palace] Compare between solver's order.a
- [palace] Compare AdaptiveTool.
- [palace] Compare number of points in the frequency sweep.


## 28/07/2026 - tuesday

**Done**
- get medical assist card. #onboarding
- [rfsoc] Biel is making the presentation for Wednesday meeting.
- [palace] Tested the SQDMetal example with lambda/2 resonator for s21 (drivenmodal).

**Errors**
- [palace] In CircTransmon, when I try to runs21 only betwwen the resonator and the line, I can't see the resonance.
- [palace] in S21 dirvenmodal, `AdaptativeTol' doesn't work well if the resonance is very sharp. 


**ToDo**
- [palace] perform s21 simulation un resonator using drivenmodal avoiding `AdaptativeTol'`, it means, using brute force.
- [palace] Once fixed it, fix the problem with CircTransmon.


## 27/07/2026 - monday

**Done**
- [doc] I filled in factorial the schedule of the last week.
- [rfsoc] Biel is analyzing the data from the last experiment. We have relation between DAC output and the measured power in dBm, we need to add a relation between DAC units and ADC units.
- [palace] I tested the SQDMetal example with circTransmon for:
  - capacitance matrix
  - S21 (drivenmodal)
- [comsol_sim] First test running COMSOL from SQDMetal successfully.
- [rfsoc] Biel performed interpol2d to get the relation between DAC units to dBm depending the gain and the frequency. Also connect it with the ADC units. Now we have a relation between DAC units and ADC units.
- [doc] I sent an email to the Barcelona Welcome desk to get an appointment for TIE card. #onboarding

**Errors**
- [palace] S21 in drivenmodal is not working, I can't inject the drive in the right way. I need to check the documentation.
- [comsol_sim] Using COMSOL on my designs is not working, I need to check the documentation.
- [doc] I couldn't get an appoinment to TIE card.


**ToDo**
- [comsol_sim] Explore how it works
- [comsol_sim] Try on my designs and compare with palace results.
- [palace] fix problem with S21 in drivenmodal.
- [rfsoc] Measure full output from frequency analyzer to get a detailed relation between DAC units and dBm, also the bandwidth of the signal that we can inject.
- [doc] Check email response from Barcelona Welcome desk or call them to get an appointment for TIE card.