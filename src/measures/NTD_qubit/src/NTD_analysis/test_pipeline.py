"""End-to-end check of `optimum_filter build` and `apply` on a synthetic DAQ run (white noise + pulses of known
amplitude, 2 run folders of one 2-minute file each, merged into one recording). Run from this folder:  python test_pipeline.py   (about a minute; plain asserts)."""
import json
import tempfile
from pathlib import Path

import numpy as np

from optimum_filter import load_results
from optimum_filter.__main__ import main

RATE, SIGMA, VPC = 25000.0, 20.0, 1.6e-5                  # S/s, noise [codes], V/code


def pulse(n: int) -> np.ndarray:
    t = np.arange(n) / RATE
    p = np.exp(-t / 0.004) - np.exp(-t / 0.0004) + 0.05 * np.exp(-t / 0.03)
    return p / p.max()


def fake_run(folder: Path, seconds: float = 120, files: int = 1, seed: int = 3) -> dict:
    """A DAQ long-run folder as the USB-6289 driver writes it: manifest.jsonl + uint32 offset-binary codes."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True)
    n, shape = int(seconds * RATE), pulse(int(0.2 * RATE))
    lines = [dict(event="start", channels=["ai9"], nominal_rate=RATE, datatype="uint32",
                  scaling=dict(ai9=dict(v_min_actual=-2.0, v_max_actual=2.0, bits=18,
                                        scaling_coeff=[0.0, VPC, 0.0, 0.0])))]
    truth = {}
    for i in range(files):
        x = rng.normal(0, SIGMA, n)
        starts = np.arange(int(1 * RATE), n - int(1 * RATE), int(1.7 * RATE))
        amps = rng.uniform(600, 4000, len(starts))
        for s, a in zip(starts, amps):
            x[s:s + len(shape)] += a * shape
        name = f"seg_{i:05d}_ai9_20261222T00000{i}Z.u32"
        (2 ** 17 + x).round().astype("<u4").tofile(folder / name)
        lines.append(dict(file=name, channel="ai9", index=i, start_sample=i * n, n=n, nominal_rate=RATE))
        truth[i] = amps
    (folder / "manifest.jsonl").write_text("".join(json.dumps(d) + "\n" for d in lines))
    return truth


if __name__ == "__main__":                                # the pulse fits run in processes, which re-import this
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        a, b = fake_run(tmp / "run_a"), fake_run(tmp / "run_b", seed=4)
        truth = {0: a[0], 1: b[0]}                        # the two folders merged: segment 0 from run_a, 1 from run_b
        cfg = tmp / "config.json"
        cfg.write_text("""{
          "recording": {"daq_run": ["run_a", "run_b"], "channel": "ai9", "name": "synthetic"},   // relative to this file
          "analysis": {"segments": "all", "window_ms": 328, "k": 8, "min_snr": 20, "n_best": 10, "n_workers": 4,},
          "build_dir": "out/filter", "apply_dir": "out/apply",
        }""")
        main(["build", str(cfg)])
        filt = tmp / "out/filter/filter.npz"
        assert filt.exists() and (tmp / "out/filter/build.log").stat().st_size > 0
        assert len(list((tmp / "out/filter").glob("*.png"))) >= 9, "build figures missing"
        assert "Resolution, measured on noise" in (tmp / "out/filter/report.md").read_text(), "report missing"
        main(["apply", str(filt), str(cfg)])
        assert (tmp / "out/apply/apply.log").exists() and len(list((tmp / "out/apply").glob("*.png"))) >= 5

        r = load_results(tmp / "out/apply/results.h5")
        assert r.meta["segments"] == [0, 1]
        for seg, ev in zip(r.meta["segments"], r.events_of):
            got = np.sort(ev.heights)                     # filter amplitude of every pre-trigger event [codes]
            want = np.sort(truth[seg])
            assert len(got) == len(want), f"segment {seg}: {len(got)} events, {len(want)} pulses"
            assert np.median(np.abs(got / want - 1)) < 0.01, f"segment {seg}: amplitudes off"
        sig = r.optimum_filter().sigma_measured
        assert 0 < sig < SIGMA * VPC, "resolution worse than the raw noise"
    print("pipeline check: all passed")
