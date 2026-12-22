"""SegmentWriter + postprocess round trip, no hardware: python test_longrun.py

Plays long_run's part by hand - rotation, one gap with the counters restarted
at the resume, 1 pps edges and markers in the scan numbering the restarted
counters produce - and checks that everything reads back: samples, times
across the gap, a run that never closed, and a run interrupted between
channels.
"""
import json
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _longrun import SegmentWriter            # noqa: E402
import postprocess as P                       # noqa: E402

R = 1000.0                 # scans per atomic second, exactly
CH = ["ai0", "ai1"]
CHUNK = 500
N0, N1 = 5500, 4700        # scans before and after the gap
LOST = 300                 # scans the board clocked but never delivered
PHASE = 0.3                # atomic seconds fall at PHASE + k after scan 0
WALL_ERROR = 0.3           # how wrong the wall clock is about the gap (< 0.5)
COEFF = [-0.000419, 4.006e-05, -2.96e-16, 4.78e-20]


def codes(start, n, k):
    return ((np.arange(start, start + n) * 7 + k * 100_000) % 262_144).astype("<u4")


def edges_between(t0, t1, t_of_scan0):
    """Scan indices of the atomic seconds in [t0, t1), on a clock whose scan 0
    is at time t_of_scan0."""
    k = np.arange(np.ceil(t0 - PHASE), np.ceil(t1 - PHASE))
    return np.floor((PHASE + k - t_of_scan0) * R).astype(np.int64)


def record(out, close=True, torn=False, n0=N0, lost=LOST, stop_wall=False,
           marks0=(1234, 4321)):
    """Write a run the way long_run does. Returns the true time of the
    resumed block's first scan.

    stop_wall=False: an old manifest, placed from last_wall, and the truth
    is built from last_wall too. stop_wall=True: the current driver, with
    stop_wall and the frozen count; the truth comes from when the old clock
    stopped, and last_wall is what an overflow leaves - scan n read only just
    before the stop, `lost` scans after it was clocked."""
    w = SegmentWriter(out, CH, R, rotate_scans=2000, verbose=False,
                      datatype="uint32")
    w.log({"event": "start", "channels": CH, "nominal_rate": R,
           "datatype": "uint32",
           "scaling": {c: {"v_min_actual": -5.0, "v_max_actual": 5.0,
                           "bits": 18, "scaling_coeff": COEFF} for c in CH},
           "wall": time.time()})
    n = 0
    for _ in range(n0 // CHUNK):
        n += w.write({c: codes(n, CHUNK, k) for k, c in enumerate(CH)}, n)
    # block 0: the counter's start latch (0), the real seconds up to where
    # the board stopped (past n), and the count frozen during the gap
    w.write_edges(np.concatenate([[0], edges_between(0, (n0 + lost) / R, 0),
                                  [n0 + lost] * 3]))
    w.write_marks(np.array(marks0))

    stopped = time.time() - 7.0
    last_wall = stopped - 0.05 if stop_wall else stopped
    w.log({"event": "gap", "sample": n, "wall": stopped, "last_wall": last_wall,
           "error": "simulated", **({"stop_wall": stopped} if stop_wall else {})})
    if stop_wall:
        w.log({"event": "frozen", "sample": n, "count": n0 + lost})
    w.rotate(n)
    w.resume(n, CHUNK)
    resume = json.loads((out / "manifest.jsonl").read_text().splitlines()[-1])
    if stop_wall:
        t_resume = (n0 + lost) / R + resume["wall"] - CHUNK / R - stopped + WALL_ERROR
    else:
        t_resume = n0 / R + resume["wall"] - CHUNK / R - last_wall + WALL_ERROR

    # block 1: restarted counters, base n, latch 0 again before the AI starts
    w.write_edges(n + np.concatenate(
        [[0], edges_between(t_resume, t_resume + N1 / R, t_resume)]))
    w.write_marks(n + np.array([100, 3000]))
    for _ in range(N1 // CHUNK):
        n += w.write({c: codes(n, CHUNK, k) for k, c in enumerate(CH)}, n)
    tail = N1 % CHUNK
    n += w.write({c: codes(n, tail, k) for k, c in enumerate(CH)}, n)
    if torn:   # interrupted between channels: ai0 one chunk ahead of ai1
        codes(n, CHUNK, 0).tofile(w.files["ai0"])
    if close:
        w.close()
    return t_resume


def true_time(x, t_resume, n0=N0):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x < n0, x / R, t_resume + (x - n0) / R)


def check_samples(out):
    m, _ = P.load_long_run(out)
    for k, c in enumerate(CH):
        idx, y = P.load_run(out, c, units="codes")
        assert len(y) == N0 + N1, (c, len(y))
        assert np.array_equal(idx, np.arange(N0 + N1))
        assert np.array_equal(y, codes(0, N0 + N1, k)), c
    _, v = P.load_run(out, "ai0")
    raw = codes(0, N0 + N1, 0).astype(np.float64) - (1 << 17)
    assert np.allclose(v, np.polynomial.polynomial.polyval(raw, COEFF), atol=1e-6)
    return m


with tempfile.TemporaryDirectory() as tmp:
    # ---- closed run: rotation, a gap, resume
    out = Path(tmp) / "closed"
    out.mkdir()
    t_resume = record(out)
    m = check_samples(out)
    _, edges = P.load_long_run(out)
    idx = np.arange(N0 + N1)
    t = P.times_from_edges(idx, edges, R, manifest=m)
    err = np.abs(t - true_time(idx, t_resume)).max()
    assert err < 1 / R, f"time axis off by {err * R:.2f} samples"
    marks, tm = P.marker_times(out)
    assert np.abs(tm - true_time(marks, t_resume)).max() < 1 / R

    # a run from before the resume line existed must refuse, not guess
    old = [e for e in m if e.get("event") != "resume"]
    try:
        P.times_from_edges(idx, edges, R, manifest=old)
        raise AssertionError("gap without resume was not refused")
    except ValueError:
        pass

    # ---- crash: close() never ran, the last segment has no manifest line
    out = Path(tmp) / "crash"
    out.mkdir()
    record(out, close=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_samples(out)
    assert any("no manifest line" in str(c.message) for c in caught)

    # ---- torn chunk: one channel file a chunk longer, then close()
    out = Path(tmp) / "torn"
    out.mkdir()
    record(out, torn=True)
    for e in P.segment_entries(check_samples(out)):
        assert (out / e["file"]).stat().st_size == e["n"] * 4, e["file"]

    # ---- a segment's second channel fails to close during a rotation: the
    # gap handler's rotate must not trip over the channel already closed
    out = Path(tmp) / "flaky"
    out.mkdir()
    w = SegmentWriter(out, CH, R, rotate_scans=1000, verbose=False,
                      datatype="uint32")
    n = w.write({c: codes(0, CHUNK, k) for k, c in enumerate(CH)}, 0)
    log, failed = w.log, []
    def flaky(rec):
        if rec.get("channel") == CH[1] and not failed:
            failed.append(1)
            raise OSError(5, "simulated I/O error")
        log(rec)
    w.log = flaky
    try:
        n += w.write({c: codes(n, CHUNK, k) for k, c in enumerate(CH)}, n)
    except OSError:
        pass
    w.rotate(n)                    # what the gap handler does next
    w.close()

    # ---- overflow: scan n was read seconds after it was clocked. The truth
    # comes from where the old clock stopped, not from last_wall.
    out = Path(tmp) / "overflow"
    out.mkdir()
    t_resume = record(out, lost=4000, stop_wall=True,
                      marks0=(1234, 4321, N0 + 2000, N0 + 4000))
    m, edges = P.load_long_run(out)
    t = P.times_from_edges(idx, edges, R, manifest=m)
    err = np.abs(t - true_time(idx, t_resume)).max()
    assert err < 1 / R, f"overflow gap: time axis off by {err:.3f} s"

    # ---- markers latched in the gap (lost scans, frozen count) are NaN,
    # the rest timed in their own block
    marks, tm = P.marker_times(out)
    gap = (np.arange(len(marks)) < 4) & (marks >= N0)
    assert np.isnan(tm[gap]).all() and gap.sum() == 2, tm
    assert np.abs(tm[~gap] - true_time(marks[~gap], t_resume)).max() < 1 / R

    # ---- a gap before the second pps edge: timed at the nominal rate
    out = Path(tmp) / "early"
    out.mkdir()
    t_resume = record(out, n0=1000, lost=200, stop_wall=True)
    m, edges = P.load_long_run(out)
    early = np.arange(1000 + N1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t = P.times_from_edges(early, edges, R, manifest=m)
    assert any("nominal rate" in str(c.message) for c in caught)
    # before the gap: exact (nominal = true rate here). After it: no edge
    # before the gap to snap to, so only as good as the wall clock.
    err = np.abs(t - true_time(early, t_resume, 1000))
    assert err[:1000].max() < 1 / R, f"early gap: off by {err[:1000].max():.3f} s"
    assert err[1000:].max() < WALL_ERROR + 1 / R, f"early gap: off by {err.max():.3f} s"

print("test_longrun: all checks passed")
