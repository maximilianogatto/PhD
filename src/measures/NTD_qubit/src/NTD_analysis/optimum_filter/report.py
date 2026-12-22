"""Small helpers to print what the code is doing: how long each step takes and how much memory it uses.

Every module of the package prints through `Step` and `log`, so the output looks the same everywhere:

    [NoiseLayout] std of 37,871 windows ........ 0.31 s | arrays 303.0 MB | RSS 812 MB (peak 1.1 GB)

Two memory numbers are shown:
  * arrays : the size of the arrays the step produced (what YOU keep alive if you store them)
  * RSS    : the memory the whole Python process holds right now, and its peak since it started.
             The peak never goes down, so a step that raises it is the one to look at.

`psutil` (optional) gives the current RSS. Without it only the peak is shown, from the standard library.
"""
from __future__ import annotations

import sys
import time
from typing import Optional

import numpy as np

try:                                    # current memory of the process (optional dependency)
    import psutil
    _PROC = psutil.Process()
except ImportError:                     # pragma: no cover
    _PROC = None

try:                                    # peak memory of the process (Unix only; not available on Windows)
    import resource
except ImportError:                     # pragma: no cover
    resource = None                     # type: ignore[assignment]


def fmt_bytes(n: float) -> str:
    """1234567 -> '1.2 MB'."""
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if abs(n) < 1000 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1000
    return f"{n:.1f} TB"                                        # not reached: TB always returns above


def nbytes(*arrays: object) -> int:
    """Total size of the numpy arrays passed (anything else is ignored)."""
    return sum(a.nbytes for a in arrays if isinstance(a, np.ndarray))


def rss_bytes() -> Optional[int]:
    """Memory held by this process right now, or None if psutil is not installed."""
    return _PROC.memory_info().rss if _PROC is not None else None


def peak_rss_bytes() -> Optional[int]:
    """Highest memory this process has held since it started, or None if unknown (Windows)."""
    if resource is None:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024        # macOS reports bytes, Linux kilobytes


def memory_line() -> str:
    """'RSS 812 MB (peak 1.1 GB)', with whatever this platform can measure."""
    now, peak = rss_bytes(), peak_rss_bytes()
    parts = []
    if now is not None:
        parts.append(f"RSS {fmt_bytes(now)}")
    if peak is not None:
        parts.append(f"(peak {fmt_bytes(peak)})" if parts else f"peak RSS {fmt_bytes(peak)}")
    return " ".join(parts) if parts else "memory: unknown"


#: every finished Step of this run: (who, what, seconds, peak memory when it ended); banner() starts a new run
_STEPS: list = []
_T0 = [time.perf_counter()]


#: the title, in block letters (drawn for this package; no font library needed)
_TITLE = [
    " ███  ████  █████ █████ █   █ █   █ █   █    █████ █████ █     █████ █████ ████  ",
    "█   █ █   █   █     █   ██ ██ █   █ ██ ██    █       █   █       █   █     █   █ ",
    "█   █ ████    █     █   █ █ █ █   █ █ █ █    ████    █   █       █   ████  ████  ",
    "█   █ █       █     █   █   █ █   █ █   █    █       █   █       █   █     █  █  ",
    " ███  █       █   █████ █   █  ███  █   █    █     █████ █████   █   █████ █   █ ",
]


def banner(command: str) -> None:
    """The title block at the start of a run, then the clock summary() measures the run with."""
    _STEPS.clear()
    _T0[0] = time.perf_counter()
    rule = "=" * max(map(len, _TITLE))
    print(rule)
    print()
    for line in _TITLE:
        print("  " + line)
    print()
    print("  OptimumFilter  -  QCT @ IFAE")
    print(f"  {command}  -  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(rule + "\n")


def summary(data_bytes: int, files: int) -> None:
    """The elapsed time of every step (and its share of the run), and the memory: the data on disk and the process."""
    total = time.perf_counter() - _T0[0]
    print("\n" + "=" * 72)
    print("Elapsed time report (s)")
    print(f"  {'step':<44}{'time':>9}{'share':>8}{'peak memory':>14}")
    for who, what, dt, peak in _STEPS:
        mem = fmt_bytes(peak) if peak else "n/a"
        print(f"  {(who + ': ' + what)[:44]:<44}{dt:9.2f}{100 * dt / total:7.1f}%{mem:>14}")
    print(f"  {'total (wall clock)':<44}{total:9.2f}")
    print("\nMemory")
    print(f"  data: {files} file(s), {fmt_bytes(data_bytes)} in all (the whole recording). They are memory-mapped: only")
    print("        the part in use is read into memory, so the whole file never has to fit in RAM.")
    now, peak = rss_bytes(), peak_rss_bytes()
    print(f"  this process now {fmt_bytes(now) if now else 'n/a'}, highest so far {fmt_bytes(peak) if peak else 'n/a'}")
    print("=" * 72)


def log(who: str, msg: str, verbose: bool = True) -> None:
    """Print one line prefixed with the name of the class that is talking."""
    if verbose:
        print(f"[{who}] {msg}")


class Step:
    """Time a block of code and report its memory when it ends.

        with Step("NoiseLayout", "reading windows", verbose) as step:
            traces = ...
            step.arrays(traces)          # optional: report the size of what the step produced
    """

    def __init__(self, who: str, what: str, verbose: bool = True) -> None:
        self.who, self.what, self.verbose = who, what, verbose
        self._arrays = 0

    def arrays(self, *arrays: object) -> None:
        self._arrays += nbytes(*arrays)

    def __enter__(self) -> Step:
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        if exc[0] is None:
            dt = time.perf_counter() - self._t0
            _STEPS.append((self.who, self.what, dt, peak_rss_bytes()))
            if self.verbose:
                size = f" | arrays {fmt_bytes(self._arrays)}" if self._arrays else ""
                print(f"[{self.who}] {self.what:.<44} {dt:6.2f} s{size} | {memory_line()}")
        # returning None lets any exception raised inside the block propagate
