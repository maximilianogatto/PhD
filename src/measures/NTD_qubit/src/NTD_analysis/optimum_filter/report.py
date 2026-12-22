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
        if self.verbose and exc[0] is None:
            dt = time.perf_counter() - self._t0
            size = f" | arrays {fmt_bytes(self._arrays)}" if self._arrays else ""
            print(f"[{self.who}] {self.what:.<44} {dt:6.2f} s{size} | {memory_line()}")
        # returning None lets any exception raised inside the block propagate
