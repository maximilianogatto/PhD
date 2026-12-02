"""Run the same function on many independent pieces of the data (chunks, batches of windows) at the same time.

Threads, not processes:
  * the heavy work (np.median, np.std, FFTs, find_peaks) is compiled code that releases Python's lock (the GIL), so
    several threads really run on several cores at once;
  * threads share memory: every thread reads the same memory-mapped file, nothing is copied or pickled. Processes
    would each have to reopen the file and send their results back through a pipe.
Pure-Python loops would NOT speed up with threads (they hold the lock). The one place where they dominate is the
pulse fit (scipy least_squares: many small steps in Python), so fit_segments uses PROCESSES (process_map): one
segment per process, each process reopens its own file (memory-mapped: nothing is copied).

The results come back in the order of the inputs, so the output is identical to a plain loop.
"""
from __future__ import annotations

import os
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Callable, List, Optional, Sequence, TypeVar

T = TypeVar("T")
R = TypeVar("R")


def n_threads(n_workers: Optional[int]) -> int:
    """n_workers as given, or all the CPU cores for None; at least 1."""
    return max(1, n_workers or os.cpu_count() or 1)


def thread_map(func: Callable[[T], R], items: Sequence[T], n_workers: Optional[int] = 4) -> List[R]:
    """[func(x) for x in items], computed by n_workers threads. With 1 worker (or 1 item) it is that plain loop."""
    workers = min(n_threads(n_workers), len(items))
    if workers <= 1:
        return [func(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:          # map keeps the order of the inputs
        return list(pool.map(func, items))


def process_map(func: Callable[[T], R], items: Sequence[T], n_workers: Optional[int] = None) -> List[R]:
    """[func(x) for x in items], computed by n_workers separate PROCESSES (None: all the CPU cores). For work that is
    pure Python (it holds the GIL, so threads do not help). func must be a module-level function and items and
    results small and picklable: pass file names, not big arrays. 'spawn' start, the same on every system and safe
    from a notebook. Results in the order of the inputs."""
    workers = min(n_threads(n_workers), len(items))
    if workers <= 1:
        return [func(x) for x in items]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        return list(pool.map(func, items))
