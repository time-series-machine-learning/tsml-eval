"""Threads for the compiled kernels, which release the GIL."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np


def run(function, tasks, n_jobs):
    """[function(t) for t in tasks] on up to ``n_jobs`` threads."""
    tasks = list(tasks)
    if n_jobs == 1 or len(tasks) < 2:
        return [function(t) for t in tasks]
    with ThreadPoolExecutor(min(n_jobs, len(tasks))) as pool:
        return list(pool.map(function, tasks))


def split(items, n_jobs, per_job=2):
    """Contiguous parts of an array, a few per thread to even out the work."""
    if n_jobs == 1 or len(items) < 2:
        return [items]
    return np.array_split(items, min(len(items), per_job * n_jobs))
