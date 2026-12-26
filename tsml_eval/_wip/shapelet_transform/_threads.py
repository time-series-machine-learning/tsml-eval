"""Threads for the compiled kernels, which release the GIL."""

from collections import deque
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


def ordered(function, tasks, n_jobs, ahead):
    """Yield function(t) for t in tasks, in order, as up to ``n_jobs`` threads finish.

    At most ``ahead`` tasks are started beyond the one waiting to be yielded, so
    results that finish early do not pile up. Threads take the next task as soon as
    they are free, with no wait for a batch to finish.
    """
    tasks = list(tasks)
    if n_jobs == 1 or len(tasks) < 2:
        for t in tasks:
            yield function(t)
        return
    with ThreadPoolExecutor(min(n_jobs, len(tasks))) as pool:
        pending = deque()
        it = iter(tasks)
        for t in it:
            pending.append(pool.submit(function, t))
            if len(pending) > ahead:
                break
        while pending:
            yield pending.popleft().result()
            for t in it:
                pending.append(pool.submit(function, t))
                break


def even_blocks(n, largest, n_jobs, smallest=16):
    """Cases per block, at most ``largest``, so that the blocks share out evenly.

    With one thread this is ``largest``. Otherwise the cases are cut into a whole
    number of rounds of ``n_jobs`` blocks of nearly equal size, so no round ends
    with a few threads busy and the rest idle. Blocks below ``smallest`` cases are
    not made. If that leaves fewer blocks than threads, the answer is ``largest``,
    and the caller's threads share each block instead.
    """
    if n_jobs == 1:
        return largest
    rounds = -(-n // (largest * n_jobs))
    size = max(smallest, min(largest, -(-n // (rounds * n_jobs))))
    return size if -(-n // size) >= n_jobs else largest
