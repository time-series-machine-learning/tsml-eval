"""Time STRIDER on the CPU with different numbers of threads.

python -m tsml_eval._wip.shapelet_transform.thread_check out.csv <data folder>/<problem> ...

Each number of threads (--jobs) runs in a new process, --repeats times, and appends one
row: seconds for the transform, the rotation forest and the ridge, the peak memory of the
process, and whether the shapelets, features and forest predictions are those of the
first number of threads. Problems are read as in gpu_check.py.

The transform and the forest use Python threads around single-thread kernels, so BLAS is
held to one thread there. The ridge has no threads of its own, so BLAS gets them all.
"""

import argparse
import csv
import hashlib
import multiprocessing
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from ._class_floor import ClassFloorTransform
from ._simple_rotation_forest import SimpleRotationForest
from .gpu_check import _load, _sample
from .heads import make_head
from .occurrence import dictionary_digest


def _peak_gb():
    """Largest memory use of this process so far."""
    if platform.system() == "Windows":
        import psutil

        return psutil.Process().memory_info().peak_wset / 2**30
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def _timed(function, *args):
    start = perf_counter()
    out = function(*args)
    return out, perf_counter() - start


def check(folder, jobs, draws=10000, trees=200, fold=0, sizes=(0, 0)):
    """One row of times for one problem and number of threads."""
    (X, y), (Z, z), _ = _load(folder, fold, *sizes)
    labels, y = np.unique(y, return_inverse=True)
    z = np.searchsorted(labels, z)
    channels = X[0].shape[0]
    args = dict(hilbert=True, diff=True, lean=True, lengths="set", n_jobs=jobs)
    if channels > 1:
        args.update(
            shapelet_channels=3, proba_multichannel=1.0, channel_count="uniform"
        )
    row = dict(
        problem=Path(folder).name,
        jobs=jobs,
        cases=len(X),
        test_cases=len(Z),
        classes=len(labels),
        channels=channels,
        length=max(x.shape[1] for x in X),
    )
    forest = SimpleRotationForest(trees, random_state=0, n_jobs=jobs)
    with threadpool_limits(1):
        # Compile outside the timing.
        few = _sample(y, 100)
        some = X[few] if isinstance(X, np.ndarray) else [X[i] for i in few]
        warm = ClassFloorTransform(n_shapelet_samples=200, **args)
        W = warm.fit_transform(some, y[few])
        warm.transform(some)
        small = SimpleRotationForest(2, random_state=0, n_jobs=jobs)
        small.fit_predict_proba(W, np.arange(len(W)) % 2)
        small.predict_proba(W)
        t = ClassFloorTransform(
            n_shapelet_samples=draws,
            max_shapelets=min(10 * len(X), 2000),
            score_cases=max(1000, 2 * len(labels)),
            **args,
        )
        F, row["transform_fit_s"] = _timed(t.fit_transform, X, y)
        G, row["transform_test_s"] = _timed(t.transform, Z)
        own, row["forest_fit_s"] = _timed(forest.fit_predict_proba, F, y)
        P, row["forest_test_s"] = _timed(forest.predict_proba, G)
    ridge = make_head("STC-C1-Ridge-PreVal", 0)[0]
    with threadpool_limits(jobs):
        _, row["ridge_fit_s"] = _timed(ridge.fit_predict_proba, F, y)
        Q, row["ridge_test_s"] = _timed(ridge.predict_proba, G)
    for part in ("fit", "test"):
        row[f"total_{part}_s"] = sum(
            row[f"{name}_{part}_s"] for name in ("transform", "forest", "ridge")
        )
    row["accuracy"] = float(np.mean(((P + Q) / 2).argmax(1) == z))
    row["shapelets"] = len(t.shapelets)
    row["peak_gb"] = _peak_gb()
    digest = hashlib.sha256(dictionary_digest(t).encode())
    for a in (F, G, own, P):
        digest.update(np.ascontiguousarray(a).tobytes())
    row["model"] = digest.hexdigest()[:16]
    return row


def main():
    """Run every problem, number of threads and repeat, one at a time."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--jobs", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--trees", type=int, default=200)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--cases", type=int, default=0)
    parser.add_argument("--test-cases", type=int, default=0)
    args = parser.parse_args()
    context = multiprocessing.get_context("spawn")
    sizes = args.cases, args.test_cases
    for folder in args.folders:
        first = None
        for repeat in range(args.repeats):
            for jobs in args.jobs:
                load = os.getloadavg()[0] if hasattr(os, "getloadavg") else ""
                with context.Pool(1) as pool:
                    row = pool.apply(
                        check, (folder, jobs, args.draws, args.trees, args.fold, sizes)
                    )
                first = first or row["model"]
                row.update(
                    repeat=repeat, load_before=load, same_model=row["model"] == first
                )
                print(row, flush=True)
                new = not args.out.exists()
                with open(args.out, "a", newline="") as f:
                    writer = csv.DictWriter(f, row)
                    if new:
                        writer.writeheader()
                    writer.writerow(row)


if __name__ == "__main__":
    main()
