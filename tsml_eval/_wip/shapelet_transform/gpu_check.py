"""Time the STRIDE 0.4 candidate's transform on a GPU against the CPU kernel.

python -m tsml_eval._wip.shapelet_transform.gpu_check out.csv <data folder>/<problem> ...

Default train and test split, transform only, no classifiers. Each problem runs on the
CPU kernel (one thread) and on the device, and one row per problem is appended to the
CSV: times, peak GPU memory and how far the two agree. Use --device cpu to try it out.
"""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from aeon.datasets import load_from_ts_file

from ._class_floor import ClassFloorTransform
from .occurrence import dictionary_digest


def _load(folder):
    folder = Path(folder)
    name = folder.name
    return [
        load_from_ts_file(str(folder / f"{name}_{s}.ts")) for s in ("TRAIN", "TEST")
    ]


def check(folder, device, draws):
    import torch

    (X, y), (Z, _) = _load(folder)
    y = np.unique(y, return_inverse=True)[1]
    args = dict(hilbert=True, diff=True, lean=True)
    row = dict(
        problem=Path(folder).name,
        cases=len(X),
        test_cases=len(Z),
        channels=X[0].shape[0],
        length=max(x.shape[1] for x in X),
    )
    cuda = device == "cuda"
    fits = []
    for name, d in (("cpu", None), ("device", device)):
        # Compile the kernels and start the device outside the timing.
        n = min(len(X), 20 * (y.max() + 1))
        ids = np.argsort(np.argsort(y, kind="stable") % n, kind="stable")[:n]
        few = X[ids] if isinstance(X, np.ndarray) else [X[i] for i in ids]
        warm = ClassFloorTransform(n_shapelet_samples=200, device=d, **args)
        warm.fit_transform(few, y[ids])
        if d == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t = ClassFloorTransform(
            n_shapelet_samples=draws,
            max_shapelets=min(10 * len(X), 2000),
            score_cases=max(1000, 2 * (y.max() + 1)),
            device=d,
            **args,
        )
        start = perf_counter()
        t.fit(X, y)
        fitted = perf_counter()
        # The features of the training cases, then the test cases.
        F = t.transform(X)
        row[f"{name}_fit_s"] = fitted - start
        row[f"{name}_train_features_s"] = perf_counter() - fitted
        start = perf_counter()
        t.transform(Z)
        row[f"{name}_test_features_s"] = perf_counter() - start
        fits.append((t, F))
    (a, F), (b, G) = fits
    both, i, j = np.intersect1d(a.draw_ids_, b.draw_ids_, return_indices=True)
    k, m = len(a.shapelets), len(b.shapelets)
    row.update(
        shapelets=k,
        shared=len(both),
        same_dictionary=dictionary_digest(a) == dictionary_digest(b),
        max_difference=float(abs(F[:, i] - G[:, j]).max()),
        ppv_changed=float(np.mean(abs(F[:, k + i] - G[:, m + j]) > 1e-6)),
        gpu_memory_mb=torch.cuda.max_memory_allocated() / 2**20 if cuda else 0,
        gpu=torch.cuda.get_device_name() if cuda else "",
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    for folder in args.folders:
        row = check(folder, args.device, args.draws)
        print(row, flush=True)
        new = not args.out.exists()
        with open(args.out, "a", newline="") as f:
            writer = csv.DictWriter(f, row)
            if new:
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
