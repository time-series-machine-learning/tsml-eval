"""Time the STRIDE 0.4 candidate on a GPU against the CPU code.

python -m tsml_eval._wip.shapelet_transform.gpu_check out.csv <data folder>/<problem> ...

Default train and test split. Each problem's transform runs on the CPU kernel (one
thread) and on the device, and one row per problem is appended to the CSV: times, peak
GPU memory and how far the two agree. With --trees it also times the rotation forest with
train estimates on both, and gives their test accuracy and log loss, which should be as
close as two seeds of one forest. Use --device cpu to try it out.
"""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from aeon.datasets import load_from_ts_file

from ._class_floor import ClassFloorTransform
from ._simple_rotation_forest import SimpleRotationForest
from .occurrence import dictionary_digest


def _load(folder):
    folder = Path(folder)
    name = folder.name
    return [
        load_from_ts_file(str(folder / f"{name}_{s}.ts")) for s in ("TRAIN", "TEST")
    ]


def _forests(row, F, y, G, z, trees, device):
    import torch

    from ._torch_forest import TorchRotationForest

    models = (
        ("cpu", SimpleRotationForest(trees, random_state=0)),
        ("device", TorchRotationForest(trees, random_state=0, device=device)),
    )
    for name, forest in models:
        # Compile and start up on a few cases first.
        forest.fit_predict_proba(F[:50], np.arange(len(F[:50])) % 2)
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        forest.fit_predict_proba(F, y)
        row[f"{name}_forest_fit_s"] = perf_counter() - start
        start = perf_counter()
        probs = forest.predict_proba(G)
        row[f"{name}_forest_test_s"] = perf_counter() - start
        row[f"{name}_forest_accuracy"] = float(np.mean(probs.argmax(1) == z))
        truth = np.clip(probs[np.arange(len(z)), z], 1e-3, 1)
        row[f"{name}_forest_log_loss"] = float(-np.log(truth).mean())
    row["trees"] = trees
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else 0
    row["forest_gpu_memory_mb"] = peak / 2**20


def check(folder, device, draws, trees=0):
    import torch

    (X, y), (Z, z) = _load(folder)
    labels, y = np.unique(y, return_inverse=True)
    z = np.searchsorted(labels, z)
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
        G = t.transform(Z)
        row[f"{name}_test_features_s"] = perf_counter() - start
        fits.append((t, F))
    (a, F), (b, H) = fits
    both, i, j = np.intersect1d(a.draw_ids_, b.draw_ids_, return_indices=True)
    k, m = len(a.shapelets), len(b.shapelets)
    row.update(
        shapelets=k,
        shared=len(both),
        same_dictionary=dictionary_digest(a) == dictionary_digest(b),
        max_difference=float(abs(F[:, i] - H[:, j]).max()),
        ppv_changed=float(np.mean(abs(F[:, k + i] - H[:, m + j]) > 1e-6)),
        gpu_memory_mb=torch.cuda.max_memory_allocated() / 2**20 if cuda else 0,
        gpu=torch.cuda.get_device_name() if cuda else "",
    )
    if trees:
        del fits, H
        _forests(row, F, y, G, z, trees, device)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--trees", type=int, default=0)
    args = parser.parse_args()
    for folder in args.folders:
        row = check(folder, args.device, args.draws, args.trees)
        print(row, flush=True)
        new = not args.out.exists()
        with open(args.out, "a", newline="") as f:
            writer = csv.DictWriter(f, row)
            if new:
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
