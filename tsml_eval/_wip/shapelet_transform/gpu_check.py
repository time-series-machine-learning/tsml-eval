"""Time STRIDER on a GPU against the CPU code.

python -m tsml_eval._wip.shapelet_transform.gpu_check out.csv <data folder>/<problem> ...

A problem is a folder with <problem>_TRAIN.ts and _TEST.ts, or a MONSTER one with
<problem>_X.npy, _y.npy and test_indices_fold_<k>.txt (--fold). --cases and --test-cases
take a sample with the class proportions of the whole. The transform runs on the CPU
kernel (--cpu-jobs threads, or not at all with 0) and on the device, and one row per
problem is appended to the CSV: times, peak GPU memory and how far the two agree. --trees
also times the rotation forest with train estimates on both, and gives test accuracy and
log loss, which should be as close as two seeds of one forest. --ridge times the ridge,
which runs on the CPU. Use --device cpu to try it out.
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


def _sample(y, size, seed=0):
    """Sorted cases, at most ``size``, in the class proportions of ``y``.

    Every class keeps two cases, or all it has, so ``size`` can be passed by a few.
    """
    if not size or size >= len(y):
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    out = []
    for label, count in zip(*np.unique(y, return_counts=True)):
        take = min(count, max(2, int(size * count / len(y))))
        out.append(rng.choice(np.flatnonzero(y == label), take, replace=False))
    return np.sort(np.concatenate(out))


def _load(folder, fold=0, cases=0, test_cases=0):
    """Train and test series with their labels, and the number of cases before sampling."""
    folder = Path(folder)
    name = folder.name
    if (folder / f"{name}_X.npy").exists():
        X = np.load(folder / f"{name}_X.npy", mmap_mode="r")
        y = np.load(folder / f"{name}_y.npy").ravel()
        test = np.zeros(len(y), dtype=bool)
        test[np.loadtxt(folder / f"test_indices_fold_{fold}.txt", dtype=np.int64)] = 1
        splits = []
        for ids, size in ((np.flatnonzero(~test), cases), (np.flatnonzero(test), test_cases)):
            chosen = ids[_sample(y[ids], size)]
            splits.append((np.asarray(X[chosen], dtype=np.float64), y[chosen]))
        whole = int((~test).sum())
    else:
        splits = []
        for s, size in (("TRAIN", cases), ("TEST", test_cases)):
            X, y = load_from_ts_file(str(folder / f"{name}_{s}.ts"))
            if s == "TRAIN":
                whole = len(y)
            if size:
                ids = _sample(y, size)
                X = X[ids] if isinstance(X, np.ndarray) else [X[i] for i in ids]
                y = y[ids]
            splits.append((X, y))
    if not all(np.isfinite(x).all() for X, _ in splits for x in X):
        raise ValueError(f"{name} has missing values")
    return *splits, whole


def _ridge(row, F, y, G, z):
    from .heads import make_head

    model = make_head("STC-C1-Ridge-PreVal", 0)[0]
    start = perf_counter()
    model.fit_predict_proba(F, y)
    row["ridge_fit_s"] = perf_counter() - start
    start = perf_counter()
    probs = model.predict_proba(G)
    row["ridge_test_s"] = perf_counter() - start
    row["ridge_accuracy"] = float(np.mean(probs.argmax(1) == z))


def _is_cuda(torch, device):
    return device is not None and torch.device(device).type == "cuda"


def _forests(row, F, y, G, z, trees, device, cpu_jobs):
    import torch

    from ._torch_forest import TorchRotationForest

    cuda = _is_cuda(torch, device)
    models = [("device", TorchRotationForest(trees, random_state=0, device=device))]
    if cpu_jobs:
        cpu = SimpleRotationForest(trees, random_state=0, n_jobs=cpu_jobs)
        models.insert(0, ("cpu", cpu))
    for name, forest in models:
        # Compile and start up on a few cases first.
        forest.fit_predict_proba(F[:50], np.arange(len(F[:50])) % 2)
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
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
    peak = torch.cuda.max_memory_allocated(device) if cuda else 0
    row["forest_gpu_memory_mb"] = peak / 2**20


def check(
    folder, device, draws=10000, trees=0, ridge=False, cpu_jobs=1, fold=0, sizes=(0, 0)
):
    import torch

    start = perf_counter()
    (X, y), (Z, z), whole = _load(folder, fold, *sizes)
    labels, y = np.unique(y, return_inverse=True)
    z = np.searchsorted(labels, z)
    channels = X[0].shape[0]
    args = dict(hilbert=True, diff=True, lean=True, lengths="set")
    if channels > 1:
        args.update(
            shapelet_channels=3, proba_multichannel=1.0, channel_count="uniform"
        )
    row = dict(
        problem=Path(folder).name,
        cases=len(X),
        cases_before_sampling=whole,
        test_cases=len(Z),
        classes=len(labels),
        channels=channels,
        length=max(x.shape[1] for x in X),
        load_s=perf_counter() - start,
        cpu_jobs=cpu_jobs,
    )
    cuda = _is_cuda(torch, device)
    fits = []
    for name, d, jobs in (("cpu", None, cpu_jobs), ("device", device, 1)):
        for part in ("fit", "train_features", "test_features"):
            row[f"{name}_{part}_s"] = None
        if not jobs:
            continue
        # Compile the kernels and start the device outside the timing.
        few = _sample(y, 100)
        warm = ClassFloorTransform(n_shapelet_samples=200, device=d, **args)
        warm.fit_transform(
            X[few] if isinstance(X, np.ndarray) else [X[i] for i in few], y[few]
        )
        if _is_cuda(torch, d):
            torch.cuda.reset_peak_memory_stats(d)
        t = ClassFloorTransform(
            n_shapelet_samples=draws,
            max_shapelets=min(10 * len(X), 2000),
            score_cases=max(1000, 2 * len(labels)),
            device=d,
            n_jobs=jobs,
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
    b, H = fits[-1]
    row.update(
        shapelets=len(b.shapelets),
        shared=None,
        same_dictionary=None,
        max_difference=None,
        ppv_changed=None,
        gpu_memory_mb=torch.cuda.max_memory_allocated(device) / 2**20 if cuda else 0,
        gpu=torch.cuda.get_device_name(device) if cuda else "",
    )
    if len(fits) > 1:
        a, F = fits[0]
        both, i, j = np.intersect1d(a.draw_ids_, b.draw_ids_, return_indices=True)
        k, m = len(a.shapelets), len(b.shapelets)
        row.update(
            shared=len(both),
            same_dictionary=dictionary_digest(a) == dictionary_digest(b),
            max_difference=float(abs(F[:, i] - H[:, j]).max()),
            ppv_changed=float(np.mean(abs(F[:, k + i] - H[:, m + j]) > 1e-6)),
        )
        del a, F
    F = H
    del fits, H, t, b
    if ridge:
        _ridge(row, F, y, G, z)
    if trees:
        _forests(row, F, y, G, z, trees, device, cpu_jobs)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--trees", type=int, default=0)
    parser.add_argument("--ridge", action="store_true")
    parser.add_argument("--cpu-jobs", type=int, default=1)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--cases", type=int, default=0)
    parser.add_argument("--test-cases", type=int, default=0)
    args = parser.parse_args()
    for folder in args.folders:
        row = check(
            folder,
            args.device,
            args.draws,
            args.trees,
            args.ridge,
            args.cpu_jobs,
            args.fold,
            (args.cases, args.test_cases),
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
