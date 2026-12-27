"""Run STRIDER, or MR-Hydra beside it, on the MONSTER collection.

python -m tsml_eval._wip.shapelet_transform.monster <data> <results> WISDM Traffic \
    --folds 0 1 2 3 4 --jobs 24 --device cuda
python -m tsml_eval._wip.shapelet_transform.monster <data> <results> WISDM --check
python -m tsml_eval._wip.shapelet_transform.monster <data> <results> WISDM \
    --classifier MR-Hydra --jobs 24

<data>/<dataset> holds <dataset>_X.npy, <dataset>_y.npy and test_indices_fold_<k>.txt.
Fold k is saved as resample k: predictions in
<results>/STRIDER/Predictions/<dataset>/testResample<k>.csv, then a summary in
<results>/STRIDER/Runs/<dataset>/fold<k>.json. A fold with a summary is skipped, so a
stopped job can be run again. Above FILE_CASES test cases the predictions are a .npz
file: the predicted label, its probability and the probability of the true label.

Test cases are read and predicted a block at a time. The two full S2Agri sets are fitted
on TRAIN_CASES cases, in the class proportions of the training fold. Compiling is done
on a few cases first and is not timed; nor is reading the files.

MR-Hydra is aeon's MultiRocketHydraClassifier with its defaults, on the CPU, with the
same folds, files and timing. Its files are under <results>/MR-Hydra. It holds about
50,000 features a case in float64, so the largest datasets do not fit in memory.
"""

import argparse
import json
import os
import platform
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from tsml_eval.utils.results_writing import write_classification_results

from ._strider_classifier import STRIDERClassifier
from .gpu_check import _is_cuda, _sample
from .thread_check import _peak_gb

NAME = "STRIDER"
CLASSIFIERS = (NAME, "MR-Hydra")
TRAIN_CASES = {"S2Agri-17": 1_000_000, "S2Agri-34": 1_000_000}
FILE_CASES = 1_000_000
# Most test cases, and most values of them, predicted at once.
BLOCK_CASES = 200_000
BLOCK_VALUES = 2**27


def _open(root, dataset):
    folder = Path(root) / dataset
    X = np.load(folder / f"{dataset}_X.npy", mmap_mode="r")
    y = np.load(folder / f"{dataset}_y.npy").ravel()
    if X.ndim != 3 or len(X) != len(y):
        raise ValueError(f"{dataset}: X is {X.shape} and y has {len(y)} labels")
    return X, y


def _split(root, dataset, fold, n):
    path = Path(root) / dataset / f"test_indices_fold_{fold}.txt"
    test = np.zeros(n, dtype=bool)
    test[np.loadtxt(path, dtype=np.int64)] = True
    return np.flatnonzero(~test), np.flatnonzero(test)


def _blocks(ids, shape):
    size = max(1, min(BLOCK_CASES, BLOCK_VALUES // (shape[1] * shape[2])))
    return (ids[s : s + size] for s in range(0, len(ids), size))


def _read(X, ids, dataset):
    block = np.asarray(X[ids], dtype=np.float64)
    if not np.isfinite(block).all():
        raise ValueError(f"{dataset} has missing or infinite values")
    return block


def check(root, dataset, folds):
    """Shape, classes and missing values of one dataset, and its split sizes."""
    X, y = _open(root, dataset)
    bad = 0
    for ids in _blocks(np.arange(len(X)), X.shape):
        block = X[ids[0] : ids[-1] + 1]
        bad += int((~np.isfinite(block).all(axis=(1, 2))).sum())
    labels = np.unique(y)
    row = dict(
        dataset=dataset,
        cases=X.shape[0],
        channels=X.shape[1],
        length=X.shape[2],
        dtype=str(X.dtype),
        classes=len(labels),
        cases_with_missing=bad,
    )
    for fold in folds:
        train, test = _split(root, dataset, fold, len(y))
        fewest = min(int(np.count_nonzero(y[train] == c)) for c in labels)
        row[f"fold{fold}"] = [len(train), len(test), fewest]
    return row


def _replace(path, write):
    """Write to a temporary folder beside ``path``, then move the file into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        os.replace(write(Path(folder)), path)


def _scores(y, predicted, true_probability, k):
    right = predicted == y
    counts = np.bincount(y, minlength=k)
    hits = np.bincount(y[right], minlength=k)
    present = counts > 0
    eps = np.finfo(np.float64).eps
    return dict(
        accuracy=float(right.mean()),
        balanced_accuracy=float((hits[present] / counts[present]).mean()),
        log_loss=float(-np.log(np.clip(true_probability, eps, 1)).mean()),
    )


def _build(classifier, args, model):
    """The classifier, and a small one that compiles the code it uses."""
    if classifier == NAME:
        warm = STRIDERClassifier(**args, draws=200, trees=2)
        return STRIDERClassifier(**args, **model), warm
    if args["device"] is not None:
        raise ValueError(f"{classifier} runs on the CPU")
    from aeon.classification.convolution_based import MultiRocketHydraClassifier

    args = {k: v for k, v in args.items() if k != "device"}
    return (MultiRocketHydraClassifier(**args, **model) for _ in range(2))


def run(
    root,
    results,
    dataset,
    fold,
    jobs=1,
    device=None,
    train_cases=None,
    classifier=NAME,
    **model,
):
    """Fit and score one fold, and write its predictions and summary."""
    if classifier not in CLASSIFIERS:
        raise ValueError(f"classifier must be one of {CLASSIFIERS}")
    results = Path(results) / classifier
    summary = results / "Runs" / dataset / f"fold{fold}.json"
    if summary.exists():
        return None
    X, y = _open(root, dataset)
    labels, y = np.unique(y, return_inverse=True)
    k = len(labels)
    train, test = _split(root, dataset, fold, len(y))
    whole = len(train)
    limit = TRAIN_CASES.get(dataset, 0) if train_cases is None else train_cases
    train = train[_sample(y[train], limit, seed=fold)]

    start = perf_counter()
    X_train = _read(X, train, dataset)
    read = perf_counter() - start
    args = dict(random_state=fold, n_jobs=jobs, device=device)
    few = _sample(y[train], 100)
    clf, warm = _build(classifier, args, model)
    warm.fit(X_train[few], y[train][few]).predict_proba(X_train[few])
    cuda = False
    if device is not None:
        import torch

        cuda = _is_cuda(torch, device)
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    del warm
    start = perf_counter()
    clf.fit(X_train, y[train])
    fit = perf_counter() - start
    del X_train

    keep_all = len(test) <= FILE_CASES
    predicted = np.empty(len(test), dtype=np.int64)
    top, true = np.empty(len(test)), np.empty(len(test))
    every = np.empty((len(test), k)) if keep_all else None
    predict, done = 0.0, 0
    for ids in _blocks(test, X.shape):
        block = _read(X, ids, dataset)
        start = perf_counter()
        # A class with no training case keeps probability 0.
        probs = np.zeros((len(ids), k))
        probs[:, clf.classes_] = clf.predict_proba(block)
        predict += perf_counter() - start
        at, row = slice(done, done + len(ids)), np.arange(len(ids))
        predicted[at] = probs.argmax(axis=1)
        top[at], true[at] = probs[row, predicted[at]], probs[row, y[ids]]
        if keep_all:
            every[at] = probs
        done += len(ids)

    peak, gpu = _peak_gb(), 0.0
    if cuda:
        gpu = torch.cuda.max_memory_allocated(device) / 2**30
    row = dict(
        dataset=dataset,
        fold=fold,
        train_cases=len(train),
        train_cases_available=whole,
        test_cases=len(test),
        channels=X.shape[1],
        length=X.shape[2],
        classes=k,
        **({"shapelets": len(clf.transform_.shapelets)} if classifier == NAME else {}),
        **_scores(y[test], predicted, true, k),
        fit_s=fit,
        **{f"{p}_fit_s": s for p, s in getattr(clf, "fit_seconds_", {}).items()},
        predict_s=predict,
        read_train_s=read,
        peak_memory_gb=peak,
        gpu_memory_gb=gpu,
        jobs=jobs,
        device=str(device),
        machine=platform.node(),
    )
    folder = results / "Predictions" / dataset
    if keep_all:

        def write(temporary):
            write_classification_results(
                predicted,
                every,
                y[test],
                classifier,
                dataset,
                str(temporary),
                full_path=False,
                split="TEST",
                resample_id=fold,
                time_unit="MILLISECONDS",
                parameter_info=str(clf.get_params()).replace("\n", " "),
                accuracy=row["accuracy"],
                fit_time=fit * 1000,
                predict_time=predict * 1000,
                memory_usage=int(peak * 2**30),
                n_classes=k,
            )
            return next(temporary.rglob(f"testResample{fold}.csv"))

        _replace(folder / f"testResample{fold}.csv", write)
    else:

        def write(temporary):
            path = temporary / "out.npz"
            np.savez(
                path,
                predicted=predicted.astype(np.int16),
                probability=top.astype(np.float32),
                true_probability=true.astype(np.float32),
            )
            return path

        _replace(folder / f"testResample{fold}.npz", write)

    def write_summary(temporary):
        path = temporary / "out.json"
        path.write_text(json.dumps(row, indent=1), encoding="utf-8")
        return path

    _replace(summary, write_summary)
    return row


def main():
    """Run or check the datasets and folds given."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("data", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--classifier", choices=CLASSIFIERS, default=NAME)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--device")
    parser.add_argument("--train-cases", type=int, help="0 for all of them")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for dataset in args.datasets:
        if args.check:
            print(json.dumps(check(args.data, dataset, args.folds)), flush=True)
            continue
        for fold in args.folds:
            row = run(
                args.data,
                args.results,
                dataset,
                fold,
                args.jobs,
                args.device,
                args.train_cases,
                args.classifier,
            )
            print(json.dumps(row) if row else f"{dataset} {fold}: done", flush=True)


if __name__ == "__main__":
    main()
