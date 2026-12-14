"""Run three STCs on the same UCR split and CPU, keeping separate predictions."""

import argparse
import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path
from time import perf_counter

import aeon
import numba
import numpy as np
import sklearn
from aeon.base._base import _clone_estimator
from aeon.classification.sklearn import RotationForestClassifier
from aeon.transformations.collection.shapelet_based import RandomShapeletTransform
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

from tsml_eval._wip.shapelet_transform import (
    BatchShapeletTransform,
    FixedRandomShapeletTransform,
)
from tsml_eval.utils.datasets import load_experiment_data
from tsml_eval.utils.results_writing import write_classification_results

TRANSFORMS = {
    "STC": RandomShapeletTransform,
    "STC-Fixed": FixedRandomShapeletTransform,
    "STC-Batch": BatchShapeletTransform,
}


def evaluate(name, X_train, y_train, X_test, *, draws=10000, trees=200):
    """Reproduce aeon STC's default non-contracted fit and probability prediction.

    STC constructs RST internally. Split its two stages here to time each without
    editing aeon. _clone_estimator reproduces STC's derived Rotation Forest seed.
    """
    transform = TRANSFORMS[name](
        n_shapelet_samples=draws, batch_size=100, n_jobs=1, random_state=0
    )
    forest = _clone_estimator(RotationForestClassifier(n_estimators=trees), 0)
    forest.n_jobs = 1

    start = perf_counter()
    train = transform.fit_transform(X_train, y_train)
    fit_transform = perf_counter() - start
    if train.ndim != 2 or not train.shape[1]:
        raise ValueError(f"{name} retained no features, cannot fit Rotation Forest")
    forest.fit(np.nan_to_num(train, copy=False, nan=-1, posinf=-1, neginf=-1), y_train)
    fit = perf_counter() - start

    start = perf_counter()
    test = transform.transform(X_test)
    transform_time = perf_counter() - start
    probabilities = forest.predict_proba(
        np.nan_to_num(test, copy=False, nan=-1, posinf=-1, neginf=-1)
    )
    predict = perf_counter() - start
    return probabilities, {
        "transform": type(transform).__name__,
        "draws": draws,
        "trees": trees,
        "width": train.shape[1],
        "fit_transform_s": fit_transform,
        "transform_s": transform_time,
        "fit_s": fit,
        "predict_s": predict,
    }


def _write_prediction(root, name, dataset, y, probabilities, metadata):
    """Publish complete tsml files atomically for the Slurm completion check."""
    folder = root / name / "Predictions" / dataset
    folder.mkdir(parents=True, exist_ok=True)
    prediction = probabilities.argmax(axis=1)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        write_classification_results(
            prediction,
            probabilities,
            y,
            name,
            dataset,
            tmp,
            split="TEST",
            resample_id=0,
            time_unit="MILLISECONDS",
            parameter_info=json.dumps(metadata, sort_keys=True, allow_nan=False),
            accuracy=float(np.mean(y == prediction)),
            fit_time=round(1000 * metadata["fit_s"]),
            predict_time=round(1000 * metadata["predict_s"]),
            n_classes=probabilities.shape[1],
        )
        filename = "testResample0.csv"
        (Path(tmp) / filename).replace(folder / filename)


def compare(data, results, dataset):
    """Pair the supplied train/test split and seed across the three transforms."""
    results = Path(results)
    files = [
        results / name / "Predictions" / dataset / "testResample0.csv"
        for name in TRANSFORMS
    ]
    if all(f.is_file() and f.stat().st_size for f in files):
        return
    X_train, y_train, X_test, y_test, _ = load_experiment_data(data, dataset, 0, False)
    encoder = LabelEncoder().fit(y_train)
    y_train = encoder.transform(y_train)
    y_test = encoder.transform(y_test)
    seed = int.from_bytes(hashlib.sha256(dataset.encode()).digest()[:4], "big")
    order = np.random.default_rng(seed).permutation(list(TRANSFORMS)).tolist()
    metadata = {
        "host": platform.node(),
        "job": os.environ.get("SLURM_JOB_ID"),
        "aeon": os.environ.get("STC_AEON_COMMIT"),
        "aeon_file": aeon.__file__,
        "tsml_eval": os.environ.get("STC_EVAL_COMMIT"),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "numba": numba.__version__,
        "order": order,
        "seed": 0,
        "classes": encoder.classes_.tolist(),
    }
    with threadpool_limits(limits=1):
        # Compile and load caches on disjoint data before measuring any variant.
        warm = np.random.default_rng(1).normal(size=(16, 1, 24))
        for name in order:
            start = perf_counter()
            evaluate(name, warm, np.arange(16) % 2, warm[:4], draws=30, trees=2)
            print(f"{name} warm-up {perf_counter() - start:.3f}s", flush=True)
        outputs = {}
        for name in order:
            probs, stats = evaluate(name, X_train, y_train, X_test)
            print(
                dataset, name, stats, "accuracy", np.mean(probs.argmax(1) == y_test),
                flush=True,
            )
            outputs[name] = (probs, {**metadata, **stats})

    # The controller tracks STC. Publish its real predictions last, after both
    # other files, so a failed task cannot look like a completed comparison.
    for name in reversed(TRANSFORMS):
        _write_prediction(results, name, dataset, y_test, *outputs[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("results")
    parser.add_argument("estimator", choices=["STC"])
    parser.add_argument("dataset")
    parser.add_argument("resample", choices=["0"])
    args = parser.parse_args()
    compare(args.data, args.results, args.dataset)
