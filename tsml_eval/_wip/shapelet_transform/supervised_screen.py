"""Training-only pilot of supervised selection on dilated shapelet features."""

import argparse
import csv
from pathlib import Path

import numpy as np
from aeon.datasets import load_from_ts_file
from aeon.transformations.collection.shapelet_based import (
    RandomDilatedShapeletTransform,
)
from numba import njit
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from tsml_eval._wip.shapelet_transform import BatchShapeletTransform
from tsml_eval._wip.shapelet_transform._shapelet_quality import _binary_quality
from tsml_eval._wip.shapelet_transform.compare import evaluate
from tsml_eval._wip.shapelet_transform.screen import PANEL

MULTICLASS = (
    "FacesUCR",
    "Plane",
    "MedicalImages",
    "InsectWingbeatSound",
    "DistalPhalanxOutlineAgeGroup",
    "Lightning7",
    "Trace",
    "CricketX",
)


@njit(cache=True)
def feature_scores(features, y, sources):
    """Score each minimum, location and count against its template source class."""
    counts = np.bincount(y)
    klog = np.zeros(len(y) + 1)
    for i in range(1, len(klog)):
        klog[i] = i * np.log2(i)
    scores = np.empty((len(sources), 3))
    for i, c in enumerate(sources):
        for j in range(3):
            scores[i, j] = _binary_quality(
                features[:, 3 * i + j], y, c, counts[c], klog, False
            )
    return scores


def select_groups(scores, sources, classes, width, seed):
    """Use the same available per-class counts for all three rankings."""
    rng = np.random.default_rng(seed)
    priorities = {
        "Random": rng.random(len(scores)),
        "MinIG": scores[:, 0],
        "GroupIG": scores.max(axis=1),
    }
    result = {name: [] for name in priorities}
    for c in range(classes):
        ids = np.flatnonzero(sources == c)
        n = min(max(1, width // classes), np.count_nonzero(scores[ids, 0] > 0))
        for name, priority in priorities.items():
            best = np.argsort(-priority[ids], kind="stable")[:n]
            result[name].extend(ids[best])
    return {name: np.array(sorted(ids), dtype=int) for name, ids in result.items()}


def dictionaries(train, y, val, seed, draws=2000, dilated_width=256):
    """Use one pool of dilated templates for every dilated variant."""
    batch = BatchShapeletTransform(
        n_shapelet_samples=draws, max_shapelets=256, n_jobs=1, random_state=seed
    )
    st = batch.fit_transform(train, y), batch.transform(val)
    yield "Batch", st
    pool = RandomDilatedShapeletTransform(
        max_shapelets=draws, n_jobs=1, random_state=seed
    )
    bank = pool.fit_transform(train, y), pool.transform(val)
    sources = pool.shapelets_[-1]
    if bank[0].shape[1] != 3 * len(sources):
        raise ValueError("Expected three columns per RDST template")
    scores = feature_scores(bank[0], y, sources)
    groups = select_groups(scores, sources, len(np.unique(y)), dilated_width, seed)
    yield "RDST", bank
    for name, ids in groups.items():
        cols = (ids[:, None] * 3 + np.arange(3)).ravel()
        features = tuple(x[:, cols] for x in bank)
        if name == "MinIG":
            yield "MinIG-distance", tuple(x[:, ::3] for x in features)
        yield name, features
        if name == "GroupIG":
            yield (
                "Batch+GroupIG",
                tuple(
                    np.column_stack((a, b)) for a, b in zip(st, features, strict=True)
                ),
            )


def ridge_predictions(train, y, val):
    """Use aeon's default RDST estimator for all representations in this screen."""
    model = make_pipeline(
        StandardScaler(),
        RidgeClassifierCV(alphas=np.logspace(-4, 4, 20)),
    )
    return model.fit(train, y).predict(val)


def main():
    """Compare representations using the pinned RDST classifier and train splits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dilated-width", type=int, choices=(256, 1000), default=256)
    parser.add_argument(
        "--forest",
        action="store_true",
        help="Include Batch with the standard 200-tree Rotation Forest",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1), args.output.open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            ["dataset", "seed", "method", "columns", "accuracy", "balanced"]
        )
        for dataset in (*PANEL, *MULTICLASS):
            X, labels = load_from_ts_file(
                str(args.data / dataset / f"{dataset}_TRAIN.ts")
            )
            y = LabelEncoder().fit_transform(labels)
            for seed in range(3):
                train, val = train_test_split(
                    np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed
                )
                if args.forest:
                    probs, stats = evaluate(
                        "Batch-IG",
                        X[train],
                        y[train],
                        X[val],
                        seed=seed,
                        draws=2000,
                        width=256,
                    )
                    pred = probs.argmax(axis=1)
                    writer.writerow(
                        [
                            dataset,
                            seed,
                            "Batch-RotF",
                            stats["width"],
                            np.mean(pred == y[val]),
                            balanced_accuracy_score(y[val], pred),
                        ]
                    )
                for name, (a, b) in dictionaries(
                    X[train], y[train], X[val], seed, dilated_width=args.dilated_width
                ):
                    pred = ridge_predictions(a, y[train], b)
                    writer.writerow(
                        [
                            dataset,
                            seed,
                            name,
                            a.shape[1],
                            np.mean(pred == y[val]),
                            balanced_accuracy_score(y[val], pred),
                        ]
                    )
                out.flush()


if __name__ == "__main__":
    main()
