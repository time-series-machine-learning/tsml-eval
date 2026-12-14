"""Training-only pilot of supervised selection on dilated shapelet features."""

import argparse
import csv
from pathlib import Path

import numpy as np
from aeon.datasets import load_from_ts_file
from aeon.transformations.collection.shapelet_based import (
    RandomDilatedShapeletTransform,
)
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

from tsml_eval._wip.shapelet_transform import BatchShapeletTransform
from tsml_eval._wip.shapelet_transform.dilation import (
    feature_scores,
    select_groups,
    ridge_model,
)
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
    """Use the same Ridge reference for each representation."""
    return ridge_model().fit(train, y).predict(val)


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
