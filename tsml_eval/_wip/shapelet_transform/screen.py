"""Small training-only Phase 2 pilot, separate from the Hali test results."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from aeon.datasets import load_from_ts_file
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

from tsml_eval._wip.shapelet_transform.compare import SELECTORS, evaluate

# Small local panel with both binary and multiclass problems.
PANEL = (
    "Chinatown",
    "SmoothSubspace",
    "ECG200",
    "GunPoint",
    "ItalyPowerDemand",
    "ShapeletSim",
    "Coffee",
    "SyntheticControl",
)


def run(data, output):
    """Use three paired 80/20 splits within each official training partition."""
    warm = np.random.default_rng(1).normal(size=(16, 1, 24))
    for name in SELECTORS:
        evaluate(name, warm, np.arange(16) % 2, warm[:4], draws=30, trees=2)
    rng = np.random.default_rng(42)
    with output.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "split",
                "selector",
                "accuracy",
                "balanced_accuracy",
                "width",
                "transform_s",
                "total_s",
            ]
        )
        for dataset in PANEL:
            start = perf_counter()
            X, labels = load_from_ts_file(str(data / dataset / f"{dataset}_TRAIN.ts"))
            y = LabelEncoder().fit_transform(labels)
            for seed in range(3):
                train, val = train_test_split(
                    np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed
                )
                for name in rng.permutation(list(SELECTORS)):
                    probs, stats = evaluate(
                        name,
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
                            name,
                            np.mean(pred == y[val]),
                            balanced_accuracy_score(y[val], pred),
                            stats["width"],
                            stats["fit_transform_s"] + stats["transform_s"],
                            stats["fit_s"] + stats["predict_s"],
                        ]
                    )
                f.flush()
            print(dataset, round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.data, args.output)
