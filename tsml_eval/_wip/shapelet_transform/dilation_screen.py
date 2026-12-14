"""Run the four dilation and length designs on the supervised pilot train splits."""

import argparse
import json
from pathlib import Path

import numpy as np
from aeon.datasets import load_from_ts_file
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

from tsml_eval._wip.shapelet_transform._batch_shapelet_transform import _numba_threads
from tsml_eval._wip.shapelet_transform._quality_study import DILATION_DESIGNS
from tsml_eval._wip.shapelet_transform.dilation import _evaluate_pool, point_counts
from tsml_eval._wip.shapelet_transform.screen import PANEL
from tsml_eval._wip.shapelet_transform.supervised_screen import MULTICLASS


def main():
    """Use the same 2,000-draw training splits as the first supervised pilot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--single-lengths",
        action="store_true",
        help="Fit each point count separately where all four fit",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1), _numba_threads(1), args.output.open("x") as out:
        for dataset in (*PANEL, *MULTICLASS):
            X, labels = load_from_ts_file(
                str(args.data / dataset / f"{dataset}_TRAIN.ts")
            )
            designs = [(name, None) for name in DILATION_DESIGNS]
            if args.single_lengths:
                points = point_counts(X.shape[2], True)
                if len(points) != 4:
                    continue
                designs = [("MinIG-Dilated", int(k)) for k in points]
            y = LabelEncoder().fit_transform(labels)
            for seed in range(3):
                train, val = train_test_split(
                    np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed
                )
                for design, fixed in designs:
                    runs = _evaluate_pool(
                        design,
                        X[train],
                        y[train],
                        X[val],
                        2000,
                        1000,
                        seed,
                        fixed_points=fixed,
                    )
                    for name, (probabilities, metrics) in runs.items():
                        pred = probabilities.argmax(axis=1)
                        metrics.update(
                            dataset=dataset,
                            seed=seed,
                            method=name,
                            accuracy=np.mean(pred == y[val]),
                            balanced=balanced_accuracy_score(y[val], pred),
                        )
                        out.write(json.dumps(metrics, allow_nan=False) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
