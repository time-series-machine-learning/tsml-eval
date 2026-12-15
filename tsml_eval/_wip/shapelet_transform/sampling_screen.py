"""Compare candidate sampling in UCR training folds or on the supplied split."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from aeon.datasets import load_from_ts_file
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

from tsml_eval._wip.shapelet_transform import confirmation
from tsml_eval._wip.shapelet_transform._batch_shapelet_transform import _numba_threads
from tsml_eval._wip.shapelet_transform.screen import PANEL
from tsml_eval._wip.shapelet_transform.supervised_screen import MULTICLASS
from tsml_eval.utils.datasets import load_experiment_data

STRATEGIES = ("default", "uniform", "dyadic", "class-balanced")


def _splits(data, name, supplied):
    if supplied:
        X, labels, test, truth, _ = load_experiment_data(str(data), name, 0, False)
        encoder = LabelEncoder().fit(labels)
        yield 0, X, encoder.transform(labels), test, encoder.transform(truth)
    else:
        X, labels = load_from_ts_file(str(data / name / f"{name}_TRAIN.ts"))
        y = LabelEncoder().fit_transform(labels)
        for seed in range(3):
            train, val = train_test_split(
                np.arange(len(y)), stratify=y, test_size=0.2, random_state=seed
            )
            yield seed, X[train], y[train], X[val], y[val]


def _dataset(job):
    data, name, supplied, draws, order_seed = job
    rng = np.random.default_rng(order_seed)
    results = []
    with threadpool_limits(limits=1), _numba_threads(1):
        warm = rng.normal(size=(24, 1, 48))
        for policy in STRATEGIES:
            confirmation._evaluate(
                "MinIG-Count",
                warm,
                np.arange(24) % 3,
                warm[:4],
                0,
                100,
                12,
                sampling=policy,
            )
        for seed, X, y, test, truth in _splits(data, name, supplied):
            for policy in rng.permutation(STRATEGIES):
                probs, info = confirmation._evaluate(
                    "MinIG-Count", X, y, test, seed, draws, 1000, sampling=policy
                )
                pred = probs.argmax(axis=1)
                results.append(
                    dict(
                        dataset=name,
                        seed=seed,
                        policy=str(policy),
                        draws=draws,
                        candidates=info["candidates"],
                        retained=info["retained"],
                        accuracy=float(np.mean(pred == truth)),
                        balanced=float(balanced_accuracy_score(truth, pred)),
                        fit_s=info["fit_s"],
                        predict_s=info["predict_s"],
                        total_s=info["fit_s"] + info["predict_s"],
                    )
                )
    return results


def run(data, output, *, draws=10000, supplied_list=None, workers=1):
    """Use three training folds unless a list for the supplied split is given."""
    panel = (
        (*PANEL, *MULTICLASS)
        if supplied_list is None
        else supplied_list.read_text().split()
    )
    jobs = [
        (data, name, supplied_list is not None, draws, 372 + i)
        for i, name in enumerate(panel)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool, output.open("x") as out:
        for rows in pool.map(_dataset, jobs):
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--supplied-list", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(
        args.data,
        args.output,
        draws=args.draws,
        supplied_list=args.supplied_list,
        workers=args.workers,
    )
