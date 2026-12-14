"""Replay selection on frozen candidate banks and isolate forest input width."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from aeon.base._base import _clone_estimator
from aeon.classification.sklearn import RotationForestClassifier
from aeon.datasets import load_from_ts_file
from numba import njit
from numba.typed import List
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

from tsml_eval._wip.shapelet_transform import FixedRandomShapeletTransform
from tsml_eval._wip.shapelet_transform._batch_shapelet_transform import (
    _draw_candidates,
    _numba_threads,
    _score_fused,
    _select,
    _template,
)
from tsml_eval._wip.shapelet_transform._shapelet_quality import _INFORMATION_GAIN
from tsml_eval._wip.shapelet_transform.screen import PANEL

_merge = FixedRandomShapeletTransform._merge_shapelets
_prune = FixedRandomShapeletTransform._remove_self_similar_shapelets


@njit(cache=True)
def _heap_ids(coords, scores, labels, classes, quota, batch, score_order):
    """Replay Fixed's heap and overlap pass, using the draw ID as cache index."""
    saturated = 0
    heaps = List()
    for _ in range(classes):
        heaps.append(List([List([-1.0] * 7)]))
    for first in range(0, len(coords), batch):
        records = List()
        for i in range(first, min(first + batch, len(coords))):
            case, length, pos, channel = coords[i]
            records.append(
                List(
                    [
                        scores[i],
                        float(length),
                        float(pos),
                        float(channel),
                        float(case),
                        float(labels[case]),
                        float(i),
                    ]
                )
            )
        for c in range(classes):
            heap = heaps[c]
            _merge(heap, records, quota, c)
            if len(heap) == quota:
                saturated += 1
            if score_order:
                # Change only traversal, preserving the pairwise preference
                # for higher scores and then shorter lengths.
                lengths = np.array([s[1] for s in heap])
                quality = np.array([s[0] for s in heap])
                order = np.argsort(lengths, kind="mergesort")
                order = order[np.argsort(-quality[order], kind="mergesort")]
                heap = List([heap[i] for i in order])
            keep = _prune(heap)
            survivors = List()
            for i in range(len(heap)):
                if keep[i]:
                    survivors.append(heap[i])
            heaps[c] = survivors
    return [int(s[6]) for heap in heaps for s in heap if s[0] > 0], saturated


def _greedy_ids(coords, scores, labels, classes, quota, batch, *, cap_first=False):
    """Vary only whether the stable ranking is truncated before overlap checks."""
    slots = np.empty(len(coords), dtype=np.int64)
    kept = 0
    for first in range(0, len(coords), batch):
        new = np.arange(first, min(first + batch, len(coords)))
        size = kept + len(new)
        slots[kept:size] = new
        if cap_first:
            ranked = slots[:size][np.argsort(-scores[slots[:size]], kind="stable")]
            source = labels[coords[ranked, 0]]
            limited = np.concatenate(
                [ranked[source == c][:quota] for c in range(classes)]
            )
            size = len(limited)
            slots[:size] = limited
        kept = _select(coords, scores, slots, size, labels, classes, quota, True)
    return slots[:kept].copy()


def _unique(X, coords, ids):
    seen = set()
    result = []
    for i in ids:
        case, length, pos, channel = coords[i]
        values, _ = _template(X[case, channel], pos, length)
        key = (channel, values.tobytes())
        if key not in seen:
            result.append(i)
            seen.add(key)
    return np.asarray(result, dtype=np.int64)


def replay_bank(X, y, stream, draws=10000, batch=100, seed=0):
    """Score a single candidate stream once, then rerun selection on the same rows."""
    model = FixedRandomShapeletTransform()
    labels = model._set_fit_attributes(X, y)
    values, offsets = model._pack_collection(X)
    rng = np.random.RandomState(seed)
    coords = np.empty((draws, 4), dtype=np.int64)
    ids = np.arange(draws)
    if stream == "fixed":
        child = np.random.RandomState()
        for i in ids:
            child.seed(rng.randint(np.iinfo(np.int32).max))
            coords[i] = model._sample_shapelet(offsets, child, i)
    elif stream == "batch":
        _draw_candidates(
            offsets,
            model.n_channels_,
            rng.random_sample((draws, 3)),
            0,
            model._min_shapelet_length,
            model._max_shapelet_length,
            coords,
            ids,
        )
    else:
        raise ValueError(stream)
    scores = np.empty(draws)
    distances = np.empty((draws, len(y)))
    with _numba_threads(1):
        _score_fused(
            values,
            offsets,
            model.n_channels_,
            coords,
            ids,
            labels,
            model._class_counts,
            model._klog,
            _INFORMATION_GAIN,
            False,
            scores,
            distances,
        )
    params = (labels, model.n_classes_, model._max_shapelets // model.n_classes_, batch)
    rounded = scores.round(8)
    heap, saturated = _heap_ids(coords, rounded, *params, False)
    ordered, _ = _heap_ids(coords, rounded, *params, True)
    limited = _greedy_ids(coords, rounded, *params, cap_first=True)
    greedy = _greedy_ids(coords, rounded, *params)
    raw = _greedy_ids(coords, scores, *params)
    unique = _unique(X, coords, raw)
    counts = dict(
        heap=len(_unique(X, coords, heap)),
        saturated=saturated,
        ordered=len(_unique(X, coords, ordered)),
        cap_first=len(_unique(X, coords, limited)),
        greedy_rounded=len(_unique(X, coords, greedy)),
        greedy=len(unique),
        duplicates=len(raw) - len(unique),
    )
    return counts, distances[unique].T


def time_forest(X, y, width, trees=30, repeats=3):
    """Paired timing of the same batch dictionary with and without tail columns."""
    if width >= X.shape[1]:
        return {}
    full = np.ascontiguousarray(X)
    narrow = np.ascontiguousarray(X[:, :width])
    conditions = [("full_s", full), ("narrow_s", narrow)]
    times = {key: [] for key, _ in conditions}
    for seed in range(repeats):
        for key, features in conditions if seed % 2 == 0 else reversed(conditions):
            forest = _clone_estimator(
                RotationForestClassifier(n_estimators=trees), seed
            )
            start = perf_counter()
            forest.fit(features, y)
            times[key].append(perf_counter() - start)
    return {key: float(np.median(t)) for key, t in times.items()}


def main():
    """Run a training-only diagnostic, defaulting to the original pilot panel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--datasets", nargs="+", default=PANEL)
    parser.add_argument("--skip-forest", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1), args.output.open("x", newline="") as f:
        fields = [
            "dataset",
            "stream",
            "heap",
            "saturated",
            "ordered",
            "cap_first",
            "greedy_rounded",
            "greedy",
            "duplicates",
            "full_s",
            "narrow_s",
        ]
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for dataset in args.datasets:
            X, y = load_from_ts_file(str(args.data / dataset / f"{dataset}_TRAIN.ts"))
            y = LabelEncoder().fit_transform(y)
            fixed, _ = replay_bank(X, y, "fixed")
            batch, features = replay_bank(X, y, "batch")
            timings = (
                {} if args.skip_forest else time_forest(features, y, fixed["heap"])
            )
            writer.writerow(dict(dataset=dataset, stream="fixed", **fixed))
            writer.writerow(dict(dataset=dataset, stream="batch", **batch, **timings))
            f.flush()


if __name__ == "__main__":
    main()
