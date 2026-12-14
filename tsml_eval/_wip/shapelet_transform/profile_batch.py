"""Time public batch STC transform calls and replay its scoring stages.

Run as a module. The replay is serial, with its own scratch arrays, and verifies
the retained records and training matrix against the production transform.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from numba import config
from threadpoolctl import threadpool_limits

from tsml_eval._wip.shapelet_transform._batch_shapelet_transform import (
    BatchShapeletTransform,
    _draw_candidates,
    _numba_threads,
    _prepare_templates,
    _score_batch,
    _select,
    _template,
)
from tsml_eval._wip.shapelet_transform._shapelet_distance import (
    _batch_distances,
    _channel,
)
from tsml_eval._wip.shapelet_transform._shapelet_quality import _INFORMATION_GAIN

# H1 sizes (cases, channels, time points or ragged, draws, feature cap).
WORKLOADS = {
    "dispatch": (32, 1, 80, 500, 32),
    "matching": (128, 1, 1024, 1000, 128),
    "selection": (1024, 3, 96, 2000, 256),
    "ragged": (128, 4, None, 1000, 128),
}


def workload(cases, channels, length):
    """Generate reproducible four-class motifs with disjoint queries."""
    rng = np.random.default_rng(42)
    motifs = rng.normal(size=(4, 9)) * 2
    labels = np.arange(cases + 128) % 4
    series = []
    for label in labels:
        size = length or int(rng.integers(64, 769))
        x = rng.normal(size=(channels, size))
        pos = rng.integers(size - 8)
        x[0, pos : pos + 9] += motifs[label]
        series.append(x)
    if length:
        series = np.stack(series)
    return series[:cases], labels[:cases], series[cases:]


@_numba_threads(1)
def replay(X, y, model, expected):
    """Measure elapsed seconds for a default IG fit on the same draws."""
    if (
        model.quality_measure != "information_gain"
        or model.exclude_source
        or model._min_shapelet_length != 3
        or model.max_shapelet_length is not None
        or model.time_limit_in_minutes
        or not isinstance(model.random_state, int)
    ):
        raise ValueError("Replay requires standard seeded, fixed-count IG settings")
    y = np.searchsorted(model.classes_, y)
    values, offsets = model._pack_collection(X)
    channels = model.n_channels_
    batch = model.batch_size
    per_class = model._max_shapelets // model.n_classes_
    capacity = min(model.n_shapelet_samples_, per_class * model.n_classes_ + batch)
    candidates = np.empty((capacity, 4), dtype=np.int64)
    scores = np.empty(capacity)
    cache = np.empty((capacity, len(y)))
    slots = np.arange(capacity, dtype=np.int64)
    step = min(batch, model.execution_batch_size or batch, capacity)
    scratch = np.empty((step, len(y)))
    kept = 0
    rng = np.random.RandomState(model.random_state)
    times = defaultdict(float)
    for first in range(0, model.n_shapelet_samples_, batch):
        start = perf_counter()
        n = min(batch, model.n_shapelet_samples_ - first)
        draws = rng.random_sample((n, 3))
        ids = slots[kept : kept + n]
        _draw_candidates(
            offsets,
            channels,
            draws,
            first,
            model._min_shapelet_length,
            model._max_shapelet_length,
            candidates,
            ids,
        )
        times["prepare"] += perf_counter() - start
        for offset in range(0, n, step):
            start = perf_counter()
            block = ids[offset : offset + step]
            packed = _prepare_templates(values, offsets, channels, candidates, block)
            rows = scratch[: len(block)]
            times["prepare"] += perf_counter() - start
            start = perf_counter()
            _batch_distances(values, offsets, channels, *packed, rows.T)
            times["match"] += perf_counter() - start
            start = perf_counter()
            _score_batch(
                rows,
                candidates,
                block,
                y,
                model._class_counts,
                model._klog,
                _INFORMATION_GAIN,
                False,
                scores,
                cache,
            )
            times["score"] += perf_counter() - start
        start = perf_counter()
        kept = _select(
            candidates,
            scores,
            slots,
            kept + n,
            y,
            model.n_classes_,
            per_class,
            model.remove_self_similar,
        )
        times["select"] += perf_counter() - start

    # Mirror final deduplication. Leave validation outside all timed regions.
    keys = set()
    columns = []
    for slot in slots[:kept]:
        case, length, pos, channel = candidates[slot]
        series = _channel(values, offsets, channels, case, channel)
        template, _ = _template(series, pos, length)
        key = (channel, template.tobytes())
        if key in keys:
            continue
        keys.add(key)
        record = model.shapelets[len(columns)]
        np.testing.assert_array_equal(template, record[7])
        np.testing.assert_array_equal(
            (scores[slot], length, pos, channel, case, y[case]), record[:6]
        )
        columns.append(slot)
    np.testing.assert_array_equal(cache[columns].T, expected)
    return dict(times)


def run(name, workers, repeats, cap, execution_batch_size=None):
    """Measure warm elapsed seconds and require exact inter-worker parity."""
    n, channels, length, draws, width = WORKLOADS[name]
    X, y, query = workload(n, channels, length)
    params = dict(
        n_shapelet_samples=min(draws, cap),
        max_shapelets=width,
        random_state=42,
        execution_batch_size=execution_batch_size,
    )
    times = {}
    baseline = None
    for repeat in range(repeats):
        for p in workers if repeat % 2 == 0 else workers[::-1]:
            model = BatchShapeletTransform(n_jobs=p, **params)
            start = perf_counter()
            train = model.fit_transform(X, y)
            fit_time = perf_counter() - start
            start = perf_counter()
            test = model.transform(query)
            transform_time = perf_counter() - start
            times.setdefault(p, []).append([fit_time, transform_time])
            records = [s[:7] for s in model.shapelets]
            templates = [s[7] for s in model.shapelets]
            if baseline is None:
                baseline = records, train, test, templates
                stages = replay(X, y, model, train)
            else:
                np.testing.assert_array_equal(records, baseline[0])
                np.testing.assert_array_equal(train, baseline[1])
                np.testing.assert_array_equal(test, baseline[2])
                for values, expected in zip(templates, baseline[3], strict=True):
                    np.testing.assert_array_equal(values, expected)
    return {
        "workload": name,
        "draws": model.n_shapelet_samples_,
        "batch_size": model.batch_size,
        "execution_batch_size": execution_batch_size,
        "width": train.shape[1],
        "stage_wall_s": stages,
        "fit_transform_and_test_s": times,
    }


def main():
    """Run H1 on the CPUs available to this process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--draw-cap", type=int, default=2000)
    parser.add_argument(
        "--execution-batch-size", type=int, help="Separate matching and scoring"
    )
    args = parser.parse_args()
    affinity = psutil.Process().cpu_affinity()
    limit = min(len(affinity), config.NUMBA_NUM_THREADS)
    workers = [p for p in args.workers if 0 < p <= limit]
    if not workers or args.repeats < 1 or args.draw_cap < 1:
        parser.error("Need available workers and positive repeats and draws")
    if args.execution_batch_size is not None and args.execution_batch_size < 1:
        parser.error("Execution batch size must be positive")
    with threadpool_limits(limits=1, user_api="blas"), args.output.open("x") as f:
        start = perf_counter()
        X, y, test = workload(16, 1, 24)
        for p in workers:
            model = BatchShapeletTransform(
                n_shapelet_samples=21,
                max_shapelets=8,
                n_jobs=p,
                random_state=42,
                execution_batch_size=args.execution_batch_size,
            )
            replay(X, y, model, model.fit_transform(X, y))
            model.transform(test)
        print(
            json.dumps({"affinity": affinity, "warm_up_s": perf_counter() - start}),
            file=f,
            flush=True,
        )
        for name in WORKLOADS:
            row = run(
                name, workers, args.repeats, args.draw_cap, args.execution_batch_size
            )
            print(json.dumps(row), file=f, flush=True)


if __name__ == "__main__":
    main()
