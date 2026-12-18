"""Run the dilation follow-up with a fresh resident-memory peak per method."""

import gc
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from numba.typed import List
from threadpoolctl import threadpool_limits

from tsml_eval._wip.shapelet_transform import dilation
from tsml_eval._wip.shapelet_transform._batch_shapelet_transform import _numba_threads
from tsml_eval._wip.shapelet_transform._quality_study import CONFIRM_ARMS


def _reset_peak():
    """Linux clear_refs mode 5 resets only this process's RSS high-water mark."""
    if sys.platform == "linux":
        try:
            Path("/proc/self/clear_refs").write_text("5\n", encoding="ascii")
            return True
        except OSError:
            pass
    return False


def _peak_bytes():
    if sys.platform == "linux":
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
        raise RuntimeError("Missing Linux resident-memory high-water mark")
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _cases(X):
    """Convert ragged cases in the worker, after crossing the process boundary."""
    if isinstance(X, np.ndarray) and X.ndim == 3:
        return np.ascontiguousarray(X, dtype=np.float64)
    return List([np.ascontiguousarray(case, dtype=np.float64) for case in X])


def _pad_test(X, test):
    """Extend only test cases shorter than the training minimum."""
    shortest = min(case.shape[-1] for case in X)
    channels = X[0].shape[0]
    if any(
        case.ndim != 2 or case.shape[0] != channels or not case.shape[1]
        for collection in (X, test)
        for case in collection
    ):
        raise ValueError("Expected nonempty cases with matching channel counts")
    padded = sum(case.shape[-1] < shortest for case in test)
    if padded:
        test = [
            np.pad(case, ((0, 0), (0, shortest - case.shape[1])), mode="edge")
            if case.shape[1] < shortest
            else case
            for case in test
        ]
    return test, padded


def _prepare_cases(X, test):
    test, padded = _pad_test(X, test)
    return _cases(X), _cases(test), padded


def _evaluate(name, X, y, test, seed, draws, width, *, sampling="default"):
    """Regenerate the same seeded dictionary independently for each method."""
    if name not in CONFIRM_ARMS:
        raise ValueError(f"Unknown dilation comparison {name}")
    dilated = name != "MinIG-Count-Contiguous"
    supervised = name != "RDST"
    features = [0, 2] if name.startswith("MinIG-Count") else [0, 1, 2]
    shortest = min(case.shape[1] for case in X)
    lengths = dilation.point_counts(shortest, False)

    initial = psutil.Process().memory_info().rss
    fit_reset = _reset_peak()
    start = perf_counter()
    pool = dilation.sample_pool(X, y, lengths, dilated, draws, seed, sampling=sampling)
    sampled = perf_counter() - start
    start = perf_counter()
    train = dilation._transform(X, pool)
    bank_time = perf_counter() - start
    selection = 0.0
    selected = pool
    if supervised:
        start = perf_counter()
        scores = dilation.feature_scores(train, y, pool[-1], 1)
        ids = dilation.select_groups(scores, pool[-1], len(np.unique(y)), width, seed)[
            "MinIG"
        ]
        selected = tuple(a[ids] for a in pool)
        train = train[:, (3 * ids[:, None] + features).ravel()]
        selection = perf_counter() - start

    fit_transform = sampled + bank_time + selection
    start = perf_counter()
    model = dilation.ridge_model().fit(train, y)
    fit_time = fit_transform + (perf_counter() - start)
    fit_peak = _peak_bytes()
    n_features = train.shape[1]
    del train
    candidates = dilation._profile(pool)
    del pool

    predict_reset = _reset_peak()
    start = perf_counter()
    values = dilation._transform(test, selected)
    if len(features) == 2:
        indices = (3 * np.arange(len(selected[2]))[:, None] + features).ravel()
        values = values[:, indices]
    transform = perf_counter() - start
    probs = np.eye(len(model.classes_))[model.predict(values)]
    predict = perf_counter() - start
    predict_peak = _peak_bytes()

    return probs, dict(
        draws=draws,
        trees=None,
        classifier_type="RidgeClassifierCV",
        template_budget=width if supervised else draws,
        series_length=shortest,
        n_channels=X[0].shape[0],
        point_counts=lengths.tolist(),
        allow_dilation=dilated,
        candidates=sum(n for _, _, n in candidates),
        candidate_histogram=candidates,
        sample_s=sampled,
        bank_s=bank_time,
        selection_s=selection,
        ranking="MinIG" if supervised else "All",
        features=features,
        width=n_features,
        retained=len(selected[2]),
        retained_histogram=dilation._profile(selected),
        fit_transform_s=fit_transform,
        transform_s=transform,
        fit_s=fit_time,
        predict_s=predict,
        baseline_rss_bytes=initial,
        fit_peak_rss_bytes=fit_peak,
        fit_memory_bytes=max(0, fit_peak - initial),
        predict_peak_rss_bytes=predict_peak if predict_reset else None,
        peak_rss_bytes=max(fit_peak, predict_peak),
        rss_scope="phase" if fit_reset and predict_reset else "worker",
    )


def _worker(name, X, y, test, seed, draws, width):
    with threadpool_limits(limits=1), _numba_threads(1):
        X, test, padded = _prepare_cases(X, test)
        warm = np.random.default_rng(1).normal(size=(16, X[0].shape[0], 24))
        if not isinstance(X, np.ndarray):
            warm = _cases(list(warm))
        _evaluate(name, warm, np.arange(16) % 2, warm[:4], seed, 30, 10)
        gc.collect()
        probs, stats = _evaluate(name, X, y, test, seed, draws, width)
        stats["padded_test_cases"] = padded
        return probs, stats


def run_isolated(name, X, y, test, seed, *, draws=10000, width=1000):
    """Run sequentially on the allocated CPU, without reusing a previous heap."""
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        return executor.submit(_worker, name, X, y, test, seed, draws, width).result()


def _step_worker(
    name,
    X,
    y,
    test,
    draws,
    trees,
    cache_dir=None,
    seed=0,
    train_estimate=False,
    export=None,
    extra_heads=(),
):
    from tsml_eval._wip.shapelet_transform.compare import evaluate

    # BatchShapeletTransform acquires aeon's non-reentrant Numba lock itself.
    with threadpool_limits(limits=1):
        test, padded = _pad_test(X, test)
        warm = np.random.default_rng(1).normal(size=(16, X[0].shape[0], 48))
        evaluate(
            name,
            warm,
            np.arange(16) % 2,
            warm[:4],
            draws=50,
            trees=2,
            stc_steps=True,
            train_estimate=train_estimate,
            extra_heads=extra_heads,
        )
        gc.collect()
        probs, stats = evaluate(
            name,
            X,
            y,
            test,
            draws=draws,
            trees=trees,
            stc_steps=True,
            cache_dir=cache_dir,
            seed=seed,
            train_estimate=train_estimate,
            export=export,
            extra_heads=extra_heads,
        )
        stats["padded_test_cases"] = padded
        return probs, stats


def run_step(
    name,
    X,
    y,
    test,
    *,
    draws=10000,
    trees=200,
    cache_dir=None,
    seed=0,
    train_estimate=False,
    export=None,
    extra_heads=(),
):
    """Measure each structured STC in its own warmed process with the split seed."""
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        return executor.submit(
            _step_worker,
            name,
            X,
            y,
            test,
            draws,
            trees,
            cache_dir,
            seed,
            train_estimate,
            export,
            extra_heads,
        ).result()
