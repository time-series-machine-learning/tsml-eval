"""Resample 0 study of supervised dilated shapelets on equal-length UCR data."""

from time import perf_counter

import numpy as np
from aeon.transformations.collection.shapelet_based._dilated_shapelet_transform import (
    dilated_shapelet_transform,
    initialize_shapelet_extraction,
    random_dilated_shapelet_extraction,
)
from numba import njit
from sklearn.linear_model import RidgeClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tsml_eval._wip.shapelet_transform._batch_shapelet_transform import _numba_threads
from tsml_eval._wip.shapelet_transform._quality_study import (
    DILATION_CONTROLS,
    DILATION_DESIGNS,
)
from tsml_eval._wip.shapelet_transform._shapelet_quality import _binary_quality


@njit(cache=True)
def feature_scores(features, y, sources, n_features=3):
    """Score each minimum, location and count against its template source class."""
    counts = np.bincount(y)
    klog = np.zeros(len(y) + 1)
    for i in range(1, len(klog)):
        klog[i] = i * np.log2(i)
    scores = np.empty((len(sources), n_features))
    for i, c in enumerate(sources):
        for j in range(n_features):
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


def ridge_model():
    """Match the pinned aeon RDST classifier."""
    return make_pipeline(
        StandardScaler(), RidgeClassifierCV(alphas=np.logspace(-4, 4, 20))
    )


def point_counts(series_length, mixed):
    """Count sampled values, independently of the stride between them."""
    if series_length < 2:
        raise ValueError("A shapelet needs at least two time points")
    upper = max(2, series_length // 2)
    lengths = {min(11, upper)}
    if mixed:
        lengths.update(n for n in (5, 11, 23, 47) if n <= upper)
    return np.array(sorted(lengths), dtype=np.int_)


def sample_pool(X, y, lengths, dilated, draws, seed, *, sampling="default"):
    """Follow aeon 276368489, changing stride before eligibility and extraction."""
    if sampling != "default" and (
        not dilated or len(lengths) != 1 or not isinstance(X, np.ndarray)
    ):
        raise ValueError(
            "Sampling screen needs equal-length, single-size, dilated data"
        )
    if sampling == "class-balanced":
        # Equal proposal quotas. All cases are still used for scoring the final pool.
        classes = np.unique(y)
        quota, extra = divmod(draws, len(classes))
        if not quota:
            raise ValueError("Need at least one proposal per class")
        pools = []
        for i, label in enumerate(np.random.default_rng(seed).permutation(classes)):
            mask = y == label
            sub_seed = np.random.SeedSequence([seed, int(label), 19])
            pools.append(
                sample_pool(
                    X[mask], y[mask], lengths, True, quota + int(i < extra), sub_seed
                )
            )
        return tuple(
            np.concatenate(parts, axis=0) for parts in zip(*pools, strict=True)
        )
    if sampling not in {"default", "uniform", "dyadic"}:
        raise ValueError(f"Unknown sampling rule {sampling}")
    rng = np.random.default_rng(seed)
    params = list(initialize_shapelet_extraction(X, y, draws, lengths, 0.8, False, rng))
    if sampling in {"uniform", "dyadic"}:
        # Change only proposed strides. Preserve normalisation and length draws.
        limit = int((X.shape[2] - 1) // (lengths[0] - 1))
        choices = (
            np.arange(1, limit + 1, dtype=np.int_)
            if sampling == "uniform"
            else 2 ** np.arange(limit.bit_length(), dtype=np.int_)
        )
        params[3][:] = np.random.default_rng([seed, 41]).choice(choices, size=draws)
        params[-2] = np.unique(params[3])
        params[-1] = len(params[-2])
    if not dilated:
        # Preserve length and normalisation draws. Masks and class-conditioned
        # thresholds must use the actual stride, even in the contiguous control.
        params[3].fill(1)
        params[-2] = np.ones(1, dtype=np.int_)
        params[-1] = 1
    return random_dilated_shapelet_extraction(
        X, y, np.array([5, 10]), 0.5, rng.spawn(params[-1]), *params
    )


def _transform(X, pool):
    if not len(pool[2]) or np.max((pool[2] - 1) * pool[3]) >= min(
        case.shape[1] for case in X
    ):
        raise ValueError("Empty dictionary or template span longer than input")
    values = dilated_shapelet_transform(X, pool)
    if not np.isfinite(values).all():
        np.nan_to_num(values, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return values


def _profile(pool):
    """Keep the joint histogram so length, dilation and span can be recovered."""
    pairs, counts = np.unique(
        np.column_stack((pool[2], pool[3])), axis=0, return_counts=True
    )
    return np.column_stack((pairs, counts)).tolist()


def _fit_arm(train, y, test):
    start = perf_counter()
    model = ridge_model().fit(train, y)
    fit = perf_counter() - start
    start = perf_counter()
    # As in RDSTClassifier, Ridge only supplies hard predictions.
    pred = model.predict(test)
    probs = np.eye(len(model.classes_))[pred]
    return probs, fit, perf_counter() - start


def _evaluate_pool(name, X, y, X_test, draws, width, seed, *, fixed_points=None):
    dilated, mixed = DILATION_DESIGNS[name]
    lengths = point_counts(X.shape[2], mixed)
    if fixed_points is not None:
        if name != "MinIG-Dilated" or fixed_points not in point_counts(
            X.shape[2], True
        ):
            raise ValueError("Invalid fixed point count for the dilated screen")
        lengths = np.array([fixed_points], dtype=np.int_)
    start = perf_counter()
    pool = sample_pool(X, y, lengths, dilated, draws, seed)
    sampled = perf_counter() - start
    start = perf_counter()
    bank = _transform(X, pool)
    train_transform = perf_counter() - start
    start = perf_counter()
    scores = feature_scores(bank, y, pool[-1], 1)
    groups = select_groups(scores, pool[-1], len(np.unique(y)), width, seed)
    selection = perf_counter() - start
    arms = {name: (0, 1, 2)}
    if name == "MinIG-Dilated" and fixed_points is None:
        arms.update(DILATION_CONTROLS)
    stats = dict(
        draws=draws,
        trees=None,
        classifier_type="RidgeClassifierCV",
        template_budget=width,
        series_length=X.shape[2],
        point_counts=lengths.tolist(),
        allow_dilation=dilated,
        candidates=len(pool[2]),
        candidate_histogram=_profile(pool),
        sample_s=sampled,
        bank_s=train_transform,
        selection_s=selection,
    )
    outputs = {}
    for ranking in ("MinIG", "Random"):
        variants = [
            (arm, cols) for arm, cols in arms.items() if arm.startswith(ranking)
        ]
        if not variants:
            continue
        ids = groups[ranking]
        start = perf_counter()
        selected = tuple(a[ids] for a in pool)
        pack = perf_counter() - start
        # Inference sees only the retained templates. Share their triplets
        # between the feature ablations on the same supervised dictionary.
        start = perf_counter()
        test = _transform(X_test, selected)
        transform = perf_counter() - start
        for arm, cols in variants:
            start = perf_counter()
            train_cols = (3 * ids[:, None] + np.asarray(cols)).ravel()
            train = bank[:, train_cols]
            fit_transform = (
                sampled + train_transform + selection + pack + (perf_counter() - start)
            )
            start = perf_counter()
            test_cols = (3 * np.arange(len(ids))[:, None] + np.asarray(cols)).ravel()
            val = test[:, test_cols]
            test_time = transform + (perf_counter() - start)
            probs, fit, predict = _fit_arm(train, y, val)
            outputs[arm] = (
                probs,
                {
                    **stats,
                    "ranking": ranking,
                    "features": list(cols),
                    "width": train.shape[1],
                    "retained": len(ids),
                    "retained_histogram": _profile(selected),
                    "fit_transform_s": fit_transform,
                    "transform_s": test_time,
                    "fit_s": fit_transform + fit,
                    "predict_s": test_time + predict,
                },
            )
            del train, val
    return outputs


def evaluate_dilation(order, X_train, y, X_test, *, draws=10000, width=1000):
    """Compare the four designs with a shared seed on one CPU."""
    X = np.asarray(X_train, dtype=np.float64)
    test = np.asarray(X_test, dtype=np.float64)
    if X.ndim != 3 or test.ndim != 3 or X.shape[1:] != test.shape[1:]:
        raise ValueError("Expected equal-length UCR series")
    if not np.array_equal(np.unique(y), np.arange(len(np.unique(y)))):
        raise ValueError("Expected labels encoded from zero")
    results = {}
    with _numba_threads(1):
        for name in order:
            if name in DILATION_DESIGNS:
                results.update(_evaluate_pool(name, X, y, test, draws, width, 0))
    return results
