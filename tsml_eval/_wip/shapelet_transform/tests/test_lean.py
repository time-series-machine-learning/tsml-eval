"""Tests for the low-memory path and scoring on a sample of the cases."""

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import _class_floor, _probability_heads
from tsml_eval._wip.shapelet_transform._class_floor import (
    ClassFloorTransform,
    _score_rows,
)
from tsml_eval._wip.shapelet_transform._probability_heads import ProbabilityHead
from tsml_eval._wip.shapelet_transform._quality_study import (
    CHECKPOINT_THREE_ARMS,
    CHECKPOINT_THREE_LEAN_ARMS,
)
from tsml_eval._wip.shapelet_transform._simple_rotation_forest import (
    SimpleRotationForest,
)
from tsml_eval._wip.shapelet_transform.pooling import QUALITY_MEASURES, _fast_score


def _data(n=90, m=40, classes=3, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % classes
    X = rng.normal(size=(n, 1, m))
    X[np.arange(n), 0, 8 + 9 * y] += 4
    return X, y


ARGS = {"n_shapelet_samples": 600, "hilbert": True, "diff": True, "min_per_class": 20}


@pytest.mark.parametrize("cache_cases", [1000, 10])
def test_lean_transform_matches(monkeypatch, cache_cases):
    monkeypatch.setattr(_class_floor, "CACHE_CASES", cache_cases)
    monkeypatch.setattr(_class_floor, "BLOCK_CASES", 32)
    X, y = _data()
    full, lean = ClassFloorTransform(**ARGS), ClassFloorTransform(lean=True, **ARGS)
    A, B = full.fit_transform(X, y), lean.fit_transform(X, y)
    assert B.dtype == np.float32
    assert lean.pool_stats_["features_cached"] == (cache_cases == 1000)
    np.testing.assert_array_equal(full.draw_ids_, lean.draw_ids_)
    np.testing.assert_array_equal(A.astype(np.float32), B)
    test, _ = _data(seed=1)
    np.testing.assert_array_equal(
        full.transform(test).astype(np.float32), lean.transform(test)
    )


def test_batch_size_leaves_the_result_unchanged(monkeypatch):
    X, y = _data()
    fits = []
    # 450 features per batch is the smallest batch, 100, for 90 cases.
    for features in (450, 27_000, 500_000):
        monkeypatch.setattr(_class_floor, "BATCH_FEATURES", features)
        # A floor above the quota draws extra candidates, scored in chunks.
        t = ClassFloorTransform(lean=True, **{**ARGS, "min_per_class": 350})
        fits.append((t, t.fit_transform(X, y)))
    assert [t.batch_size for t, _ in fits] == [100, 300, 2500]
    for t, features in fits[1:]:
        assert t.n_shapelet_samples_ == fits[0][0].n_shapelet_samples_ > 600
        np.testing.assert_array_equal(t.draw_ids_, fits[0][0].draw_ids_)
        np.testing.assert_array_equal(features, fits[0][1])


def test_score_rows_shares_cases_between_classes():
    y = np.repeat([0, 1, 2], [5, 200, 300])
    rows = _score_rows(y, 105, 0)
    assert len(np.unique(rows)) == 105
    np.testing.assert_array_equal(np.bincount(y[rows]), [5, 50, 50])
    np.testing.assert_array_equal(rows, _score_rows(y, 105, 0))


def test_score_cases():
    X, y = _data(n=120)
    whole = ClassFloorTransform(lean=True, **ARGS)
    unused = ClassFloorTransform(lean=True, score_cases=120, **ARGS)
    np.testing.assert_array_equal(whole.fit_transform(X, y), unused.fit_transform(X, y))
    sampled = ClassFloorTransform(lean=True, score_cases=30, **ARGS)
    A = sampled.fit_transform(X, y)
    assert A.shape == (120, 2 * len(sampled.shapelets))
    assert sampled.pool_stats_["score_cases"] == 30
    assert sampled.proposal_sha256_ == whole.proposal_sha256_
    # Shapelets still come from cases outside the sample.
    assert {s[4] for s in sampled.shapelets} - set(sampled._rows)
    np.testing.assert_array_equal(A, sampled.transform(X))


def test_sampled_scores_match_a_fit_on_those_cases():
    """The kernel scores a candidate on the rows alone."""
    X, y = _data(n=60)
    rows = np.arange(0, 60, 2)
    values, offsets = ClassFloorTransform._pack_collection(X)
    small, small_offsets = ClassFloorTransform._pack_collection(X[rows])
    k, size = 11, 12
    picks = np.arange(size)
    results = []
    for data, bounds, labels, case, use in (
        (values, offsets, y, rows[picks], rows),
        (small, small_offsets, y[rows], picks, np.arange(len(rows))),
    ):
        candidates = np.column_stack(
            (case, np.full(size, k), 5 + picks, np.zeros(size, dtype=int))
        ).astype(np.int64)
        scores, cutoffs = np.empty(size), np.empty(size)
        counts = np.bincount(labels[use])
        n = np.arange(len(use) + 1)
        klog = np.where(n > 0, n * np.log2(np.maximum(n, 1)), 0.0)
        _fast_score(
            data,
            bounds,
            1,
            candidates,
            picks,
            labels,
            counts,
            klog,
            scores,
            np.empty((0, len(labels))),
            np.ones(size, dtype=np.int64),
            picks % 2 == 0,
            case,
            np.linspace(0.1, 0.9, size),
            True,
            cutoffs,
            np.empty((0, len(labels))),
            np.zeros(size, dtype=bool),
            QUALITY_MEASURES["binary_f"],
            True,
            use,
        )
        results.append((scores, cutoffs))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    np.testing.assert_array_equal(results[0][1], results[1][1])


def test_score_cases_needs_lean_and_enough_cases():
    X, y = _data()
    for args in (
        {"score_cases": 50},
        {"score_cases": 5, "lean": True},
        {"score_cases": 50, "lean": True, "stopping": "loo"},
    ):
        with pytest.raises(ValueError, match="score_cases"):
            ClassFloorTransform(**args, **ARGS).fit(X, y)


@pytest.mark.parametrize("n, p, k", [(300, 40, 3), (300, 41, 2), (60, 200, 3)])
def test_ridge_in_blocks_matches(monkeypatch, n, p, k):
    monkeypatch.setattr(_probability_heads, "BLOCK", 37)
    rng = np.random.default_rng(0)
    y = np.arange(n) % k
    X = rng.normal(3, 2, size=(n, p))
    X[:, :3] += y[:, None]
    X[:, 5] = 0.25  # A constant feature is dropped by both.
    X = X.astype(np.float32)
    full, lean = ProbabilityHead(), ProbabilityHead()
    A = full.fit_predict_proba(X.astype(np.float64), y)
    B = lean.fit_predict_proba(X, y)
    assert full.model_.lambda_ == lean.model_.lambda_
    np.testing.assert_array_equal(full.model_.mask_, lean.model_.mask_)
    np.testing.assert_allclose(A, B, atol=2e-3)
    Z = rng.normal(3, 2, size=(100, p)).astype(np.float32)
    np.testing.assert_allclose(
        full.predict_proba(Z.astype(np.float64)), lean.predict_proba(Z), atol=2e-3
    )


def test_forest_float32_matches():
    rng = np.random.default_rng(0)
    y = np.arange(500) % 3
    X = rng.normal(size=(500, 30))
    X[:, :5] += y[:, None]
    X = X.astype(np.float32)
    test = rng.normal(size=(1500, 30)).astype(np.float32)
    a, b = (SimpleRotationForest(n_estimators=10, random_state=0) for _ in range(2))
    A = a.fit_predict_proba(X.astype(np.float64), y)
    B = b.fit_predict_proba(X, y)
    assert np.mean(A.argmax(1) == B.argmax(1)) > 0.97
    p, q = a.predict_proba(test.astype(np.float64)), b.predict_proba(test)
    assert np.mean(p.argmax(1) == q.argmax(1)) > 0.97
    np.testing.assert_allclose(q.sum(axis=1), 1)


def test_lean_arms_change_only_the_implementation_or_the_sample():
    base = CHECKPOINT_THREE_ARMS["STC-C3-Diff-Hilbert"]
    sizes = []
    for name in CHECKPOINT_THREE_LEAN_ARMS:
        config = dict(CHECKPOINT_THREE_ARMS[name])
        assert config.pop("lean") is True
        sizes.append(config.pop("score_cases", None))
        assert config == base
    assert sizes == [None, 1000, 500]
