"""Regression tests for the post-deduplication class minimum."""

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import compare, pooling
from tsml_eval._wip.shapelet_transform._class_floor import BASE, ClassFloorTransform
from tsml_eval._wip.shapelet_transform._quality_study import CLASS_FLOOR
from tsml_eval._wip.shapelet_transform.occurrence import dictionary_digest
from tsml_eval._wip.shapelet_transform.pooling import PoolingTransform


@pytest.mark.parametrize("minimum", [1, 20])
def test_paired_floor(monkeypatch, minimum):
    # Put the reference transform on the class floor's kernel, so equality is exact.
    monkeypatch.setattr(pooling._PoolState, "fast", True)
    monkeypatch.setattr(PoolingTransform, "_fast_kernel", True)
    X = np.random.default_rng(8).normal(size=(30, 2, 70))
    y = np.repeat(["a", "c", "z"], [22, 7, 1])
    ref = PoolingTransform(BASE, n_shapelet_samples=180)
    original = ref.fit_transform(X, y)
    m = ClassFloorTransform(n_shapelet_samples=180, min_per_class=minimum)
    features = m.fit_transform(X, y)
    s = m.pool_stats_
    assert s["original_dictionary_sha256"] == dictionary_digest(ref)
    assert s["original_thresholds_sha256"] == ref.pool_stats_["thresholds_sha256"]
    assert ref.proposal_sha256_ == m.proposal_sha256_
    w, new = len(ref.shapelets), len(m.shapelets)
    np.testing.assert_array_equal(features[:, :w], original[:, :w])
    np.testing.assert_array_equal(features[:, new : new + w], original[:, w:])
    np.testing.assert_allclose(features, m.transform(X))
    assert s["retained_per_class"] == [max(minimum, c) for c in s["original_counts"]]
    assert s["shortfall_per_class"] == [0, 0, 0]
    assert s["extra_draws_per_class"][:2] == [0, 0]
    assert (s["total_draws"] > 180) == (minimum == 20)
    assert s["total_draws"] == sum(s["extra_draws_per_class"]) + 180
    assert len(set(m.draw_ids_)) == new
    assert (
        len(
            {
                (t[3], d, n, t[-1].tobytes())
                for t, d, n in zip(m.shapelets, m.dilations_, m.normalise_)
            }
        )
        == new
    )
    replay = ClassFloorTransform(n_shapelet_samples=180, min_per_class=minimum)
    np.testing.assert_allclose(replay.fit(X, y).transform(X), features)


def test_small_window_space():
    X = np.repeat(np.random.default_rng(2).normal(size=(2, 1, 11)), 6, axis=0)
    y = np.repeat([0, 1], 6)
    m = ClassFloorTransform(n_shapelet_samples=100, min_per_class=5)
    m.fit(X, y)
    s = m.pool_stats_
    assert all(0 < x <= 2 for x in s["retained_per_class"])
    assert s["shortfall_per_class"] == [5 - c for c in s["retained_per_class"]]


def test_class_floor_study():
    X = np.random.default_rng(7).normal(size=(24, 2, 40))
    _, s = compare.evaluate(
        CLASS_FLOOR,
        X[:20],
        np.arange(20) % 2,
        X[20:],
        seed=0,
        draws=150,
        trees=2,
        stc_steps=True,
    )
    assert s["retained_per_class"] == [100, 100]
    assert s["width"] == 400
    assert s["templates"] == 200
    assert s["total_draws"] > 150
