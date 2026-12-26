"""Threads must not change a single bit of the transform or the forest."""

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import _class_floor, pooling
from tsml_eval._wip.shapelet_transform import _simple_rotation_forest as forest
from tsml_eval._wip.shapelet_transform._class_floor import ClassFloorTransform
from tsml_eval._wip.shapelet_transform._simple_rotation_forest import (
    SimpleRotationForest,
)
from tsml_eval._wip.shapelet_transform.occurrence import dictionary_digest
from tsml_eval._wip.shapelet_transform.tests.test_fast_kernels import _collection


@pytest.mark.parametrize("block", [5, 256])
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"lean": True},
        {"lean": True, "score_cases": 12},
        {"lean": True, "lengths": "set"},
        {
            "lean": True,
            "score_cases": 12,
            "shapelet_channels": 3,
            "proba_multichannel": 1.0,
            "channel_count": "uniform",
        },
    ],
)
@pytest.mark.parametrize("kind", ["plain", "unequal"])
def test_transform(monkeypatch, kind, kwargs, block):
    monkeypatch.setattr(_class_floor, "BLOCK_CASES", block)
    X, y = _collection(kind)
    fits = []
    for n_jobs in (1, 3):
        # A small dictionary, so that the class floor draws more.
        t = ClassFloorTransform(
            points=9,
            n_shapelet_samples=400,
            max_shapelets=60,
            min_per_class=150,
            hilbert=True,
            diff=True,
            n_jobs=n_jobs,
            **kwargs,
        )
        fits.append((t, t.fit_transform(X[:36], y[:36]), t.transform(X[36:])))
    (a, F, G), (b, F1, G1) = fits
    assert a.n_shapelet_samples_ > 400
    assert dictionary_digest(a) == dictionary_digest(b)
    assert a.pool_stats_ == b.pool_stats_
    np.testing.assert_array_equal(a.cutoffs_, b.cutoffs_)
    np.testing.assert_array_equal(F, F1)
    np.testing.assert_array_equal(G, G1)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("sampling", ["tree", "class"])
def test_forest(monkeypatch, sampling, dtype):
    monkeypatch.setattr(forest, "BLOCK_CASES", 40)
    rng = np.random.default_rng(0)
    y = np.arange(500) % 4
    X = (rng.normal(size=(500, 30)) + y[:, None] * (np.arange(30) < 5)).astype(dtype)
    results = []
    for n_jobs in (1, 3):
        f = SimpleRotationForest(
            n_estimators=15, sampling=sampling, random_state=0, n_jobs=n_jobs
        )
        train = f.fit_predict_proba(X[:300], y[:300])
        plain = SimpleRotationForest(
            n_estimators=15, sampling=sampling, random_state=0, n_jobs=n_jobs
        ).fit(X[:300], y[:300])
        results.append((train, f.predict_proba(X[300:]), plain.predict_proba(X[300:])))
    for a, b in zip(*results):
        np.testing.assert_array_equal(a, b)


def test_threads_reuse_the_compiled_kernels():
    """Every thread passes the array types the serial code does."""
    kernels = (
        pooling._fast_score,
        pooling._fast_predict,
        forest._grow_rotated,
        forest._add_rotated_proba,
    )
    X, y = _collection("plain")

    def fit(n_jobs):
        t = ClassFloorTransform(
            points=9, n_shapelet_samples=400, min_per_class=5, n_jobs=n_jobs
        )
        F = t.fit_transform(X, y)
        SimpleRotationForest(5, random_state=0, n_jobs=n_jobs).fit_predict_proba(F, y)
        return [len(k.signatures) for k in kernels]

    assert fit(1) == fit(3)
