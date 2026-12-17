"""Tests for the raw plus Hilbert input of the class floor transform."""

import numpy as np

from tsml_eval._wip.shapelet_transform import compare
from tsml_eval._wip.shapelet_transform._class_floor import (
    ClassFloorTransform,
    add_hilbert,
)
from tsml_eval._wip.shapelet_transform._quality_study import HILBERT_FLOOR


def test_add_hilbert_phase_shift():
    t = np.arange(64)
    x = np.stack([np.cos(2 * np.pi * 4 * t / 64), np.sin(2 * np.pi * 3 * t / 64)])
    out = add_hilbert(x[None])
    assert out.shape == (1, 4, 64)
    np.testing.assert_array_equal(out[0, :2], x)
    # H(cos) = sin and H(sin) = -cos, stored as -H.
    np.testing.assert_allclose(out[0, 2], -np.sin(2 * np.pi * 4 * t / 64), atol=1e-12)
    np.testing.assert_allclose(out[0, 3], np.cos(2 * np.pi * 3 * t / 64), atol=1e-12)
    ragged = add_hilbert([x[:, :40], x[:, :50]])
    assert [r.shape for r in ragged] == [(4, 40), (4, 50)]


def test_hilbert_floor():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(30, 1, 60))
    y = np.repeat([0, 1, 2], 10)
    m = ClassFloorTransform(n_shapelet_samples=200, min_per_class=20, hilbert=True)
    train = m.fit_transform(X, y)
    s = m.pool_stats_
    assert m.n_channels_ == 2 and s["input_channels"] == 1
    on_h = sum(t[3] == 1 for t in m.shapelets)
    assert 0 < on_h < len(m.shapelets) and s["hilbert_retained"] == on_h
    assert sum(s["hilbert_per_class"]) == on_h
    np.testing.assert_allclose(train, m.transform(X))
    raw = ClassFloorTransform(n_shapelet_samples=200, min_per_class=20).fit(X, y)
    assert raw.n_channels_ == 1 and "representation" not in raw.pool_stats_


def test_hilbert_floor_study():
    X = np.random.default_rng(7).normal(size=(30, 2, 40))
    _, s = compare.evaluate(
        HILBERT_FLOOR,
        X[:24],
        np.arange(24) % 3,
        X[24:],
        seed=0,
        draws=150,
        trees=2,
        stc_steps=True,
    )
    assert s["representation"] == "raw+hilbert"
    assert s["input_channels"] == 2 == s["n_channels"]
    assert s["retained_per_class"] == [100, 100, 100]
