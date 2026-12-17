"""RDST alpha similarity applied when the Floor100 dictionary is rebuilt."""

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import compare
from tsml_eval._wip.shapelet_transform._class_floor import ClassFloorTransform
from tsml_eval._wip.shapelet_transform._quality_study import ALPHA_ARMS
from tsml_eval._wip.shapelet_transform.occurrence import dictionary_digest


def _data():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(36, 1, 60))
    y = np.arange(36) % 3
    X[y == 1, 0, 20:30] += 2.0
    X[y == 2, 0, 35:45] -= 2.0
    return X, y


def _fit(alpha, X, y, cache=False):
    m = ClassFloorTransform(
        points=9, random_state=0, min_per_class=20, n_shapelet_samples=600,
        hilbert=True, alpha=alpha,
    )
    A = m.fit_transform(X, y)
    return m, A


def test_alpha_zero_reproduces_floor():
    X, y = _data()
    base, A = _fit(None, X, y)
    zero, B = _fit(0.0, X, y)
    assert dictionary_digest(zero) == dictionary_digest(base)
    np.testing.assert_array_equal(zero.cutoffs_, base.cutoffs_)
    np.testing.assert_array_equal(zero.draw_ids_, base.draw_ids_)
    np.testing.assert_array_equal(B, A)
    np.testing.assert_array_equal(zero.transform(X[:5]), base.transform(X[:5]))
    assert zero.pool_stats_["alpha_rejected"] == 0


@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_alpha_rule_holds(alpha):
    X, y = _data()
    m, A = _fit(alpha, X, y)
    size = m.points - int(max(1, (1 - alpha) * m.points))
    assert m.pool_stats_["alpha_size"] == size
    groups = {}
    for s, d, n in zip(m.shapelets, m.dilations_, m.normalise_):
        groups.setdefault((s[4], s[3], int(d), bool(n)), []).append(s[2])
    for (_, _, d, _), starts in groups.items():
        for i, a in enumerate(starts):
            for b in starts[:i]:
                gap = abs(a - b)
                assert not (gap % d == 0 and gap // d < size)
    assert A.shape[1] == 2 * len(m.shapelets)
    np.testing.assert_array_equal(A, m.transform(X))


@pytest.mark.parametrize("name", list(ALPHA_ARMS))
def test_alpha_arms(name):
    X, y = _data()
    probs, s = compare.evaluate(
        name, X[:30], y[:30], X[30:], seed=0, draws=200, trees=2, stc_steps=True
    )
    assert s["representation"] == "raw+hilbert"
    assert s.get("alpha_similarity") == ALPHA_ARMS[name]
    assert (s.get("classifier_type") == "RidgeClassifierCV") == name.endswith("-Ridge")
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
