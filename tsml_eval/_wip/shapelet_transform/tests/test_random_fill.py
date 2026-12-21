"""Check the random fill rule, replay of Binary F and split-zero guard."""

from types import SimpleNamespace

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import compare, hali, pooling
from tsml_eval._wip.shapelet_transform._class_floor import BASE, ClassFloorTransform
from tsml_eval._wip.shapelet_transform._quality_study import RANDOM_FILL
from tsml_eval._wip.shapelet_transform.pooling import PoolingTransform


@pytest.mark.parametrize("classes", [2, 3, 12])
def test_random_fill(monkeypatch, classes):
    # Put the reference transform on the class floor's kernel, so equality is exact.
    monkeypatch.setattr(pooling._PoolState, "fast", True)
    monkeypatch.setattr(PoolingTransform, "_fast_kernel", True)
    X = np.random.default_rng(4).normal(size=(48, 2, 70))
    y = np.arange(len(X)) % classes
    ref = PoolingTransform(BASE, n_shapelet_samples=2000)
    baseline = ref.fit_transform(X, y)
    params = dict(n_shapelet_samples=2000, random_fill=True, min_total=1000)
    m = ClassFloorTransform(**params)
    features = m.fit_transform(X, y)
    stats = m.pool_stats_
    width = max(100 * classes, 1000)
    n = len(ref.shapelets)
    assert stats["target_shapelets"] == width == len(m.shapelets)
    assert min(stats["retained_per_class"]) >= 100
    assert stats["shortfall_total"] == 0
    assert stats["random_additions"] == width - n
    assert stats["total_draws"] == 2000
    assert stats["counts_from_original_draws"] == stats["retained_per_class"]
    assert len(set(m.draw_ids_)) == width
    np.testing.assert_array_equal(m.draw_ids_[:n], ref.draw_ids_)
    np.testing.assert_array_equal(features[:, :n], baseline[:, :n])
    np.testing.assert_array_equal(features[:, width : width + n], baseline[:, n:])
    again = ClassFloorTransform(**params).fit(X, y)
    np.testing.assert_array_equal(m.draw_ids_, again.draw_ids_)
    np.testing.assert_allclose(features, again.transform(X))
    ranked = ClassFloorTransform(n_shapelet_samples=2000, min_total=1000).fit(X, y)
    assert set(ranked.draw_ids_) != set(m.draw_ids_)


def test_finite_space():
    X = np.repeat(np.random.default_rng(3).normal(size=(2, 1, 11)), 6, axis=0)
    m = ClassFloorTransform(
        n_shapelet_samples=70, min_per_class=5, min_total=20, random_fill=True
    )
    m.fit(X, np.repeat([0, 1], 6))
    assert 0 < len(m.shapelets) <= 4
    assert m.pool_stats_["shortfall_total"] == 20 - len(m.shapelets)
    assert min(m.pool_stats_["shortfall_per_class"]) > 0


def test_fill_study():
    X = np.random.default_rng(7).normal(size=(34, 2, 55))
    _, s = compare.evaluate(
        RANDOM_FILL,
        X[:30],
        np.arange(30) % 3,
        X[30:],
        seed=0,
        draws=220,
        trees=2,
        stc_steps=True,
    )
    assert s["fill_rule"] == "random"
    assert s["width"] == 2000
    assert s["total_draws"] > 220
    assert min(s["retained_per_class"]) >= 100
    for col in ("ucr", "mv"):
        exp = SimpleNamespace(
            name=f"stc-fill-{col}-r0",
            task="stc-comparison",
            resamples=(0,),
            extra_args=(),
            n_jobs=1,
            estimators=[SimpleNamespace(name=RANDOM_FILL)],
        )
        assert hali.paired_module(exp) == compare.__name__
        exp.resamples = (1,)
        with pytest.raises(ValueError):
            hali.paired_module(exp)
