"""STRIDER 1.0 with another ranking measure, or shapelets across representations."""

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import _class_floor, pooling
from tsml_eval._wip.shapelet_transform._class_floor import ClassFloorTransform
from tsml_eval._wip.shapelet_transform._quality_study import (
    CHECKPOINT_THREE_ARMS,
    CHECKPOINT_THREE_SELECT_ARMS,
)
from tsml_eval._wip.shapelet_transform._shapelet_quality import (
    QUALITY_MEASURES,
    _shapelet_quality,
)

K = np.arange(0, 101, dtype=float)
KLOG = K * np.log2(np.maximum(K, 1))


def _score(values, y, measure, source=1):
    return _shapelet_quality(
        np.asarray(values, dtype=float),
        y,
        source,
        np.bincount(y),
        KLOG,
        QUALITY_MEASURES[measure],
    )


def test_mutual_information_matches_a_contingency_table():
    from sklearn.metrics import mutual_info_score

    rng = np.random.default_rng(2)
    y = rng.integers(3, size=100)
    x = rng.normal(size=100) + (y == 1)
    # 100 distinct values give ten bins of ten.
    bins = np.argsort(np.argsort(x)) // 10
    expected = mutual_info_score(y == 1, bins) / np.log(2)
    np.testing.assert_allclose(_score(x, y, "mutual_information"), expected)


def test_mutual_information_sees_a_class_in_the_middle():
    y = np.repeat([0, 1, 0], [30, 40, 30])
    x = np.arange(100)
    assert _score(x, y, "mutual_information") > 0.95
    assert _score(x, y, "information_gain") < 0.4
    assert _score(x, y, "binary_f") < 1e-12
    assert _score(np.zeros(100), y, "mutual_information") == 0
    # Equal values stay together, whatever their class.
    assert _score(np.repeat([0, 1], 50), np.tile([0, 1], 50), "mutual_information") == 0


BASE = "STC-C3-Lean-S1000-K2000"
VIEWS = {
    "shapelet_channels": 3,
    "proba_multichannel": 1.0,
    "channel_count": "uniform",
    "across_views": True,
}


def _data(classes, channels=1):
    rng = np.random.default_rng(4)
    y = np.arange(60) % classes
    X = rng.normal(size=(60, channels, 70))
    for c in range(1, classes):
        X[y == c, 0, 8 * c : 8 * c + 14] += 1.5 * (-1) ** c
    return X, y


def _fit(X, y, **changes):
    options = {
        "n_shapelet_samples": 600,
        "max_shapelets": 60,
        "min_per_class": 10,
        "hilbert": True,
        "diff": True,
        "lean": True,
        "score_cases": 40,
        **changes,
    }
    t = ClassFloorTransform(**options)
    return t, t.fit_transform(X, y)


def test_arms_change_one_thing():
    base = CHECKPOINT_THREE_ARMS[BASE]
    assert len(CHECKPOINT_THREE_SELECT_ARMS) == 5
    for name, config in CHECKPOINT_THREE_SELECT_ARMS.items():
        extra = {k: v for k, v in config.items() if k not in base}
        assert {k: config[k] for k in base} == base
        if name.endswith("-Views"):
            assert extra == VIEWS
        else:
            assert list(extra) == ["design"]


def test_measures_share_draws_and_change_the_choice():
    X, y = _data(4)
    fits = {
        m: _fit(X, y, design=f"STC-Rank-{m}")[0]
        for m in ("BinaryF", "F", "IG", "MI", "Random")
    }
    base = fits["BinaryF"]
    measures = {
        "BinaryF": "binary_f",
        "F": "f_statistic",
        "IG": "information_gain",
        "MI": "mutual_information",
        "Random": "random",
    }
    for name, t in fits.items():
        assert t.proposal_sha256_ == base.proposal_sha256_
        assert t.pool_stats_["quality_measure"] == measures[name]
        if t is not base:
            assert set(t.draw_ids_) != set(base.draw_ids_)


def test_multiclass_f_is_binary_f_for_two_classes():
    X, y = _data(2)
    a, F = _fit(X, y, design="STC-Rank-BinaryF")
    b, G = _fit(X, y, design="STC-Rank-F")
    assert set(a.draw_ids_) == set(b.draw_ids_)
    assert F.shape == G.shape


def test_random_order_ignores_the_labels_but_not_flat_features():
    X, y = _data(3)
    X[:, 0, :35] = 0.0
    a, F = _fit(X, y, design="STC-Rank-Random")
    b, _ = _fit(X, y, design="STC-Rank-Random")
    np.testing.assert_array_equal(a.draw_ids_, b.draw_ids_)
    width = F.shape[1] // 2
    varies = (np.ptp(F[:, :width], axis=0) > 0) | (np.ptp(F[:, width:], axis=0) > 0)
    assert varies.all()
    # Binary F keeps clearly stronger candidates than a random order does.
    best, G = _fit(X, y, design="STC-Rank-BinaryF")

    def strength(Z):
        means = np.array([Z[y == c].mean(axis=0) for c in range(3)])
        return np.median(means.var(axis=0) / (Z.var(axis=0) + 1e-12))

    assert strength(G[:, : G.shape[1] // 2]) > strength(F[:, :width])


@pytest.mark.parametrize("unequal", [False, True])
def test_views_match_the_reference_kernel(monkeypatch, unequal):
    X, y = _data(3)
    if unequal:
        X = [x[:, : 50 + i % 20] for i, x in enumerate(X)]
    options = {"lean": False, "score_cases": None, "design": "STC-Rank-BinaryF"}
    fast, F = _fit(X, y, **options, **VIEWS)
    assert {len(c) for c in fast.shapelet_channels_} == {1, 2, 3}
    assert {int(d) for c in fast.shapelet_channels_ for d in c} == {0, 1, 2}
    monkeypatch.setattr(_class_floor._Reserve, "fast", False)
    monkeypatch.setattr(pooling, "_features", pooling._predict)
    monkeypatch.setattr(_class_floor, "_features", pooling._predict)
    slow, G = _fit(X, y, **options, **VIEWS)
    np.testing.assert_array_equal(fast.draw_ids_, slow.draw_ids_)
    np.testing.assert_allclose(F, G, rtol=1e-9, atol=1e-9)


def test_views_need_one_channel():
    X, y = _data(2, channels=2)
    with pytest.raises(ValueError, match="univariate"):
        _fit(X, y, **VIEWS)
    with pytest.raises(ValueError, match="coupling"):
        ClassFloorTransform(coupling="correlation", **VIEWS)
