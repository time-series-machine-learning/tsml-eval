"""STRIDER with several shapelet lengths in place of 11 points."""

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import _class_floor, pooling
from tsml_eval._wip.shapelet_transform._class_floor import (
    LENGTH_SET,
    ClassFloorTransform,
    length_table,
)
from tsml_eval._wip.shapelet_transform._quality_study import (
    CHECKPOINT_THREE_ARMS,
    CHECKPOINT_THREE_LENGTH_ARMS,
    CHECKPOINT_THREE_LENGTH_CHANNEL_ARMS,
)

THREE = {
    "shapelet_channels": 3,
    "proba_multichannel": 1.0,
    "channel_count": "uniform",
}


def _data(channels=1, unequal=False, size=70, classes=3):
    rng = np.random.default_rng(4)
    y = np.arange(60) % classes
    X = rng.normal(size=(60, channels, size))
    for c in range(1, classes):
        X[y == c, 0, 8 * c : 8 * c + 14] += 1.5 * (-1) ** c
    if unequal:
        X = [x[:, : size - 20 + i % 20] for i, x in enumerate(X)]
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


def test_tables():
    np.testing.assert_array_equal(length_table("set", 200), LENGTH_SET)
    np.testing.assert_array_equal(length_table("set", 47), LENGTH_SET)
    np.testing.assert_array_equal(length_table("set", 46), LENGTH_SET[:3])
    np.testing.assert_array_equal(length_table("set", 4), [4])
    for size in (1, 2, 3, 15, 300, 3000):
        table = length_table("log", size)
        assert table.min() == min(3, size)
        # 4,096 entries can miss the very longest of thousands of lengths.
        assert 0.998 * size <= table.max() <= size
        assert np.all(np.diff(table) >= 0)
    # Half the draws lie below the geometric mean of the two ends.
    table = length_table("log", 300)
    assert abs(np.mean(table < np.sqrt(3 * 301)) - 0.5) < 0.01
    with pytest.raises(ValueError, match="lengths"):
        length_table("other", 100)


def test_arms_change_only_the_lengths():
    base = "STC-C3-Lean-S1000-K2000"
    for arms, name in (
        (CHECKPOINT_THREE_LENGTH_ARMS, base),
        (CHECKPOINT_THREE_LENGTH_CHANNEL_ARMS, base + "-MCR3"),
    ):
        assert list(arms) == [name + "-LenSet", name + "-LenLog"]
        for arm, rule in zip(arms, ("set", "log")):
            expected = {**CHECKPOINT_THREE_ARMS[name], "lengths": rule}
            assert CHECKPOINT_THREE_ARMS[arm] == expected


@pytest.mark.parametrize("rule", ["set", "log"])
@pytest.mark.parametrize("channels", [1, 4])
@pytest.mark.parametrize("unequal", [False, True])
def test_match_the_reference_kernel(monkeypatch, rule, channels, unequal):
    X, y = _data(channels, unequal)
    options = {"lean": False, "score_cases": None, "lengths": rule}
    if channels > 1:
        options.update(THREE)
    fast, F = _fit(X, y, **options)
    assert len({s[1] for s in fast.shapelets}) > 2
    H = fast.transform(X)
    np.testing.assert_allclose(F, H, rtol=1e-9, atol=1e-9)

    def reference(*args, group_lengths=False):
        return pooling._predict(*args)

    monkeypatch.setattr(_class_floor._Reserve, "fast", False)
    monkeypatch.setattr(pooling, "_features", reference)
    monkeypatch.setattr(_class_floor, "_features", reference)
    slow, G = _fit(X, y, **options)
    np.testing.assert_array_equal(fast.draw_ids_, slow.draw_ids_)
    np.testing.assert_allclose(F, G, rtol=1e-9, atol=1e-9)


def test_only_the_length_and_what_it_limits_change():
    X, y = _data()
    base, _ = _fit(X, y)
    again, _ = _fit(X, y, lengths=None)
    assert base.proposal_sha256_ == again.proposal_sha256_
    assert "lengths" not in base.pool_stats_
    for rule in ("set", "log"):
        t, _ = _fit(X, y, lengths=rule)
        # The class floor draws more, from the same rule.
        drawn = t.pool_stats_["candidates_per_length"]
        assert sum(drawn.values()) == 600
        assert set(t.pool_stats_["retained_per_length"]) <= set(drawn)
        assert sum(t.pool_stats_["retained_per_length"].values()) == len(t.shapelets)
        if rule == "set":
            assert set(drawn) == set(LENGTH_SET)
            assert min(drawn.values()) > 100
        for s, d in zip(t.shapelets, t.dilations_):
            assert 0 <= s[2] and s[2] + (s[1] - 1) * d < 70


def test_the_floor_draws_from_the_same_lengths():
    X, y = _data(classes=6)
    t, _ = _fit(
        X, y, lengths="set", n_shapelet_samples=60, max_shapelets=12, min_per_class=40
    )
    added = np.array(t.draw_ids_) >= 60
    assert added.sum() > 50
    lengths = np.array([s[1] for s in t.shapelets])
    assert set(lengths[added]) == set(LENGTH_SET)


@pytest.mark.parametrize("size", [6, 12, 30])
@pytest.mark.parametrize("rule", ["set", "log"])
def test_short_series(size, rule):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 1, size))
    y = np.arange(40) % 2
    X[y == 1, 0, :4] += 2
    t, F = _fit(X, y, lengths=rule)
    assert np.isfinite(F).all()
    assert max(s[1] for s in t.shapelets) <= size
    np.testing.assert_allclose(t.transform(X), F)


def test_invalid():
    with pytest.raises(ValueError, match="lengths"):
        ClassFloorTransform(lengths="any")
    with pytest.raises(ValueError, match="alpha"):
        ClassFloorTransform(lengths="set", alpha=0.5)
