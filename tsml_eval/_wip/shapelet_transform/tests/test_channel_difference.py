"""Differences between channels as a fourth representation."""

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import channel_difference as study
from tsml_eval._wip.shapelet_transform._class_floor import (
    ClassFloorTransform,
    add_representations,
    channel_pairs,
    channel_scales,
)
from tsml_eval._wip.shapelet_transform._quality_study import CHECKPOINT_THREE_ARMS
from tsml_eval._wip.shapelet_transform.compare import evaluate
from tsml_eval._wip.shapelet_transform.tests.test_lengths import THREE, _data, _fit


@pytest.mark.parametrize("channels", [2, 3, 7, 40])
def test_pairs(channels):
    pairs = channel_pairs(channels, 0)
    assert pairs.shape == (channels, 2)
    assert np.all(pairs[:, 0] != pairs[:, 1])
    np.testing.assert_array_equal(np.bincount(pairs.ravel()), 2)
    if channels > 2:
        assert len({frozenset(p) for p in pairs.tolist()}) == channels


@pytest.mark.parametrize("unequal", [False, True])
@pytest.mark.parametrize("rule", ["raw", "scaled"])
def test_block(rule, unequal):
    X, y = _data(4, unequal)
    for x in X:
        x[1] *= 50
        x[2] = 3
    t, F = _fit(X, y, channel_difference=rule, lengths="set", **THREE)
    views = t._represent(X)
    base = add_representations(X, True, True)
    scale = np.ones(4)
    if rule == "scaled":
        flat = np.concatenate([np.asarray(x) for x in X], axis=1)
        scale = np.where(np.arange(4) == 2, 1, flat.std(axis=1))
    np.testing.assert_allclose(t.channel_scales_, scale)
    for v, b, x in zip(views, base, X):
        assert v.shape == (16, x.shape[1])
        np.testing.assert_array_equal(v[:12], b)
        for row, (i, j) in zip(v[12:], t.channel_pairs_):
            np.testing.assert_allclose(row, x[i] / scale[i] - x[j] / scale[j])
    # A shapelet's channels come from one representation, and all four are used.
    blocks = [{c // 4 for c in dims} for dims in t.shapelet_channels_]
    assert all(len(b) == 1 for b in blocks)
    assert set.union(*blocks) == {0, 1, 2, 3}
    np.testing.assert_allclose(F, t.transform(X), rtol=1e-5, atol=1e-5)


def test_scales_use_training_cases_only():
    X, y = _data(3)
    t, _ = _fit(X, y, channel_difference="scaled", **THREE)
    one = t.transform(X[:1] * 1.0)
    many = t.transform(np.concatenate((X[:1], 100 * X[1:])))
    np.testing.assert_allclose(one[0], many[0], rtol=1e-6)
    np.testing.assert_allclose(channel_scales(X), t.channel_scales_)


def test_one_channel_is_strider():
    X, y = _data()
    a, F = _fit(X, y, lengths="set")
    b, G = _fit(X, y, lengths="set", channel_difference="raw")
    np.testing.assert_array_equal(F, G)
    np.testing.assert_array_equal(a.draw_ids_, b.draw_ids_)


def test_names_change_one_part():
    base = CHECKPOINT_THREE_ARMS[study.BASE]
    for version, rule in (("Difference", "raw"), ("ScaledDifference", "scaled")):
        arm = CHECKPOINT_THREE_ARMS[study.VERSIONS[version]]
        assert arm == {**base, "channel_difference": rule}
    assert "channel_difference" not in base
    with pytest.raises(ValueError, match="channel_difference"):
        ClassFloorTransform(channel_difference="other")


def _gap(n, seed):
    """The class is only in the gap between two channels that share a large signal."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    shared = 5 * np.cumsum(rng.normal(size=(n, 100)), axis=1)
    X = np.stack((shared, shared), axis=1) + 0.1 * rng.normal(size=(n, 2, 100))
    for i, start in enumerate(rng.integers(0, 80, size=n)):
        X[i, 1, start : start + 20] += (2 * y[i] - 1) * np.hanning(20)
    return X, y


def test_finds_a_gap():
    X, y = _gap(60, 0)
    X_test, y_test = _gap(100, 1)
    accuracy = {}
    for version, name in study.VERSIONS.items():
        probs, _ = evaluate(name, X, y, X_test, draws=1000, stc_steps=True)
        accuracy[version] = np.mean(probs.argmax(axis=1) == y_test)
    assert accuracy["STRIDER"] < 0.8
    assert min(accuracy["Difference"], accuracy["ScaledDifference"]) > 0.95


def test_fits():
    original = study.fits("original")
    assert len(original) == 3 * 66
    assert {r for *_, r in original} == {0}
    assert len(study.fits("resamples")) == 3 * 43 * 29
