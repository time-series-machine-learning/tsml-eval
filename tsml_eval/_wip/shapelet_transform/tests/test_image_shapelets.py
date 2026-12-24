"""Tests for patches of the channel correlation image (COVARIANCE.md)."""

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import _image_shapelets, compare
from tsml_eval._wip.shapelet_transform._image_shapelets import (
    ImageShapelets,
    case_images,
    channel_order,
)
from tsml_eval._wip.shapelet_transform._quality_study import (
    CHECKPOINT_THREE_ARMS,
    CHECKPOINT_THREE_IMAGE_ARMS,
    CHECKPOINT_THREE_RESAMPLED,
)

ARM = "STC-C3-Lean-S1000-K2000-MCR3"


def test_arms_can_run_on_a_cluster():
    """The runner calls compare.py --c3-only, which has its own list."""
    assert len(CHECKPOINT_THREE_IMAGE_ARMS) == 3
    for name, config in CHECKPOINT_THREE_IMAGE_ARMS.items():
        assert name in CHECKPOINT_THREE_RESAMPLED and name.startswith(ARM)
        strider = {k: v for k, v in config.items() if k != "image_order"}
        assert strider == CHECKPOINT_THREE_ARMS[ARM]


def _noise(n=24, d=7, m=40, seed=0):
    return np.random.default_rng(seed).normal(size=(n, d, m)), np.arange(n) % 2


def _naive(image, patch, step, norm):
    """Activation map, one window at a time."""
    n, out = len(image) - 2 * step, []
    for r in range(n):
        for c in range(r, n):
            window = image[r : r + 2 * step + 1 : step, c : c + 2 * step + 1 : step]
            if norm:
                std = window.std()
                window = (window - window.mean()) / std if std > 1e-6 else 0 * window
            out.append((window.ravel() * patch).sum())
    return np.array(out)


def test_images():
    """Correlations of the series and of its differences; flat channels give 0."""
    x = _noise()[0][0]
    x[2] = 0.1
    raw, diff = case_images(x)
    moving = [0, 1, 3, 4, 5, 6]
    np.testing.assert_allclose(raw[np.ix_(moving, moving)], np.corrcoef(x[moving]))
    np.testing.assert_allclose(
        diff[np.ix_(moving, moving)], np.corrcoef(np.diff(x[moving]))
    )
    assert raw[2, 2] == 1 and not raw[2, moving].any() and not raw[moving, 2].any()
    np.testing.assert_allclose(
        case_images(x, "covariance")[0], np.cov(x, bias=True), atol=1e-15
    )


@pytest.mark.parametrize("measure", ["correlation", "covariance"])
@pytest.mark.parametrize("block", [1, 2**24])
def test_features_match_a_naive_convolution(monkeypatch, measure, block):
    """MAX and PPV of each activation map, whatever the block size."""
    monkeypatch.setattr(_image_shapelets, "BLOCK_VALUES", block)
    X, y = _noise()
    X[:, 5] = X[:, 4]
    model = ImageShapelets("random", measure, draws=120, max_patches=60).fit(X, y)
    features, k = model.transform(X), len(model.kept_)
    assert features.shape == (len(X), 2 * k) and k
    assert len(np.unique(model.steps_)) > 1 and 0 < model.norms_.mean() < 1
    for case in (0, 7):
        images = case_images(X[case][model.order_], measure)
        for column, p in enumerate(model.kept_):
            out = _naive(
                images[model.views_[p]],
                model.patches_[p],
                model.steps_[p],
                model.norms_[p],
            )
            np.testing.assert_allclose(features[case, column], out.max(), rtol=1e-5)
            # A count can move only if a value sits on the threshold.
            near = np.abs(out - model.cutoffs_[p]) < 1e-9
            share = (out > model.cutoffs_[p]).mean()
            assert abs(features[case, k + column] - share) <= near.mean() + 1e-6


def test_patches_come_from_their_source():
    """A normalised patch matches its own case perfectly, with activation 9."""
    X, y = _noise()
    model = ImageShapelets(draws=200, max_patches=200).fit(X, y)
    maxima = model.transform(X)[:, : len(model.kept_)]
    for column, p in enumerate(model.kept_):
        row, col = model.starts_[p]
        assert row <= col <= 6 - 2 * model.steps_[p]
        if model.norms_[p]:
            np.testing.assert_allclose(maxima[model.sources_[p], column], 9, rtol=1e-5)
            assert maxima[:, column].max() <= 9 + 1e-4


def test_quota_for_rare_classes():
    """Every class may keep min_per_class, however few cases it has."""
    X, _ = _noise(n=60, d=12)
    y = np.array(["a"] * 57 + ["b"] * 3)
    model = ImageShapelets(draws=200, max_patches=20, min_per_class=15).fit(X, y)
    counts = np.bincount((model.sources_[model.kept_] >= 57).astype(int))
    assert counts.tolist() == [15, 15]


def test_channel_orders():
    """Clustering puts related channels together, from the training cases alone."""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(20, 9, 50))
    groups = np.array([0, 1, 2] * 3)
    X += 3 * rng.normal(size=(20, 3, 50))[:, groups]
    X[:, 3] *= -1
    found = groups[channel_order(X, "clustered")]
    assert np.count_nonzero(np.diff(found)) == 2
    np.testing.assert_array_equal(channel_order(X, "supplied"), np.arange(9))
    order = channel_order(X, "random", 1)
    assert sorted(order) == list(range(9)) and (order != np.arange(9)).any()


def _groups(n, adjacent_label, seed):
    """Four channels share a signal: next to each other in one class, not the other.

    Which channels they are changes from case to case, and both classes have the same
    number of related pairs. With few channels the names of the pairs give the class
    away too, as widely spread patches have few places to go; 40 channels hide them.
    """
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    X = rng.normal(size=(n, 40, 80))
    for case in range(n):
        if y[case] == adjacent_label:
            channels = rng.integers(37) + np.arange(4)
        else:
            channels = 2 * rng.choice(20, 4, replace=False) + rng.integers(2)
        X[case, channels] += 1.5 * rng.normal(size=80)
    # The same spread for every channel.
    return X / X.std(axis=2, keepdims=True), y


def test_finds_a_block_wherever_it_is():
    """Only patches in a meaningful order see the block; STRIDER's shapelets do not."""
    X, y = _groups(60, 1, 1)
    test, actual = _groups(60, 1, 2)
    right = {}
    for arm in (ARM, ARM + "-Corr2D", ARM + "-Corr2DRandom"):
        probs, stats = compare.evaluate(
            arm, X, y, test, draws=1000, trees=50, stc_steps=True
        )
        right[arm] = (probs.argmax(axis=1) == actual).mean()
        if arm == ARM:
            digest = stats["dictionary_sha256"]
        assert stats["dictionary_sha256"] == digest
    assert right[ARM] < 0.7, right
    assert right[ARM + "-Corr2D"] > 0.95, right
    assert right[ARM + "-Corr2DRandom"] < 0.8, right


@pytest.mark.parametrize("d", [1, 2])
def test_too_few_channels_is_strider(d):
    """No image to search, so the output is STRIDER's own."""
    X, y = _noise(d=d)
    plain, _ = compare.evaluate(ARM, X, y, X[:9], draws=200, stc_steps=True)
    ours, stats = compare.evaluate(
        ARM + "-Corr2DClustered", X, y, X[:9], draws=200, stc_steps=True
    )
    np.testing.assert_array_equal(ours, plain)
    assert stats["image_retained"] == 0


def test_smallest_image_and_unequal_length():
    """Three channels have one window. Series may differ in length."""
    X, y = _noise(d=3)
    X = [x[:, : 20 + i % 9] for i, x in enumerate(X)]
    features = ImageShapelets(draws=100).fit(X, y).transform(X[:5])
    assert len(features) == 5 and np.isfinite(features).all()
