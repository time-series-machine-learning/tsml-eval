"""Multi-channel shapelets: channel sets, summed responses and the C3 arms."""

import numpy as np
import pytest
from aeon.utils.numba.general import AEON_NUMBA_STD_THRESHOLD
from sklearn.linear_model import RidgeClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tsml_eval._wip.shapelet_transform._batch_shapelet_transform import (
    BatchShapeletTransform,
    _draw_channel_sets,
    _template,
)
from tsml_eval._wip.shapelet_transform._class_floor import (
    ClassFloorTransform,
    add_representations,
)
from tsml_eval._wip.shapelet_transform._quality_study import (
    CHECKPOINT_THREE_MULTICHANNEL_ARMS,
)
from tsml_eval._wip.shapelet_transform.occurrence import dictionary_digest
from tsml_eval._wip.shapelet_transform.pooling import (
    PoolingTransform,
    _pool,
    _set_pool,
)


def _data(n=30, d=4, m=60, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d, m)).cumsum(axis=2)
    y = np.arange(n) % 3
    X[y == 1, 1, 20:30] += 4
    X[y == 2, 2:, 35:45] -= 4
    return X, y


def _floor(**kwargs):
    args = dict(points=7, n_shapelet_samples=150, random_state=1, hilbert=True)
    args.update(kwargs)
    return ClassFloorTransform(**args)


def test_channel_sets_keep_the_anchor_and_its_block():
    rng = np.random.default_rng(3)
    n, block = 4000, 4
    candidates = np.zeros((n, 4), dtype=np.int64)
    candidates[:, 3] = rng.integers(0, 2 * block, n)
    draws = rng.random((n, 3))
    sets = np.full((n, 3), -1, dtype=np.int64)
    sizes = np.zeros(n, dtype=np.int64)
    _draw_channel_sets(candidates, np.arange(n), draws, 0.5, 3, block, sets, sizes)
    multi = draws[:, 0] < 0.5
    np.testing.assert_array_equal(sizes, np.where(multi, 3, 1))
    np.testing.assert_array_equal(sets[~multi, 0], candidates[~multi, 3])
    for row, anchor in zip(sets[multi], candidates[multi, 3]):
        assert anchor in row
        assert np.all(np.diff(row) > 0)
        assert len(set(row // block)) == 1
    # Partners are uniform over the anchor's block: each of the three other
    # channels joins anchor 0 in about two thirds of its sets.
    zero = multi & (candidates[:, 3] == 0)
    share = [np.mean(np.any(sets[zero] == c, axis=1)) for c in (1, 2, 3)]
    np.testing.assert_allclose(share, 2 / 3, atol=0.08)


def _brute(x, dims, t, stride, norm, cutoff):
    """Sum per-channel responses at every start with plain NumPy."""
    k = len(t) // len(dims)
    n = x.shape[1] - (k - 1) * stride
    total = np.zeros(n)
    for c, dim in enumerate(dims):
        tc = t[c * k : (c + 1) * k]
        for start in range(n):
            w = x[dim, start : start + k * stride : stride]
            if norm:
                std = w.std()
                w = (w - w.mean()) / std if std > AEON_NUMBA_STD_THRESHOLD else 0 * w
            total[start] += w @ tc
    return total.max(), np.mean(total > cutoff)


@pytest.mark.parametrize("norm", [True, False])
@pytest.mark.parametrize("stride", [1, 3])
def test_summed_response(norm, stride):
    rng = np.random.default_rng(7)
    d, size, k = 5, 60, 6
    x = rng.normal(size=(d, size)).cumsum(axis=1)
    values = np.concatenate([np.zeros(d * 13), x.ravel()])
    base = d * 13
    out = np.empty(size)
    one = np.array([2], dtype=np.int64)
    t1 = rng.normal(size=k)
    assert _set_pool(values, base, size, one, t1, stride, norm, False, 0.3, out) == (
        _pool(x[2], t1, stride, norm, False, 0.3)
    )
    dims = np.array([0, 2, 4], dtype=np.int64)
    t = rng.normal(size=3 * k)
    best, ppv = _set_pool(values, base, size, dims, t, stride, norm, False, 0.5, out)
    expected = _brute(x, dims, t, stride, norm, 0.5)
    np.testing.assert_allclose((best, ppv), expected, rtol=1e-10)
    with pytest.raises(ValueError, match="shorter"):
        _set_pool(values, base, 5, dims, t, stride, norm, False, 0.5, out)


def test_multichannel_dictionary():
    X, y = _data()
    model = _floor(min_per_class=80, shapelet_channels=3, proba_multichannel=1.0)
    train = model.fit_transform(X, y)
    np.testing.assert_array_equal(train, model.transform(X))
    assert train.shape == (len(X), 2 * len(model.shapelets))
    stats = model.pool_stats_
    # The floor needs more than the 150 original draws, so the additional
    # banks are multi-channel too.
    assert stats["total_draws"] > 150
    assert stats["multichannel_candidates"] == 150
    assert stats["multichannel_retained"] == len(model.shapelets)
    assert stats["channel_block"] == 4
    assert len(model.shapelet_channels_) == len(model.shapelets)
    Z = add_representations(X, hilbert=True)
    for shape, dims, stride, norm in zip(
        model.shapelets, model.shapelet_channels_, model.dilations_, model.normalise_
    ):
        _, length, pos, anchor, case, *_, values = shape
        assert len(dims) == 3 and anchor in dims and list(dims) == sorted(dims)
        assert len({c // 4 for c in dims}) == 1
        expected = [_template(Z[case, c], pos, length, stride, norm)[0] for c in dims]
        np.testing.assert_array_equal(values, np.concatenate(expected))


def test_mixed_and_narrow_channel_sets():
    X, y = _data()
    half = _floor(shapelet_channels=3, proba_multichannel=0.5).fit(X, y)
    assert {len(c) for c in half.shapelet_channels_} == {1, 3}
    two = _floor(shapelet_channels=3, proba_multichannel=1.0).fit(X[:, :2], y)
    assert {len(c) for c in two.shapelet_channels_} == {2}


def test_single_channel_paths_are_unchanged():
    X, y = _data()
    base = _floor().fit(X, y)
    reference = base.transform(X)
    # No multi-channel draws: the same dictionary, features and digest.
    off = _floor(shapelet_channels=3).fit(X, y)
    np.testing.assert_array_equal(off.transform(X), reference)
    assert dictionary_digest(off) == dictionary_digest(base)
    assert off.proposal_sha256_ == base.proposal_sha256_
    # One input channel leaves nothing to combine.
    U = X[:, :1]
    uni = _floor(shapelet_channels=3, proba_multichannel=1.0).fit(U, y)
    np.testing.assert_array_equal(uni.transform(U), _floor().fit(U, y).transform(U))
    on = _floor(shapelet_channels=3, proba_multichannel=1.0).fit(X, y)
    assert dictionary_digest(on) != dictionary_digest(base)


def test_unsupported_designs_refuse_multichannel():
    X, y = _data()
    with pytest.raises(ValueError, match="pooling design"):
        BatchShapeletTransform(
            n_shapelet_samples=20, shapelet_channels=2, proba_multichannel=1.0
        ).fit(X, y)
    with pytest.raises(ValueError, match="pooling design"):
        PoolingTransform(
            "STC-ED-PPV",
            n_shapelet_samples=20,
            shapelet_channels=2,
            proba_multichannel=1.0,
        ).fit(X, y)
    for bad in ({"shapelet_channels": 0}, {"proba_multichannel": 1.5}):
        with pytest.raises(ValueError):
            _floor(**bad).fit(X, y)


def _coincidence(n, seed, m=80, w=8, lag=25):
    """Class 1 shifts channel 1's bump; each channel's marginal is unchanged."""
    rng = np.random.default_rng(seed)
    X = 0.3 * rng.normal(size=(n, 3, m))
    y = np.arange(n) % 2
    bump = 2 * np.sin(np.linspace(0, np.pi, w))
    for i in range(n):
        a = rng.integers(0, m - w)
        b = a if y[i] == 0 else (a + lag) % (m - w)
        X[i, 0, a : a + w] += bump
        X[i, 1, b : b + w] += bump
    return X, y


def test_multichannel_shapelets_see_coincidence():
    X, y = _coincidence(60, 0)
    Z, v = _coincidence(100, 1)
    accuracy = {}
    for p in (0.0, 1.0):
        model = ClassFloorTransform(
            points=9,
            n_shapelet_samples=600,
            random_state=0,
            min_per_class=50,
            shapelet_channels=2,
            proba_multichannel=p,
        )
        head = make_pipeline(StandardScaler(), RidgeClassifierCV())
        head.fit(model.fit_transform(X, y), y)
        accuracy[p] = np.mean(head.predict(model.transform(Z)) == v)
    assert accuracy[0.0] < 0.7 and accuracy[1.0] > 0.9


def test_multichannel_arms():
    for config in CHECKPOINT_THREE_MULTICHANNEL_ARMS.values():
        assert config["shapelet_channels"] == 3 and config["hilbert"]
        assert 0 < config["proba_multichannel"] <= 1


def test_uniform_channel_counts():
    """channel_count='uniform': sizes uniform on 1 to width, sets as before."""
    rng = np.random.default_rng(5)
    n, block, width = 6000, 8, 3
    candidates = np.zeros((n, 4), dtype=np.int64)
    candidates[:, 3] = rng.integers(0, 2 * block, n)
    draws = rng.random((n, width))
    sets = np.full((n, width), -1, dtype=np.int64)
    sizes = np.zeros(n, dtype=np.int64)
    _draw_channel_sets(
        candidates, np.arange(n), draws, 1.0, width, block, sets, sizes, True
    )
    np.testing.assert_array_equal(sizes, 1 + (draws[:, 0] * width).astype(int))
    np.testing.assert_allclose(
        np.bincount(sizes, minlength=width + 1)[1:] / n, 1 / width, atol=0.03
    )
    for row, size, anchor in zip(sets, sizes, candidates[:, 3]):
        used = row[:size]
        assert anchor in used
        assert np.all(np.diff(used) > 0)
        assert len(set(used // block)) == 1
    # The fixed rule on the same draws is unchanged by the new argument.
    fixed = np.full((n, width), -1, dtype=np.int64)
    fixed_sizes = np.zeros(n, dtype=np.int64)
    _draw_channel_sets(
        candidates, np.arange(n), draws, 0.5, width, block, fixed, fixed_sizes
    )
    np.testing.assert_array_equal(fixed_sizes, np.where(draws[:, 0] < 0.5, width, 1))


def test_uniform_channel_count_transform():
    X, y = _data(d=4)
    model = _floor(shapelet_channels=3, proba_multichannel=1.0, channel_count="uniform")
    model.fit(X, y)
    sizes = {len(c) for c in model.shapelet_channels_}
    assert sizes <= {1, 2, 3} and len(sizes) > 1
    again = _floor(
        shapelet_channels=3, proba_multichannel=1.0, channel_count="uniform"
    ).fit(X, y)
    assert dictionary_digest(again) == dictionary_digest(model)
    # The proposal digest hashes only the used part of each channel set, so it
    # repeats when set sizes vary.
    assert again.proposal_sha256_ == model.proposal_sha256_
    half = [
        _floor(shapelet_channels=3, proba_multichannel=0.5).fit(X, y)
        for _ in range(2)
    ]
    assert half[0].proposal_sha256_ == half[1].proposal_sha256_
    with pytest.raises(ValueError, match="channel_count"):
        _floor(shapelet_channels=3, proba_multichannel=1.0, channel_count="x").fit(
            X, y
        )
    with pytest.raises(ValueError, match="proba_multichannel=1"):
        _floor(
            shapelet_channels=3, proba_multichannel=0.5, channel_count="uniform"
        ).fit(X, y)
