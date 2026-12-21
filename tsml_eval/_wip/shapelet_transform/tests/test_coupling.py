"""Tests for coupling series and tangent-space control (COVARIANCE.md)."""

import numpy as np

from tsml_eval._wip.shapelet_transform import compare
from tsml_eval._wip.shapelet_transform._class_floor import ClassFloorTransform
from tsml_eval._wip.shapelet_transform._coupling import (
    TangentSpaceFeatures,
    compute_coupling_series,
    sample_coupling_spec,
)


def _naive_sliding_corr(x, a, b, w):
    m = x.shape[1]
    w = min(w, m)
    left = w // 2
    right = w - left
    out = np.zeros(m, dtype=np.float64)
    for t in range(m):
        lo = max(0, t - left)
        hi = min(m, t + right)
        sa = x[a, lo:hi]
        sb = x[b, lo:hi]
        if len(sa) < 2 or np.std(sa) <= 1e-12 or np.std(sb) <= 1e-12:
            out[t] = 0.0
        else:
            out[t] = np.clip(np.corrcoef(sa, sb)[0, 1], -1.0, 1.0)
    return out


def test_sliding_correlation_matches_naive_and_is_scale_invariant():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(4, 3, 120))
    # Constant segment, tiny-scale copy (e.g. Volts), and large-offset copy.
    X[1, 0, 30:70] = 5.0
    X[2] = X[0] * 1e-6
    X[3] = X[0] + 1e4
    pairs = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int64)
    windows = np.array([8, 15, 24], dtype=np.int64)
    got = compute_coupling_series(X, pairs, windows, measure="correlation")
    assert got.shape == (4, 3, 120)
    for i in range(4):
        for p, ((a, b), w) in enumerate(zip(pairs, windows)):
            expected = _naive_sliding_corr(X[i], int(a), int(b), int(w))
            np.testing.assert_allclose(got[i, p], expected, atol=1e-10)
    np.testing.assert_allclose(got[2], got[0], atol=1e-10)
    np.testing.assert_allclose(got[3], got[0], atol=1e-10)


def test_univariate_coupling_and_ts_are_noops():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 1, 60))
    y = np.arange(20) % 2
    pairs, windows = sample_coupling_spec(1, 60, 0)
    assert pairs.shape == (0, 2) and windows.shape == (0,)
    ts = TangentSpaceFeatures().fit(X)
    assert ts.transform(X).shape == (20, 0)
    base = ClassFloorTransform(n_shapelet_samples=200, random_state=0, hilbert=True)
    coup = ClassFloorTransform(
        n_shapelet_samples=200, random_state=0, hilbert=True, coupling="correlation"
    )
    np.testing.assert_array_equal(base.fit_transform(X, y), coup.fit_transform(X, y))


def test_unequal_length_and_two_channel_blocks():
    rng = np.random.default_rng(3)
    X = [rng.normal(size=(2, 20 + (i % 7) * 5)) for i in range(24)]
    y = np.arange(24) % 2
    tf = ClassFloorTransform(
        n_shapelet_samples=300, random_state=0, hilbert=True, coupling="correlation"
    )
    Z = tf.fit_transform(X, y)
    assert Z.shape[0] == 24
    assert tf.pool_stats_["coupling_pairs"] == 1
    assert tf.pool_stats_["representation"] == "raw+hilbert+couple"
    assert sum(tf.pool_stats_["representation_retained"].values()) == len(tf.shapelets)
    ts = TangentSpaceFeatures().fit(X)
    assert ts.transform(X).shape == (24, 3)


def make_burst_correlation_data(seed=0, n_train=80, n_test=80, length=300):
    """Two noise channels with identical per-channel marginals across classes.

    Class 0: independent standard normal throughout.
    Class 1: correlation rises to 0.8 during a 10% burst at a random position.
    """
    rng = np.random.default_rng(seed)
    burst = length // 10

    def sample_split(n):
        X = rng.normal(size=(n, 2, length))
        y = np.arange(n) % 2
        for i in range(n):
            if y[i] == 1:
                pos = int(rng.integers(0, length - burst + 1))
                eps = rng.normal(size=burst)
                X[i, 1, pos : pos + burst] = (
                    0.8 * X[i, 0, pos : pos + burst] + 0.6 * eps
                )
        return X, y

    X_train, y_train = sample_split(n_train)
    X_test, y_test = sample_split(n_test)
    return X_train, y_train, X_test, y_test


def test_synthetic_burst_correlation_separates_couple_from_c3_and_ts():
    X_tr, y_tr, X_te, y_te = make_burst_correlation_data(seed=42)
    accs = {}
    for arm in ("STC-C3", "STC-C3-TS", "STC-C3-Couple"):
        probs, _ = compare.evaluate(
            arm, X_tr, y_tr, X_te, seed=0, draws=2000, stc_steps=True, train_estimate=True
        )
        accs[arm] = float(np.mean(probs.argmax(1) == y_te))
    assert accs["STC-C3"] < 0.65, f"Expected STC-C3 near chance, got {accs}"
    assert accs["STC-C3-Couple"] >= 0.90, f"Expected STC-C3-Couple near perfect, got {accs}"
    assert accs["STC-C3-Couple"] - accs["STC-C3-TS"] >= 0.20, (
        f"Expected STC-C3-Couple well above STC-C3-TS, got {accs}"
    )


def test_mcr3_ts_combines_multichannel_and_tangent_space():
    rng = np.random.default_rng(11)
    X_tr = rng.normal(size=(36, 4, 60))
    y_tr = np.arange(36) % 3
    X_te = rng.normal(size=(18, 4, 60))
    ts = TangentSpaceFeatures()
    z_fit_tr = ts.fit_transform(X_tr)
    z_sep = TangentSpaceFeatures().fit(X_tr).transform(X_tr)
    np.testing.assert_array_equal(z_fit_tr, z_sep)
    _, mcr3 = compare.evaluate(
        "STC-C3-MCR3",
        X_tr,
        y_tr,
        X_te,
        seed=0,
        draws=300,
        trees=20,
        stc_steps=True,
        train_estimate=True,
    )
    probs, combo = compare.evaluate(
        "STC-C3-MCR3-TS",
        X_tr,
        y_tr,
        X_te,
        seed=0,
        draws=300,
        trees=20,
        stc_steps=True,
        train_estimate=True,
    )
    assert combo["dictionary_sha256"] == mcr3["dictionary_sha256"]
    assert combo["proposal_sha256"] == mcr3["proposal_sha256"]
    assert combo["ts_features_dim"] == 4 * 5 // 2
    assert combo["shapelet_width"] == mcr3["width"]
    assert np.allclose(probs.sum(axis=1), 1.0)
