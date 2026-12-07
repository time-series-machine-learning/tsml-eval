"""Tests for the rebuilt FIRE: representations, features and the module ensemble."""

import numpy as np
import pytest
from aeon.testing.data_generation import make_example_3d_numpy

from tsml_eval._wip.fire import FIRE2Classifier, FIRE2Regressor
from tsml_eval._wip.fire._features import (
    N_FEATURES,
    interval_features,
    random_intervals,
)
from tsml_eval._wip.fire._representations import (
    REPRESENTATIONS,
    ARResiduals,
    make_representation,
)

SMALL = dict(n_intervals=6, n_estimators=10)


@pytest.mark.parametrize("name", list(REPRESENTATIONS))
def test_representation_shapes(name):
    X, _ = make_example_3d_numpy(n_cases=8, n_channels=2, n_timepoints=40)
    out = make_representation(name).fit_transform(X, 0)
    assert out.ndim == 3 and out.shape[:2] == (8, 2)
    assert np.isfinite(out).all()
    expected = {"base": 40, "diff1": 39, "pgram": 32, "henv": 40, "hfreq": 39}
    if name in expected:
        assert out.shape[2] == expected[name]


def test_hilbert_envelope_of_a_sinusoid_is_flat():
    t = np.arange(512)
    X = (3 * np.sin(2 * np.pi * t / 32))[None, None, :]
    env = make_representation("henv").transform(X)[0, 0, 64:-64]
    np.testing.assert_allclose(env, 3, atol=0.05)
    freq = make_representation("hfreq").transform(X)[0, 0, 64:-64]
    np.testing.assert_allclose(freq, 1 / 32, atol=1e-3)


def test_ar_residuals_recover_the_noise():
    # AR(1) with phi=0.8: the pooled fit should whiten the series
    rng = np.random.default_rng(0)
    n, m = 50, 200
    e = rng.normal(size=(n, m))
    x = np.zeros((n, m))
    for t in range(1, m):
        x[:, t] = 0.8 * x[:, t - 1] + e[:, t]
    rep = ARResiduals(max_p=5).fit(x[:, None, :])
    r = rep.transform(x[:, None, :])[:, 0, :]
    assert abs(rep.models_[0][1][0] - 0.8) < 0.05
    assert r.shape == (n, m - rep.p_)
    np.testing.assert_allclose(r.std(), 1.0, atol=0.05)


def test_ar_order_capped_by_series_length():
    X, _ = make_example_3d_numpy(n_cases=10, n_timepoints=12)
    rep = ARResiduals().fit(X)
    assert rep.p_ <= 3


def test_interval_features_match_numpy():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(3, 2, 30))
    intervals = random_intervals(5, 2, 30, rng)
    F = interval_features(X, intervals)
    assert F.shape == (3, 5 * N_FEATURES)
    ch, a, b = intervals[2]
    x = X[1, ch, a:b]
    got = F[1, 2 * N_FEATURES : 3 * N_FEATURES]
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    np.testing.assert_allclose(
        got[[0, 1, 3, 4, 5, 6]], [x.mean(), x.std(), med, q3 - q1, x.min(), x.max()]
    )
    np.testing.assert_allclose(got[2], np.polyfit(np.arange(len(x)), x, 1)[0])
    np.testing.assert_allclose(got[8], np.mean(x > x.mean()))


def test_intervals_valid_on_short_series():
    rng = np.random.default_rng(0)
    iv = random_intervals(20, 1, 2, rng)
    assert (iv[:, 1] == 0).all() and (iv[:, 2] == 2).all()
    iv = random_intervals(50, 3, 40, rng)
    assert (iv[:, 2] - iv[:, 1] >= 3).all() and (iv[:, 2] <= 40).all()
    assert (iv[:, 2] - iv[:, 1] <= 20).all()


def test_classifier_weights_and_train_estimate():
    X, y = make_example_3d_numpy(n_cases=30, n_channels=2, n_timepoints=40)
    clf = FIRE2Classifier(random_state=0, **SMALL)
    proba = clf.fit_predict_proba(X, y)
    assert proba.shape == (30, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    names = [m[0] for m in clf.module_summary()]
    assert names == list(clf.representations)
    np.testing.assert_allclose(clf.module_weights_, clf.module_scores_**4)
    test = clf.predict_proba(X)
    np.testing.assert_allclose(test.sum(axis=1), 1.0)


def test_classifier_deterministic():
    X, y = make_example_3d_numpy(n_cases=20, n_timepoints=30)
    a = FIRE2Classifier(random_state=5, **SMALL).fit(X, y).predict_proba(X)
    b = FIRE2Classifier(random_state=5, **SMALL).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, b)


def test_single_module_equals_its_own_predictions():
    X, y = make_example_3d_numpy(n_cases=20, n_timepoints=30)
    clf = FIRE2Classifier(representations=("henv",), random_state=0, **SMALL).fit(X, y)
    m = clf.modules_[0]
    np.testing.assert_allclose(
        clf.predict_proba(X), m.estimator.predict_proba(m.features(X))
    )


def test_regressor_weights_favour_lower_error():
    X, y = make_example_3d_numpy(
        n_cases=30, n_timepoints=40, regression_target=True, random_state=0
    )
    reg = FIRE2Regressor(random_state=0, **SMALL)
    train = reg.fit_predict(X, y)
    assert train.shape == (30,) and np.isfinite(train).all()
    mse, w = reg.module_scores_, reg.module_weights_
    assert w[np.argmin(mse)] == pytest.approx(1.0)
    assert np.all(np.diff(w[np.argsort(mse)]) <= 1e-12)
    pred = reg.predict(X)
    assert y.min() <= pred.min() and pred.max() <= y.max()


def test_unknown_representation():
    X, y = make_example_3d_numpy(n_cases=10, n_timepoints=20)
    with pytest.raises(ValueError, match="Unknown representation"):
        FIRE2Classifier(representations=("base", "bogus"), **SMALL).fit(X, y)


def test_refit_full_keeps_oob_and_predicts_with_full_forest():
    X, y = make_example_3d_numpy(n_cases=20, n_channels=1, n_timepoints=30)
    kw = dict(representations=("base", "diff1"), n_intervals=5, n_estimators=10)
    bag = FIRE2Classifier(random_state=0, **kw).fit(X, y)
    full = FIRE2Classifier(refit_full=True, random_state=0, **kw).fit(X, y)
    # same intervals and bagged forests, so the same weights and train estimate
    np.testing.assert_array_equal(bag.module_weights_, full.module_weights_)
    for a, b in zip(bag.modules_, full.modules_):
        np.testing.assert_array_equal(a.intervals, b.intervals)
        assert b.estimator.bootstrap is False and a.estimator.bootstrap is True
    np.testing.assert_allclose(
        FIRE2Classifier(random_state=0, **kw).fit_predict_proba(X, y),
        FIRE2Classifier(refit_full=True, random_state=0, **kw).fit_predict_proba(X, y),
    )
    np.testing.assert_allclose(full.predict_proba(X).sum(axis=1), 1.0)


def test_refit_full_regressor():
    X, y = make_example_3d_numpy(
        n_cases=20, n_channels=2, n_timepoints=30, regression_target=True
    )
    reg = FIRE2Regressor(
        refit_full=True, n_intervals=5, n_estimators=10, random_state=0,
        representations=("base", "cov"),
    ).fit(X, y)
    assert np.isfinite(reg.predict(X)).all()
    assert all(m.estimator.bootstrap is False for m in reg.modules_)


@pytest.mark.parametrize("refit_full", [False, True])
def test_joint_forest(refit_full):
    X, y = make_example_3d_numpy(n_cases=20, n_channels=2, n_timepoints=30)
    kw = dict(representations=("base", "diff1", "cov"), n_intervals=5, n_estimators=10)
    mod = FIRE2Classifier(random_state=0, **kw).fit(X, y)
    joint = FIRE2Classifier(
        joint=True, refit_full=refit_full, random_state=0, **kw
    ).fit(X, y)
    # same intervals as the modular fit, one forest over all their features
    F = joint._forests_and_features(X)
    assert len(F) == 1
    np.testing.assert_allclose(
        F[0][1], np.hstack([f for _, f in mod._forests_and_features(X)])
    )
    assert len(joint.module_summary()) == 1
    np.testing.assert_allclose(joint.predict_proba(X).sum(axis=1), 1.0)
    np.testing.assert_allclose(joint.fit_predict_proba(X, y).sum(axis=1), 1.0)


def test_joint_regressor():
    X, y = make_example_3d_numpy(
        n_cases=20, n_channels=1, n_timepoints=30, regression_target=True
    )
    reg = FIRE2Regressor(
        joint=True, representations=("base", "pgram"), n_intervals=5,
        n_estimators=10, random_state=0,
    ).fit(X, y)
    assert np.isfinite(reg.predict(X)).all()
    assert np.isfinite(reg.fit_predict(X, y)).all()
