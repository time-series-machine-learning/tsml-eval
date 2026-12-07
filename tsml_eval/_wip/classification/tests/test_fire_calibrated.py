"""Tests for FIRE with calibrated heads."""

import numpy as np
from aeon.testing.data_generation import make_example_3d_numpy
from sklearn.calibration import CalibratedClassifierCV

from tsml_eval._wip.classification import FIRE, FIRECalibrated


def _data(n_cases=30, n_channels=1, n_classes=2, seed=0):
    return make_example_3d_numpy(
        n_cases=n_cases,
        n_channels=n_channels,
        n_timepoints=40,
        n_labels=n_classes,
        random_state=seed,
    )


def test_heads_are_calibrated_and_probabilities_valid():
    X, y = _data(n_classes=3)
    clf = FIRECalibrated(n_estimators=10, max_interval_depth=2, random_state=0)
    clf.fit(X, y)
    assert set(clf._heads_) == {"extratrees", "ridge"}
    assert all(isinstance(h, CalibratedClassifierCV) for h in clf._heads_.values())
    proba = clf.predict_proba(X)
    assert proba.shape == (len(X), 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert np.all(proba >= 0)


def test_ridge_calibrator_reads_raw_decision_function():
    X, y = _data()
    clf = FIRECalibrated(
        heads=("ridge",), n_estimators=10, max_interval_depth=2, random_state=0
    )
    clf.fit(X, y)
    calibrated = clf._heads_["ridge"].calibrated_classifiers_[0]
    # the Ridge pipeline is calibrated directly, not through a softmax
    assert type(calibrated.estimator).__name__ == "Pipeline"


def test_same_transform_as_fire():
    X, y = _data()
    fire = FIRE(n_estimators=10, max_interval_depth=2, random_state=1).fit(X, y)
    cal = FIRECalibrated(n_estimators=10, max_interval_depth=2, random_state=1).fit(
        X, y
    )
    np.testing.assert_array_equal(fire._keep_cols_, cal._keep_cols_)
    np.testing.assert_array_equal(fire._transform_kept(X), cal._transform_kept(X))


def test_seeded_determinism():
    X, y = _data()
    a = FIRECalibrated(n_estimators=10, max_interval_depth=2, random_state=3)
    b = FIRECalibrated(n_estimators=10, max_interval_depth=2, random_state=3)
    np.testing.assert_array_equal(
        a.fit(X, y).predict_proba(X), b.fit(X, y).predict_proba(X)
    )


def test_small_classes_fall_back():
    # smallest class has 3 cases: fitted head plus 3-fold sigmoid on top
    X, y = _data(n_cases=13)
    y = np.array(["a"] * 10 + ["b"] * 3)
    clf = FIRECalibrated(n_estimators=10, max_interval_depth=2, random_state=0)
    proba = clf.fit(X, y).predict_proba(X)
    assert all(isinstance(h, CalibratedClassifierCV) for h in clf._heads_.values())
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)

    # a singleton class leaves the heads uncalibrated
    y = np.array(["a"] * 12 + ["b"])
    clf = FIRECalibrated(n_estimators=10, max_interval_depth=2, random_state=0)
    proba = clf.fit(X, y).predict_proba(X)
    assert not any(
        isinstance(h, CalibratedClassifierCV) for h in clf._heads_.values()
    )
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_multivariate():
    X, y = _data(n_channels=3)
    clf = FIRECalibrated(n_estimators=10, max_interval_depth=2, random_state=0)
    assert clf.fit(X, y).predict(X).shape == (len(X),)
