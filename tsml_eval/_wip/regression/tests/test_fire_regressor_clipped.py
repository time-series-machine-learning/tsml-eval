"""Tests for FIRERegressor with a clipped Ridge head."""

import numpy as np
from aeon.testing.data_generation import make_example_3d_numpy

from tsml_eval._wip.regression import FIRERegressor, FIRERegressorClipped


def _data(seed=0):
    return make_example_3d_numpy(
        n_cases=30, n_timepoints=40, regression_target=True, random_state=seed
    )


def test_predictions_stay_in_training_range_on_extreme_inputs():
    X, y = _data()
    reg = FIRERegressorClipped(n_estimators=10, max_interval_depth=2, random_state=0)
    reg.fit(X, y)
    # far outside the training distribution, where Ridge alone extrapolates
    preds = reg.predict(X * 1e4)
    assert np.all(preds >= y.min() - 1e-9) and np.all(preds <= y.max() + 1e-9)


def test_matches_unclipped_when_ridge_in_range():
    X, y = _data()
    kwargs = dict(n_estimators=10, max_interval_depth=2, random_state=2)
    clipped = FIRERegressorClipped(clip_margin=1e6, **kwargs).fit(X, y)
    plain = FIRERegressor(**kwargs).fit(X, y)
    np.testing.assert_allclose(clipped.predict(X), plain.predict(X))


def test_margin_widens_range():
    X, y = _data()
    reg = FIRERegressorClipped(
        clip_margin=0.5, n_estimators=10, max_interval_depth=2, random_state=0
    ).fit(X, y)
    spread = y.max() - y.min()
    assert np.isclose(reg.target_low_, y.min() - 0.5 * spread)
    assert np.isclose(reg.target_high_, y.max() + 0.5 * spread)
