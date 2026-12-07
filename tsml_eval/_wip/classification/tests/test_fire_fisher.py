"""Tests for FIRE with Fisher feature selection."""

import numpy as np
from aeon.testing.data_generation import make_example_3d_numpy

from tsml_eval._wip.classification import FIRE
from tsml_eval._wip.classification._fire_fisher import FIREFisher, fisher_scores


def test_fisher_scores_rank_the_separating_column_first():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 20)
    X = rng.normal(size=(40, 3))
    X[:, 1] += 3 * y
    assert np.argmax(fisher_scores(X, y)) == 1


def test_selection_keeps_the_percentage_and_applies_at_predict():
    X, y = make_example_3d_numpy(n_cases=20, n_timepoints=40, random_state=0)
    full = FIRE(max_interval_depth=2, n_estimators=5, random_state=0).fit(X, y)
    sel = FIREFisher(40, max_interval_depth=2, n_estimators=5, random_state=0)
    sel.fit(X, y)
    assert sel.n_features_used_ == int(full.n_features_used_ * 0.4)
    # the narrowed mask is a subset of the constant filter's mask
    assert not (sel._keep_cols_ & ~full._keep_cols_).any()
    proba = sel.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert sel._transform_kept(X).shape[1] == sel.n_features_used_


def test_hundred_percent_matches_fire():
    X, y = make_example_3d_numpy(n_cases=20, n_timepoints=40, random_state=1)
    a = FIRE(max_interval_depth=2, n_estimators=5, random_state=0).fit(X, y)
    b = FIREFisher(100, max_interval_depth=2, n_estimators=5, random_state=0)
    np.testing.assert_allclose(a.predict_proba(X), b.fit(X, y).predict_proba(X))
