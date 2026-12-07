"""Tests for PULSAR with FIRE's interval features in its candidate pool."""

import numpy as np
from aeon.testing.data_generation import make_example_3d_numpy

from tsml_eval._wip.classification._pulsar import PULSARClassifier
from tsml_eval._wip.classification._pulsar_fire import PULSARFIRE

_SMALL = dict(
    interval_lengths=(3,),
    max_dilation=2,
    hierarchical_depth=2,
    n_estimators=5,
    random_state=0,
)


def test_fire_block_is_appended_to_pulsar_candidates():
    X, y = make_example_3d_numpy(n_cases=20, n_timepoints=60, random_state=0)
    base = PULSARClassifier(**_SMALL).fit(X, y)
    clf = PULSARFIRE(fire_max_interval_depth=2, **_SMALL).fit(X, y)
    n_fire = clf.n_fire_features_
    assert n_fire > 0
    assert clf.n_candidate_features_ == base.n_candidate_features_ + n_fire
    assert len(clf.candidate_feature_metadata_) == clf.n_candidate_features_
    assert clf.n_global_features_ == base.n_global_features_
    # the PULSAR part of the candidates is unchanged
    _, cand_a, _ = base._feature_transform(X, False)
    _, cand_b, _ = clf._feature_transform(X, False)
    np.testing.assert_array_equal(cand_b[:, : cand_a.shape[1]], cand_a)
    proba = clf.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert np.isfinite(proba).all()


def test_pulsar_fire_multivariate_and_name():
    from tsml_eval.experiments import get_classifier_by_name

    assert isinstance(get_classifier_by_name("PULSAR-FIRE"), PULSARFIRE)
    X, y = make_example_3d_numpy(
        n_cases=20, n_channels=2, n_timepoints=40, random_state=1
    )
    clf = PULSARFIRE(fire_max_interval_depth=2, **_SMALL).fit(X, y)
    assert len(clf.candidate_feature_metadata_) == clf.n_candidate_features_
    np.testing.assert_allclose(clf.predict_proba(X).sum(axis=1), 1.0)
