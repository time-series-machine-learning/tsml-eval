"""Tests for the FIRE channel-covariance module."""

import numpy as np
import pytest
from aeon.testing.data_generation import make_example_3d_numpy
from scipy.linalg import logm
from sklearn.covariance import OAS

from tsml_eval._wip.fire import FIRE2Classifier
from tsml_eval._wip.fire._covariance import (
    CovarianceModule,
    _logm_spd,
    delay_embed,
    oas_covariances,
)


def test_oas_matches_sklearn():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(4, 5, 30)) * np.array([1, 2, 3, 0.5, 1])[None, :, None]
    ours = oas_covariances(W)
    for i in range(4):
        np.testing.assert_allclose(ours[i], OAS().fit(W[i].T).covariance_, atol=1e-12)


def test_logm_matches_scipy():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(3, 4, 10))
    C = np.einsum("nil,njl->nij", A, A) / 10 + 0.1 * np.eye(4)
    ours = _logm_spd(C)
    for i in range(3):
        np.testing.assert_allclose(ours[i], logm(C[i]).real, atol=1e-10)


def test_logm_survives_a_constant_window():
    C = oas_covariances(np.zeros((2, 3, 10)))
    assert np.isfinite(_logm_spd(C)).all()


def test_delay_embedding():
    X = np.arange(10.0)[None, None, :]
    Z = delay_embed(X, 3, lag=2)
    assert Z.shape == (1, 3, 6)
    np.testing.assert_array_equal(Z[0, :, 0], [0, 2, 4])
    # too short for the requested dimension: the dimension shrinks
    assert delay_embed(np.zeros((1, 1, 5)), 8).shape[2] >= 2


def test_feature_counts_and_full_interval():
    rng = np.random.default_rng(0)
    X, _ = make_example_3d_numpy(n_cases=6, n_channels=3, n_timepoints=40)
    mod = CovarianceModule(5)
    F = mod.fit(X, rng)
    # 3 channels: all used, 6 features per interval, plus the full-length interval
    assert F.shape == (6, 6 * 6)
    a, b, chans = mod.intervals_[0]
    assert (a, b) == (0, 40) and list(chans) == [0, 1, 2]
    np.testing.assert_allclose(mod.features(X), F)


def test_channel_subsets_when_many_channels():
    rng = np.random.default_rng(0)
    X, _ = make_example_3d_numpy(n_cases=6, n_channels=20, n_timepoints=50)
    mod = CovarianceModule(4, max_channels=8)
    F = mod.fit(X, rng)
    assert F.shape == (6, 5 * 36)
    assert all(len(ch) == 8 for _, _, ch in mod.intervals_)


def test_univariate_is_embedded():
    rng = np.random.default_rng(0)
    X, _ = make_example_3d_numpy(n_cases=6, n_channels=1, n_timepoints=40)
    F = CovarianceModule(3, embed_dim=4).fit(X, rng)
    assert F.shape == (6, 4 * 10)


def test_reference_is_training_mean():
    rng = np.random.default_rng(0)
    X, _ = make_example_3d_numpy(n_cases=8, n_channels=4, n_timepoints=40)
    F = CovarianceModule(2).fit(X, rng)
    np.testing.assert_allclose(F.mean(axis=0), 0, atol=1e-10)


@pytest.mark.parametrize("name", ["cov", "cov_henv", "cov_resid"])
def test_classifier_with_covariance_modules(name):
    X, y = make_example_3d_numpy(n_cases=20, n_channels=3, n_timepoints=40)
    clf = FIRE2Classifier(
        representations=("base", name), n_intervals=4, n_estimators=10, random_state=0
    )
    proba = clf.fit(X, y).predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert [m[0] for m in clf.module_summary()] == ["base", name]
