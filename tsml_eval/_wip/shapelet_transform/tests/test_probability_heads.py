"""Tests for the head ensemble candidates with probabilities."""

import inspect

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform._probability_heads import (
    KINDS,
    RBF_C,
    PrevalidatedRidge,
    ProbabilityHead,
    _folds,
)


def _data(n=60, p=8, k=3, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % k
    # Unscaled features: the heads must standardise.
    X = rng.normal(size=(n, p)) * 3 + 10
    # One informative feature per class, so linear one-vs-rest heads can separate them.
    X[np.arange(n), y] += 10
    return X, y


def test_prevalidated_ridge_matches_aeon():
    from sklearn.preprocessing import StandardScaler

    module = pytest.importorskip(
        "aeon.classification.sklearn._prevalidated_ridge_classifier"
    )
    if "Y_signed" not in inspect.getsource(module):
        pytest.skip("this aeon predates the calibration fix")
    for k in (2, 3):
        X, y = _data(k=k)
        Z = StandardScaler().fit_transform(X)
        ours = PrevalidatedRidge().fit(Z, y)
        ref = module.PrevalidatedRidgeClassifier().fit(Z, y)
        np.testing.assert_allclose(ours.predict_proba(Z), ref.predict_proba(Z), atol=1e-5)
        assert ours.lambda_ == ref.lambda_


def test_prevalidated_ridge_loo_is_out_of_sample():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 200))
    y = rng.integers(0, 2, 80)
    model = PrevalidatedRidge(lambdas=[1e-3]).fit(X, y)
    assert abs(np.mean(model.loo_proba_.argmax(1) == y) - 0.5) < 0.2
    np.testing.assert_allclose(model.loo_proba_.sum(1), 1, rtol=0, atol=1e-12)


@pytest.mark.parametrize("kind", KINDS)
def test_heads_fit_predict_and_estimate(kind):
    X, y = _data()
    labels = np.array(["a", "b", "c"])[y]
    head = ProbabilityHead(kind=kind, random_state=0).fit(X[:45], labels[:45])
    probs = head.predict_proba(X[45:])
    assert probs.shape == (15, 3) and np.allclose(probs.sum(1), 1)
    assert np.mean(head.predict(X[45:]) == labels[45:]) >= 0.8
    other = ProbabilityHead(kind=kind, random_state=0)
    train = other.fit_predict_proba(X[:45], labels[:45])
    # The train estimate does not change the fitted head.
    np.testing.assert_allclose(other.predict_proba(X[45:]), probs)
    assert train.shape == (45, 3) and np.allclose(train.sum(1), 1)
    assert np.mean(train.argmax(1) == y[:45]) >= 0.7


@pytest.mark.parametrize("kind", KINDS)
def test_train_estimate_is_out_of_sample(kind):
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 30))
    y = rng.permutation(np.arange(60) % 2)
    train = ProbabilityHead(kind=kind, random_state=0).fit_predict_proba(X, y)
    assert abs(np.mean(train.argmax(1) == y) - 0.5) < 0.2


@pytest.mark.parametrize("kind", KINDS)
def test_tiny_classes(kind):
    X, y = _data(n=40, k=2)
    X = np.vstack([X, X[:1] + 5, X[1:3] - 5])
    y = np.concatenate([y, [2, 3, 3]])
    head = ProbabilityHead(kind=kind, random_state=0)
    train = head.fit_predict_proba(X, y)
    assert train.shape == (43, 4) and np.isfinite(train).all()
    np.testing.assert_allclose(train.sum(1), 1)
    assert head.predict_proba(X).shape == (43, 4)


def test_rbf_search_and_fixed_params():
    X, y = _data()
    head = ProbabilityHead(kind="rbf-svm", random_state=0).fit(X, y)
    assert head.best_params_["C"] in RBF_C and hasattr(head, "search_score_")
    fixed = ProbabilityHead(kind="rbf-svm", random_state=0, rbf_params=head.best_params_)
    fixed.fit(X, y)
    assert not hasattr(fixed, "search_score_")
    np.testing.assert_allclose(fixed.predict_proba(X), head.predict_proba(X))


def test_folds_and_bad_inputs():
    assert len(_folds(np.array([0] * 10 + [1] * 3), 5, 0)) == 3
    assert len(_folds(np.array([0] * 10 + [1]), 5, 0)) == 2
    X, y = _data()
    one = ProbabilityHead(kind="mlp", random_state=0)
    np.testing.assert_array_equal(one.fit_predict_proba(X, np.zeros(60)), 1)
    with pytest.raises(ValueError, match="kind"):
        ProbabilityHead(kind="knn").fit(X, y)
    with pytest.raises(ValueError, match="n_folds"):
        ProbabilityHead(n_folds=1).fit(X, y)
