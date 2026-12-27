"""Missing values and short cases are handled as in the stored experiments."""

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import compare
from tsml_eval._wip.shapelet_transform._series import fill_missing, pad_short
from tsml_eval._wip.shapelet_transform._strider_classifier import STRIDERClassifier
from tsml_eval._wip.shapelet_transform._strider_regressor import STRIDERRegressor
from tsml_eval._wip.shapelet_transform.confirmation import _pad_test
from tsml_eval._wip.shapelet_transform.tests.test_fast_kernels import _collection


def _gaps(kind):
    X, y = _collection(kind)
    X = X.copy() if isinstance(X, np.ndarray) else [x.copy() for x in X]
    X[0][0, 3:7] = np.nan
    X[1][0, :2] = np.nan
    X[2][1, -4:] = np.nan
    X[3][1] = np.nan
    X[40][0, 5] = np.nan
    return X, y


def _copy(X):
    return X.copy() if isinstance(X, np.ndarray) else [x.copy() for x in X]


@pytest.mark.parametrize("kind", ["plain", "unequal"])
def test_fill_missing(kind):
    """The experiments' values, without changing the input."""
    X, _ = _gaps(kind)
    before, expected = _copy(X), _copy(X)
    compare._interpolate_missing(expected)
    out = fill_missing(X)
    for a, b, c, d in zip(out, expected, X, before):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(c, d)
        assert not np.isnan(a).any()
    assert fill_missing(out) is out


def test_pad_short():
    """The experiments' padding, and nothing when no case is short."""
    X, _ = _collection("unequal")
    shortest = min(x.shape[1] for x in X)
    test = [X[0][:, :7], X[1]]
    for a, b in zip(pad_short(test, shortest), _pad_test(X, test)[0]):
        np.testing.assert_array_equal(a, b)
    assert pad_short(X, shortest) is X


@pytest.mark.parametrize("train_estimate", [False, True])
@pytest.mark.parametrize("kind", ["plain", "unequal"])
def test_classifier_same_as_experiment(kind, train_estimate):
    """Bit for bit the stored arm's model on data with gaps and a short test case."""
    X, y = _gaps(kind)
    filled = _copy(X)
    compare._interpolate_missing(filled)
    test, own_test = filled[36:], X[36:]
    if kind == "unequal":
        test = _pad_test(filled[:36], [filled[36][:, :7], *filled[37:]])[0]
        own_test = [X[36][:, :7], *X[37:]]
    expected, info = compare.evaluate(
        "STC-C3-Lean-S1000-K2000-MCR3-LenSet", filled[:36], y[:36], test, seed=3,
        stc_steps=True, draws=400, train_estimate=train_estimate,
    )
    clf = STRIDERClassifier(draws=400, random_state=3)
    if train_estimate:
        np.testing.assert_array_equal(
            clf.fit_predict_proba(X[:36], y[:36]), info["oob_probabilities"]
        )
    else:
        clf.fit(X[:36], y[:36])
    np.testing.assert_array_equal(clf.predict_proba(own_test), expected)


@pytest.mark.parametrize("kind", ["plain", "unequal"])
def test_regressor(kind):
    """The model of the filled series."""
    X, y = _gaps(kind)
    y = y + np.linspace(0, 1, len(y))
    filled = fill_missing(X)
    own, other = (
        STRIDERRegressor(draws=300, trees=10).fit(data[:36], y[:36])
        for data in (X, filled)
    )
    np.testing.assert_array_equal(own.predict(X[36:]), other.predict(filled[36:]))
    assert set(own.train_predictions(X[:36], y[:36])) == {"forest", "ridge"}
    assert np.isfinite(own.predict([X[36][:, :7], X[37]])).all()
