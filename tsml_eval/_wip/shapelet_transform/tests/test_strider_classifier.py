"""STRIDERClassifier is the adopted experiment arm."""

import numpy as np
import pytest
from aeon.classification.base import BaseClassifier

from tsml_eval._wip.shapelet_transform import compare
from tsml_eval._wip.shapelet_transform._strider_classifier import STRIDERClassifier
from tsml_eval._wip.shapelet_transform.tests.test_fast_kernels import _collection
from tsml_eval.experiments import get_classifier_by_name

NAME = "STC-C3-Lean-S1000-K2000{}-LenSet"
SMALL = dict(draws=400)


def _data(kind, channels):
    X, y = _collection(kind)
    X = X[:, :channels] if isinstance(X, np.ndarray) else [x[:channels] for x in X]
    return X, np.array(["b", "a", "c"])[y]


@pytest.mark.parametrize("train_estimate", [False, True])
@pytest.mark.parametrize("kind", ["plain", "unequal"])
@pytest.mark.parametrize("channels", [1, 2])
def test_same_as_experiment(channels, kind, train_estimate):
    """The same probabilities, bit for bit, as the arm behind the stored results."""
    X, y = _data(kind, channels)
    name = NAME.format("" if channels == 1 else "-MCR3")
    expected, info = compare.evaluate(
        name, X[:36], y[:36], X[36:], seed=3, stc_steps=True,
        train_estimate=train_estimate, **SMALL,
    )
    clf = STRIDERClassifier(random_state=3, **SMALL)
    if train_estimate:
        own = clf.fit_predict_proba(X[:36], y[:36])
        np.testing.assert_array_equal(own, info["oob_probabilities"])
    else:
        clf.fit(X[:36], y[:36])
    np.testing.assert_array_equal(clf.predict_proba(X[36:]), expected)


def test_threads_and_names():
    """Threads change only the ridge, slightly, and the name finds the class."""
    X, y = _data("plain", 2)
    one = get_classifier_by_name("STRIDER", random_state=1, n_jobs=1)
    three = get_classifier_by_name("STRIDER", random_state=1, n_jobs=3)
    assert isinstance(one, STRIDERClassifier) and isinstance(one, BaseClassifier)
    assert (one.draws, one.max_shapelets, one.trees) == (10000, 2000, 200)
    for clf in (one, three):
        clf.set_params(draws=300, trees=10)
        clf.fit(X[:36], y[:36])
    F, G = (clf.transform_.transform(X[36:]) for clf in (one, three))
    np.testing.assert_array_equal(F, G)
    np.testing.assert_array_equal(
        *(clf.heads_["forest"].predict_proba(F) for clf in (one, three))
    )
    # The ridge's softmax scale is found to a tolerance, so rounding shows in it.
    np.testing.assert_allclose(
        one.predict_proba(X[36:]), three.predict_proba(X[36:]), atol=0.01
    )
    assert set(one.fit_seconds_) == {"transform", "forest", "ridge"}
    assert one.predict(X[36:]).dtype == y.dtype


def test_device():
    """With a device, the transform agrees and the head uses the torch forest."""
    pytest.importorskip("torch")
    from tsml_eval._wip.shapelet_transform._torch_forest import TorchRotationForest

    X, y = _data("plain", 2)
    cpu = STRIDERClassifier(draws=300, trees=10).fit(X[:36], y[:36])
    gpu = STRIDERClassifier(draws=300, trees=10, device="cpu").fit(X[:36], y[:36])
    assert isinstance(gpu.heads_["forest"], TorchRotationForest)
    assert gpu.heads_["forest"].n_estimators == 10
    np.testing.assert_allclose(
        cpu.transform_.transform(X), gpu.transform_.transform(X), atol=1e-4
    )
    assert np.mean(gpu.predict(X[36:]) == y[36:]) > 0.6
