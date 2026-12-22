"""RDST and Shapeleter with PreVal keep aeon's features and change only the head."""

import numpy as np
import pytest
from sklearn.linear_model import RidgeClassifierCV

from tsml_eval._wip.shapelet_transform import _preval_comparators as preval
from tsml_eval._wip.shapelet_transform._probability_heads import ProbabilityHead
from tsml_eval.experiments import get_classifier_by_name


def _data(k=3):
    rng = np.random.default_rng(0)
    y = np.arange(48) % k
    X = rng.normal(size=(48, 1, 60))
    X[y == 1, 0, 10:25] += 2.0
    X[y == 2, 0, 30:45] -= 2.0
    return X, np.array(["b", "a", "c"])[y]


def _check(probs, clf, X, y):
    np.testing.assert_allclose(probs.sum(1), 1)
    assert list(clf.classes_) == sorted(set(y))
    np.testing.assert_array_equal(clf.predict(X), clf.classes_[probs.argmax(1)])
    # Real probabilities, not votes.
    assert ((probs > 0) & (probs < 1)).any()
    assert np.mean(clf.predict(X) == y) > 0.8


@pytest.mark.parametrize("k", [2, 3])
def test_rdst(k):
    X, y = _data(k)
    aeon = get_classifier_by_name("RDST", random_state=0, max_shapelets=200)
    clf = get_classifier_by_name("RDST-PreVal", random_state=0, max_shapelets=200)
    aeon.fit(X[:30], y[:30])
    probs = clf.fit(X[:30], y[:30]).predict_proba(X[30:])
    _check(probs, clf, X[30:], y[30:])
    F, G = aeon.transformer_.transform(X[:30]), aeon.transformer_.transform(X[30:])
    np.testing.assert_array_equal(clf.transformer_.transform(X[30:]), G)
    head = ProbabilityHead().fit(F, y[:30])
    np.testing.assert_allclose(probs, head.predict_proba(G), atol=1e-3)


@pytest.mark.parametrize("k", [2, 3])
def test_shapeleter(k):
    pytest.importorskip("aeon.classification.shapelet_based._shapeleter")
    X, y = _data(k)
    small = dict(random_state=0, max_shapelets=400, per_shapelets=50, max_iter=5)
    aeon = get_classifier_by_name("Shapeleter", **small).fit(X[:30], y[:30])
    clf = get_classifier_by_name("Shapeleter-PreVal", **small)
    probs = clf.fit(X[:30], y[:30]).predict_proba(X[30:])
    _check(probs, clf, X[30:], y[30:])
    # The views are aeon's: its ridge classifiers predict the same from them.
    from aeon.classification.shapelet_based import _shapeleter

    def groups(X):
        series = _shapeleter._generate_series_representations(X)
        return [t._transform_groups(s) for t, s in zip(clf.transformers_, series)]

    train = preval._shapeleter_views(groups(X[:30]))
    test = preval._shapeleter_views(groups(X[30:]))
    for i, (a, b, view) in enumerate(zip(train, test, aeon._assemble_views(X[30:]))):
        np.testing.assert_allclose(np.sort(b, 1), np.sort(view, 1), atol=1e-5)
        ridge = RidgeClassifierCV(alphas=np.logspace(-4, 4, 20)).fit(a, y[:30])
        expected = getattr(aeon, f"clf_v{i}_").predict(view)
        np.testing.assert_array_equal(ridge.predict(b), expected)
