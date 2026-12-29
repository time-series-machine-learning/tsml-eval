"""Tests for LITE on raw series, differences and Hilbert."""

import numpy as np
import pytest

from tsml_eval._wip.lite._lite_views import (
    VIEWS,
    LITEViewClassifier,
    LITEViewsClassifier,
    _seed,
    _view,
)
from tsml_eval._wip.shapelet_transform._class_floor import add_representations
from tsml_eval.experiments import get_classifier_by_name


def _data(n_channels=1, scale=1.0):
    rng = np.random.default_rng(0)
    X = scale * rng.normal(size=(12, n_channels, 40)).cumsum(axis=-1)
    return X, np.array(["a", "b"] * 6)


def test_views_match_strider():
    """The three views are the blocks STRIDER uses."""
    X, _ = _data(2)
    blocks = np.concatenate([_view(X, v) for v in VIEWS], axis=1)
    np.testing.assert_array_equal(blocks, add_representations(X, True, True))
    with pytest.raises(ValueError, match="view must be"):
        _view(X, "acf")


@pytest.mark.parametrize(
    "name,view,member",
    [
        ("LITE-Raw-6", "raw", 6),
        ("LITE-Diff-2", "diff", 2),
        ("LITE-Hilbert-1", "hilbert", 1),
    ],
)
def test_names(name, view, member):
    """Pilot names give the right view, network and seed."""
    c = get_classifier_by_name(name, random_state=3)
    assert (c.view, c.member, c.random_state, c.n_epochs) == (view, member, 3, 1500)


def test_seeds_differ():
    """Every network and resample has its own seed."""
    seeds = {_seed(r, v, m) for r in range(30) for v in VIEWS for m in range(1, 7)}
    assert len(seeds) == 30 * 3 * 6


def test_ensemble_is_the_mean_of_its_networks():
    """Single networks, fitted alone, average to the ensemble."""
    pytest.importorskip("tensorflow")
    X, y = _data()
    ens = LITEViewsClassifier(n_per_view=1, n_epochs=2, random_state=1).fit(X, y)
    alone = [
        LITEViewClassifier(view=v, n_epochs=2, random_state=1)
        .fit(X, y)
        .predict_proba(X)
        for v in VIEWS
    ]
    p = ens.predict_proba(X)
    np.testing.assert_allclose(p, np.mean(alone, axis=0), atol=1e-4)
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-5)
    assert set(ens.predict(X)) <= {"a", "b"}


def test_difference_scale_comes_from_the_training_data():
    """Differences get the raw spread, and a flat channel is left alone."""
    pytest.importorskip("tensorflow")
    X, y = _data(2)
    X[:, 1] = 5.0
    c = LITEViewClassifier("diff", use_litemv=True, n_epochs=1, random_state=0)
    c.fit(X, y)
    want = X[:, 0].std() / _view(X, "diff")[:, 0].std()
    np.testing.assert_allclose(c.scale_[0, :, 0], [want, 1.0])
    assert c.predict_proba(X[:3]).shape == (3, 2)
