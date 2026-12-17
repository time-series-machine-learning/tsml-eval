"""Tests for the deep shapelet classifiers (CPU, tiny configurations)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from aeon.testing.estimator_checking import check_estimator  # noqa: E402
from sklearn.base import clone  # noqa: E402

from tsml_eval._wip.deep_shapelets import (  # noqa: E402
    CSLClassifier,
    InterpGNClassifier,
    MILLETClassifier,
    SBMClassifier,
    ShapeConvClassifier,
    SoftShapeClassifier,
)
from tsml_eval._wip.deep_shapelets._base import _softmax  # noqa: E402
from tsml_eval._wip.deep_shapelets._csl import select_svc_c  # noqa: E402
from tsml_eval._wip.deep_shapelets._millet import BACKBONES, POOLINGS  # noqa: E402
from tsml_eval._wip.deep_shapelets._softshape import (  # noqa: E402
    softshape_geometry,
)

N_CASES_PER_CLASS = 4
N_CLASSES = 3
N_CASES = N_CASES_PER_CLASS * N_CLASSES
N_CHANNELS = 2
N_TIMEPOINTS = 24
N_EPOCHS = 2
SEED = 0
STRING_LABELS = np.array(["cat", "dog", "emu"])
GAPPED_INT_LABELS = np.array([3, 7, 11])

ALL = [
    SBMClassifier,
    InterpGNClassifier,
    ShapeConvClassifier,
    CSLClassifier,
    SoftShapeClassifier,
    MILLETClassifier,
]
UNIVARIATE_ONLY = [SoftShapeClassifier, MILLETClassifier]


def make_data(
    labels=STRING_LABELS,
    per_class=N_CASES_PER_CLASS,
    n_channels=N_CHANNELS,
    n_timepoints=N_TIMEPOINTS,
    seed=SEED,
):
    """Collection with a class-dependent bump; labels in class blocks."""
    rng = np.random.RandomState(seed)
    y = np.repeat(labels, per_class)
    X = rng.normal(size=(len(y), n_channels, n_timepoints)).astype(np.float32)
    width = max(2, n_timepoints // 4)
    for i, label in enumerate(y):
        level = list(labels).index(label) - (len(labels) - 1) / 2
        X[i, :, :width] += 2.0 * level
    return X, y


def channels_for(cls):
    return N_CHANNELS if cls.get_class_tag("capability:multivariate") else 1


def make_estimator(cls, **kwargs):
    params = cls._get_test_params()
    params.update(n_epochs=N_EPOCHS, random_state=SEED, device="cpu")
    params.update(kwargs)
    return cls(**params)


@pytest.mark.parametrize("cls", ALL)
def test_aeon_check_estimator(cls):
    """aeon's standard estimator checks pass with the tiny test parameters."""
    check_estimator(cls, raise_exceptions=True)


@pytest.mark.parametrize("cls", ALL)
@pytest.mark.parametrize("labels", [STRING_LABELS, GAPPED_INT_LABELS])
def test_fit_predict_labels_and_probabilities(cls, labels):
    """Predictions decode to the original labels and probabilities are valid."""
    X, y = make_data(labels=labels, n_channels=channels_for(cls))
    est = make_estimator(cls).fit(X, y)
    proba = est.predict_proba(X)
    pred = est.predict(X)
    assert proba.shape == (N_CASES, N_CLASSES)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert set(pred) <= set(labels)
    np.testing.assert_array_equal(pred, est.classes_[np.argmax(proba, axis=1)])


@pytest.mark.parametrize("cls", ALL)
def test_params_and_clone(cls):
    """get_params/set_params round trip and clone gives an unfitted copy."""
    est = make_estimator(cls)
    params = est.get_params()
    est.set_params(n_epochs=N_EPOCHS + 1)
    assert est.get_params()["n_epochs"] == N_EPOCHS + 1
    copy = clone(est)
    assert copy.get_params()["n_epochs"] == N_EPOCHS + 1
    assert not copy.is_fitted
    assert set(params) == set(copy.get_params())


@pytest.mark.parametrize("cls", ALL)
def test_seeded_determinism(cls):
    """Same random_state gives identical probabilities on CPU."""
    X, y = make_data(n_channels=channels_for(cls))
    first = make_estimator(cls).fit(X, y).predict_proba(X)
    second = make_estimator(cls).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("cls", UNIVARIATE_ONLY)
def test_univariate_only_rejects_multivariate(cls):
    """capability:multivariate=False estimators reject multichannel input."""
    X, y = make_data(n_channels=N_CHANNELS)
    with pytest.raises(ValueError, match="multivariate"):
        make_estimator(cls).fit(X, y)


def test_threads_restored():
    """fit with n_jobs changes torch threads only temporarily."""
    before = torch.get_num_threads()
    X, y = make_data()
    make_estimator(SBMClassifier, n_jobs=before + 1).fit(X, y)
    assert torch.get_num_threads() == before


# --------------------------------------------------------------- checkpoints
def test_best_train_loss_keeps_lowest_epoch():
    """best_train_loss keeps the epoch with the lowest training objective."""
    X, y = make_data()
    est = make_estimator(SBMClassifier, n_epochs=N_EPOCHS * 3).fit(X, y)
    losses = [train for train, _ in est.loss_history_]
    assert est.checkpoint_mode_ == "best_train_loss"
    assert est.best_epoch_ == int(np.argmin(losses))


def test_last_keeps_final_epoch():
    X, y = make_data()
    est = make_estimator(SBMClassifier, checkpoint_mode="last").fit(X, y)
    assert est.checkpoint_mode_ == "last"
    assert est.best_epoch_ == N_EPOCHS - 1


@pytest.mark.parametrize("per_class", [N_CASES_PER_CLASS, 2])
def test_val_split_used_when_classes_allow(per_class):
    """val_split holds out training cases when every class has two or more."""
    X, y = make_data(per_class=per_class)
    est = make_estimator(SBMClassifier, checkpoint_mode="val_split").fit(X, y)
    assert est.checkpoint_mode_ == "val_split"
    monitored = [val for _, val in est.loss_history_]
    assert est.best_epoch_ == int(np.argmin(monitored))


def test_val_split_falls_back_with_singleton_class():
    """A class with one training case forces the best_train_loss fallback."""
    X, y = make_data()
    keep = np.ones(len(y), dtype=bool)
    keep[np.where(y == STRING_LABELS[0])[0][1:]] = False
    est = make_estimator(SBMClassifier, checkpoint_mode="val_split")
    est.fit(X[keep], y[keep])
    assert est.checkpoint_mode_ == "best_train_loss"


def test_invalid_checkpoint_mode_raises():
    X, y = make_data()
    with pytest.raises(ValueError, match="checkpoint_mode"):
        make_estimator(SBMClassifier, checkpoint_mode="test").fit(X, y)


# ----------------------------------------------------------- SBM / InterpGN
def test_interpgn_threshold_zero_is_sbm_only():
    """gating_threshold=0 routes every non-uniform case to the SBM alone."""
    X, y = make_data()
    est = make_estimator(InterpGNClassifier, gating_threshold=0.0).fit(X, y)
    r, _, eta = est.predict_components(X)
    assert np.all(eta > 0)
    np.testing.assert_allclose(est.predict_proba(X), _softmax(r), atol=1e-6)


def test_interpgn_threshold_one_blends_fcn():
    """gating_threshold=1 is the soft mixture r * eta + z * (1 - eta)."""
    X, y = make_data()
    est = make_estimator(InterpGNClassifier, gating_threshold=1.0).fit(X, y)
    r, z, eta = est.predict_components(X)
    blend = r * eta[:, None] + z * (1 - eta[:, None])
    proba = est.predict_proba(X)
    np.testing.assert_allclose(proba, _softmax(blend), atol=1e-6)
    assert not np.allclose(proba, _softmax(r), atol=1e-6)


def test_interpgn_cosine_schedule_runs():
    X, y = make_data()
    est = make_estimator(InterpGNClassifier, beta_schedule="cosine").fit(X, y)
    assert est.predict(X).shape == (N_CASES,)


def test_sbm_lengths_and_shapelets():
    """Shapelet lengths follow max(ceil(delta * T), 3), one array per length."""
    X, y = make_data()
    ratios = (0.05, 0.5)
    est = make_estimator(SBMClassifier, length_ratios=ratios).fit(X, y)
    expected = [max(int(np.ceil(r * N_TIMEPOINTS)), 3) for r in ratios]
    assert est.lengths_ == expected
    shapes = [s.shape for s in est.shapelets()]
    n_shapelets = est.get_params()["n_shapelets"]
    assert shapes == [(N_CHANNELS, n_shapelets, length) for length in expected]


# ------------------------------------------------------------------ ShapeConv
@pytest.mark.parametrize("head", ["mlp", "linear", "svm"])
def test_shapeconv_heads(head):
    X, y = make_data()
    est = make_estimator(ShapeConvClassifier, head=head).fit(X, y)
    proba = est.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert hasattr(est, "svm_") == (head == "svm")


@pytest.mark.parametrize("init", ["segment", "kmeans", "random"])
@pytest.mark.parametrize("channel_mode", ["independent", "joint"])
def test_shapeconv_init_and_channel_modes(init, channel_mode):
    X, y = make_data()
    est = make_estimator(ShapeConvClassifier, init=init, channel_mode=channel_mode)
    features = est.fit(X, y).transform(X)
    n_out = est.get_params()["n_shapelets_per_class"] * N_CLASSES
    per_channel = N_CHANNELS if channel_mode == "independent" else 1
    assert features.shape == (N_CASES, n_out * per_channel)
    assert np.all(features >= 0)


# ------------------------------------------------------------------------ CSL
def test_select_svc_c_picks_best_not_last():
    """CV updates the chosen C: the best score wins, not the last grid value."""
    rng = np.random.RandomState(SEED)
    y = np.repeat(np.arange(N_CLASSES), N_CASES_PER_CLASS * 2)
    Z = rng.normal(scale=0.1, size=(len(y), N_CLASSES)) + np.eye(N_CLASSES)[y] * 5
    grid = (1e-4, 1.0, 1e4)
    best_c, scores = select_svc_c(Z, y, grid, SEED)
    assert scores[0] < scores[1]
    assert best_c == grid[int(np.argmax(scores))] == 1.0


def test_select_svc_c_ties_go_to_c_nearest_one():
    """Among C values tied on the best score, the one closest to 1 is chosen."""
    y = np.repeat(np.arange(N_CLASSES), N_CASES_PER_CLASS * 2)
    Z = np.eye(N_CLASSES)[y] * 5.0
    grid = (1e-4, 1e-2, 10.0, 1e3)
    best_c, scores = select_svc_c(Z, y, grid, SEED)
    assert scores[2] == scores[3] == scores.max()
    assert best_c == 10.0


def test_select_svc_c_skips_cv_for_singleton_class():
    y = np.array([0, 0, 0, 1])
    Z = np.arange(len(y), dtype=float)[:, None]
    best_c, scores = select_svc_c(Z, y, (0.1, 10.0), SEED)
    assert best_c == 1.0 and np.all(np.isnan(scores))


def test_csl_records_chosen_c():
    X, y = make_data()
    est = make_estimator(CSLClassifier).fit(X, y)
    grid = est.get_params()["c_grid"]
    assert est.best_c_ in grid
    assert est.cv_scores_[list(grid).index(est.best_c_)] == np.max(est.cv_scores_)
    assert est.transform(X).shape == (N_CASES, est.get_params()["repr_dim"])


# ------------------------------------------------------------------ SoftShape
@pytest.mark.parametrize("n_timepoints", [5, 8, N_TIMEPOINTS])
def test_softshape_short_series(n_timepoints):
    """Shape length and stride are clamped so short series still fit."""
    X, y = make_data(n_channels=1, n_timepoints=n_timepoints)
    est = make_estimator(SoftShapeClassifier).fit(X, y)
    length, stride = est.shape_length_, est.stride_
    assert (length, stride) == softshape_geometry(n_timepoints, 8, 4)
    assert 1 <= stride < max(2, length + 1) and length <= n_timepoints
    assert est.predict(X).shape == (len(y),)


def test_softshape_checkpoint_after_warmup():
    X, y = make_data(n_channels=1)
    warmup = N_EPOCHS
    est = make_estimator(
        SoftShapeClassifier, warmup_epochs=warmup, n_epochs=N_EPOCHS * 2
    ).fit(X, y)
    assert est.best_epoch_ >= warmup
    assert est.model_.sparse


# --------------------------------------------------------------------- MILLET
@pytest.mark.parametrize("pooling", POOLINGS)
def test_millet_poolings(pooling):
    X, y = make_data(n_channels=1)
    est = make_estimator(MILLETClassifier, pooling=pooling).fit(X, y)
    assert est.predict_proba(X).shape == (N_CASES, N_CLASSES)
    if pooling == "embedding":
        with pytest.raises(ValueError):
            est.predict_timepoints(X)
    else:
        width = 1 if pooling == "attention" else N_CLASSES
        assert est.predict_timepoints(X).shape == (N_CASES, N_TIMEPOINTS, width)


@pytest.mark.parametrize("backbone", BACKBONES)
def test_millet_backbones(backbone):
    X, y = make_data(n_channels=1)
    est = make_estimator(MILLETClassifier, backbone=backbone).fit(X, y)
    assert est.predict(X).shape == (N_CASES,)


def test_millet_ensemble_members():
    X, y = make_data(n_channels=1)
    n_estimators = 2
    est = make_estimator(MILLETClassifier, n_estimators=n_estimators).fit(X, y)
    assert len(est.estimators_) == n_estimators
    assert len(est.best_epoch_) == n_estimators
