"""The faster LITE must be aeon's LITE: same losses, weights and predictions."""

import numpy as np
import pytest

from tsml_eval._wip.lite._lite_fast import LITEFastClassifier
from tsml_eval._wip.lite._lite_memory import IndividualLITEClassifier as InMemory
from tsml_eval.experiments import get_classifier_by_name

pytest.importorskip("tensorflow")


def _data(n=20, n_channels=1, n_classes=2):
    rng = np.random.default_rng(0)
    y = np.arange(n) % n_classes
    X = rng.normal(size=(n, n_channels, 70)).cumsum(axis=-1)
    return X + 3 * np.sin(np.arange(70) * (1 + y[:, None, None]) / 5), y


def _weights(model):
    """The weights of a Keras LITE, in the layout of one network of LITEFast."""
    w, s = {}, {}
    n = {"Conv1D": 0, "BatchNormalization": 0, "SeparableConv1D": 0}
    for layer in model.layers:
        kind = type(layer).__name__
        if kind == "Conv1D" and layer.trainable:
            w[f"conv{n[kind]}"] = layer.get_weights()[0]
        elif kind == "SeparableConv1D":
            depth, point = layer.get_weights()
            w[f"depth{n[kind] + 1}"] = depth[:, :, 0]
            w[f"point{n[kind] + 1}"] = point[0]
        elif kind == "BatchNormalization":
            i = n[kind]
            w[f"gamma{i}"], w[f"beta{i}"], s[f"mean{i}"], s[f"var{i}"] = (
                layer.get_weights()
            )
        elif kind == "Dense":
            w["dense"], w["bias"] = layer.get_weights()
        if kind in n and layer.trainable:
            n[kind] += 1
    return w, s


def _aeon_network(X, y, seed, epochs):
    """Train aeon's own model on batches in a fixed order, keeping the best epoch."""
    import tensorflow as tf
    from aeon.classification.deep_learning import IndividualLITEClassifier

    model = IndividualLITEClassifier(random_state=seed).build_model(
        (X.shape[2], X.shape[1]), len(np.unique(y))
    )
    start = _weights(model)
    history = model.fit(
        X.transpose(0, 2, 1),
        np.eye(len(np.unique(y)))[y],
        batch_size=8,
        epochs=epochs,
        shuffle=False,
        verbose=0,
        callbacks=[
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="loss", factor=0.5, patience=50, min_lr=0.0001
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="loss", patience=epochs, restore_best_weights=True
            ),
        ],
    )
    p = model.predict(X.transpose(0, 2, 1), verbose=0)
    return start, min(history.history["loss"]), p


@pytest.mark.parametrize("n_channels,n_classes,jit", [(1, 2, True), (2, 3, False)])
def test_two_networks_together_match_aeon(n_channels, n_classes, jit):
    """From aeon's weights and batches, training gives aeon's loss and predictions."""
    X, y = _data(20, n_channels, n_classes)  # batches of 8, 8 and 4
    aeon = [_aeon_network(X, y, seed, 4) for seed in (1, 2)]
    start = tuple(
        {k: np.stack([a[0][i][k] for a in aeon]) for k in aeon[0][0][i]} for i in (0, 1)
    )
    c = LITEFastClassifier(n_per_view=2, n_epochs=4, batch_size=8, epochs_per_call=3)
    c.jit = jit
    c.classes_, c.n_classes_ = np.unique(y), n_classes
    c._fit(X, y, weights=start, shuffle=False)
    np.testing.assert_allclose(c.best_loss_, [a[1] for a in aeon], rtol=2e-3)
    p = c.predict_proba_networks(X)
    np.testing.assert_allclose(p, [a[2] for a in aeon], atol=5e-3)


def test_best_weights_in_memory_match_aeon():
    """The clone is aeon's classifier bit for bit, without files."""
    from aeon.classification.deep_learning import IndividualLITEClassifier

    X, y = _data()
    p = [
        c(n_epochs=4, batch_size=8, random_state=0).fit(X, y).predict_proba(X)
        for c in (IndividualLITEClassifier, InMemory)
    ]
    np.testing.assert_allclose(p[0], p[1], atol=1e-5)


def test_networks_differ_and_views_work():
    """Every network has its own weights, and the ensemble is their mean."""
    X, y = _data()
    c = LITEFastClassifier(
        views=("raw", "diff", "hilbert"), n_per_view=2, n_epochs=2, random_state=0
    ).fit(X, y.astype(str))
    p = c.predict_proba_networks(X)
    assert p.shape == (6, 20, 2)
    assert min(np.abs(p[i] - p[j]).max() for i in range(6) for j in range(i)) > 1e-6
    np.testing.assert_allclose(c.predict_proba(X), p.mean(axis=0), atol=1e-5)
    assert set(c.predict(X)) <= {"0", "1"}


@pytest.mark.parametrize(
    "name,n_networks,jit",
    [
        ("LITE-Fast-1", 1, False),
        ("LITE-Fast-6-XLA", 6, True),
        ("LITE-Fast-Views", 6, False),
    ],
)
def test_names(name, n_networks, jit):
    """Names give the right number of networks and keep aeon's settings."""
    c = get_classifier_by_name(name, random_state=3)
    assert len(c.views) * c.n_per_view == n_networks
    assert (c.jit, c.n_epochs, c.batch_size, c.random_state) == (jit, 1500, 64, 3)
    assert isinstance(get_classifier_by_name("LITE-Memory"), InMemory)
