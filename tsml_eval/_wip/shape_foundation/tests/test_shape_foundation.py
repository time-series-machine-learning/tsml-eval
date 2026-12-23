"""Tests for the UniShape and VQShape wrappers (CPU, tiny settings).

They need the authors' code and weights in SHAPE_FM_DIR and are skipped without it.
"""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tsml_eval._wip.shape_foundation import (  # noqa: E402
    UniShapeClassifier,
    VQShapeClassifier,
)
from tsml_eval._wip.shape_foundation._external import (  # noqa: E402
    external_root,
    load_vqshape_class,
)

needs_weights = pytest.mark.skipif(
    not os.environ.get("SHAPE_FM_DIR"), reason="SHAPE_FM_DIR is not set"
)
SMALL = "uea_dim256_codebook512"
LABELS = np.array(["cat", "dog", "emu"])


def make_data(per_class=4, n_channels=1, n_timepoints=40, seed=0):
    rng = np.random.RandomState(seed)
    y = np.repeat(LABELS, per_class)
    X = rng.normal(size=(len(y), n_channels, n_timepoints))
    t = np.linspace(0, 1, n_timepoints)
    for i, label in enumerate(y):
        X[i] += 3 * np.sin(2 * np.pi * (1 + 2 * list(LABELS).index(label)) * t)
    return X, y


def check_proba(clf, X, n_classes=3):
    proba = clf.predict_proba(X)
    assert proba.shape == (len(X), n_classes)
    assert np.isfinite(proba).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-6)
    return proba


def test_root_is_required(monkeypatch):
    monkeypatch.delenv("SHAPE_FM_DIR", raising=False)
    with pytest.raises(ValueError, match="SHAPE_FM_DIR"):
        external_root()


def test_unishape_batch_rule():
    clf = UniShapeClassifier()
    assert clf._batch(10000, 96) == 512
    assert clf._batch(30, 96) == 30
    assert clf._batch(1000, 4767) == 2**25 // 1192**2


@needs_weights
def test_unishape_loads_every_pretrained_weight():
    clf = UniShapeClassifier()
    state = clf._pretrained_state()
    model = clf._new_model(100, 3, state).state_dict()
    assert len(state) > 500
    for name, value in state.items():
        assert torch.equal(model[name], value), name
    left = {k.split(".")[0] for k in model if k not in state}
    assert left == {"fc", "class_proto_centers", "transformer_enc"}
    assert "transformer_enc.cls_token" in state


@needs_weights
def test_unishape_fit_predict():
    X, y = make_data()
    params = {"n_epochs": 3, "n_models": 2, "device": "cpu", "random_state": 0}
    clf = UniShapeClassifier(**params).fit(X, y)
    before = [{k: v.clone() for k, v in m.state_dict().items()} for m in clf.models_]
    proba = check_proba(clf, X)
    # cases do not affect each other, a batch of one works, and nothing is learned
    np.testing.assert_allclose(clf.predict_proba(X[:1]), proba[:1], atol=1e-5)
    for model, saved in zip(clf.models_, before):
        for name, value in model.state_dict().items():
            assert torch.equal(value, saved[name]), name
    again = UniShapeClassifier(**params).fit(X, y).predict_proba(X)
    np.testing.assert_allclose(again, proba, atol=1e-5)


@needs_weights
def test_unishape_rejects_multivariate():
    X, y = make_data(n_channels=2)
    with pytest.raises(ValueError):
        UniShapeClassifier(n_epochs=1, n_models=1, device="cpu").fit(X, y)


@needs_weights
@pytest.mark.parametrize("features", ["token", "histogram"])
def test_vqshape_features_match_authors(features):
    """Skipping the decoders and batching must not change the features."""
    X = make_data(per_class=1, n_channels=2)[0].astype(np.float32)
    clf = VQShapeClassifier(features=features, checkpoint=SMALL, encode_batch_size=5)
    ours = clf._encode(X, torch.device("cpu"))
    clf._skip_reconstruction = lambda model: None
    model = clf._load_model()
    assert isinstance(model, load_vqshape_class(external_root()))
    assert len(list(model.shape_decoder.parameters())) > 0
    x = torch.nn.functional.interpolate(torch.from_numpy(X), 512, mode="linear")
    with torch.no_grad():
        found, _ = model(x.reshape(-1, 512), mode="tokenize")
    found = found[features].float().reshape(len(X), -1).numpy()
    np.testing.assert_allclose(ours, found, atol=1e-5)
    assert ours.shape == (3, 2 * (64 * 12 if features == "token" else 512))


def test_vqshape_heads_match_separate_training():
    """Training all settings at once equals nn.Linear with Adam for each one."""
    rng = np.random.RandomState(0)
    F = rng.normal(size=(40, 6)).astype(np.float32)
    y = rng.randint(0, 3, 40).astype(np.int64)
    clf = VQShapeClassifier(n_epochs=5, batch_size=16)
    clf.classes_ = np.arange(3)
    settings = [(0.0, 0.0), (0.1, 0.0), (10.0, 0.0)]
    cpu = torch.device("cpu")
    W, b = clf._fit_heads(F, y, settings, 1, cpu)
    generator = torch.Generator().manual_seed(1)
    bound = 1 / np.sqrt(6)
    W0 = (torch.rand((3, 6, 3), generator=generator) * 2 - 1) * bound
    b0 = (torch.rand((3, 1, 3), generator=generator) * 2 - 1) * bound
    for i, (decay, _) in enumerate(settings):
        layer = torch.nn.Linear(6, 3)
        layer.weight.data, layer.bias.data = W0[i].T.clone(), b0[i, 0].clone()
        optimiser = torch.optim.Adam(layer.parameters(), lr=0.005, weight_decay=decay)
        order = torch.Generator().manual_seed(1)
        for _ in range(5):
            for batch in torch.randperm(40, generator=order).split(16):
                optimiser.zero_grad()
                loss = torch.nn.functional.cross_entropy(
                    layer(torch.from_numpy(F)[batch]), torch.from_numpy(y)[batch]
                )
                loss.backward()
                optimiser.step()
        np.testing.assert_allclose(W[i].T, layer.weight.detach(), atol=1e-5)
        np.testing.assert_allclose(b[i, 0], layer.bias.detach(), atol=1e-5)


@needs_weights
@pytest.mark.parametrize("features", ["token", "histogram"])
def test_vqshape_fit_predict(features):
    X, y = make_data(per_class=6, n_channels=2)
    params = {"features": features, "checkpoint": SMALL, "n_epochs": 20}
    params.update({"device": "cpu", "random_state": 0})
    clf = VQShapeClassifier(**params).fit(X, y)
    proba = check_proba(clf, X)
    assert (clf.predict(X) == y).mean() > 0.6
    again = VQShapeClassifier(**params).fit(X, y).predict_proba(X)
    np.testing.assert_allclose(again, proba, atol=1e-5)


@needs_weights
def test_vqshape_single_case_class():
    X, y = make_data(per_class=3)
    clf = VQShapeClassifier(checkpoint=SMALL, n_epochs=2, device="cpu")
    check_proba(clf.fit(X[:7], y[:7]), X)


@pytest.mark.parametrize(
    "name, cls, features",
    [
        ("UniShape", UniShapeClassifier, None),
        ("VQShape", VQShapeClassifier, "token"),
        ("VQShape-Hist", VQShapeClassifier, "histogram"),
    ],
)
def test_registered(name, cls, features):
    from tsml_eval.experiments import get_classifier_by_name

    clf = get_classifier_by_name(name, random_state=0, n_jobs=1)
    assert isinstance(clf, cls)
    assert getattr(clf, "features", None) == features
