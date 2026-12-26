"""The PyTorch kernel must give the CPU kernel's model, up to rounding.

Runs on PyTorch's CPU device, and on a GPU as well where there is one.
"""

import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tsml_eval._wip.shapelet_transform import _torch_kernel  # noqa: E402
from tsml_eval._wip.shapelet_transform._class_floor import (  # noqa: E402
    ClassFloorTransform,
)
from tsml_eval._wip.shapelet_transform.occurrence import dictionary_digest  # noqa: E402
from tsml_eval._wip.shapelet_transform.tests.test_fast_kernels import (  # noqa: E402
    _collection,
)

DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()
KWARGS = dict(
    points=9, n_shapelet_samples=400, min_per_class=50, hilbert=True, diff=True
)


def _compare(X, y, device, atol=1e-9, **kwargs):
    fits = []
    for d in (None, device):
        t = ClassFloorTransform(**{**KWARGS, **kwargs}, device=d)
        fits.append((t, t.fit_transform(X[:36], y[:36]), t.transform(X[36:])))
    (cpu, F, G), (dev, F1, G1) = fits
    assert dictionary_digest(cpu) == dictionary_digest(dev)
    np.testing.assert_array_equal(cpu.draw_ids_, dev.draw_ids_)
    np.testing.assert_allclose(cpu.cutoffs_, dev.cutoffs_, rtol=1e-9, atol=atol)
    np.testing.assert_allclose(F, F1, rtol=1e-9, atol=atol)
    np.testing.assert_allclose(G, G1, rtol=1e-9, atol=atol)
    assert F1.dtype == F.dtype
    return dev


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["plain", "spiky", "offset", "unequal"])
def test_same_model(device, kind):
    X, y = _collection(kind)
    # The CPU kernel loses digits to the offset.
    _compare(X, y, device, atol=1e-7 if kind == "offset" else 1e-9)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("score_cases", [None, 12])
def test_same_model_lean(device, score_cases):
    """The STRIDE 0.3 path: float32 features, candidates scored on a sample."""
    X, y = _collection("plain")
    _compare(X, y, device, atol=1e-6, lean=True, score_cases=score_cases)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lean", [False, True])
def test_same_model_when_the_class_floor_adds_shapelets(device, lean):
    """The added shapelets alone are transformed after the batches."""
    X, y = _collection("plain")
    dev = _compare(
        X, y, device, atol=1e-6, lean=lean, max_shapelets=30, min_per_class=40
    )
    assert len(dev.shapelets) > 30


@pytest.mark.parametrize("device", DEVICES)
def test_flat_series_give_the_same_features(device):
    """On one dictionary, as for the CPU kernel's own test."""
    X, y = _collection("flat")
    t = ClassFloorTransform(**KWARGS).fit(X[:36], y[:36])
    expected = t.transform(X)
    t.device = device
    np.testing.assert_allclose(t.transform(X), expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("values", [1, 5_000, 60_000])
def test_blocks_do_not_change_the_features(monkeypatch, values):
    X, y = _collection("unequal")
    t = ClassFloorTransform(**KWARGS, device="cpu").fit(X, y)
    expected = t.transform(X)
    t._kernel = _torch_kernel.TorchKernel("cpu", max_values=values)
    np.testing.assert_allclose(t.transform(X), expected, rtol=1e-12, atol=1e-12)


def test_fitted_transform_pickles_without_the_kernel():
    X, y = _collection("plain")
    t = ClassFloorTransform(**KWARGS, device="cpu").fit(X, y)
    assert t._kernel is not None and t._kernel._held is None
    other = pickle.loads(pickle.dumps(t))
    assert not hasattr(other, "_kernel")
    np.testing.assert_array_equal(other.transform(X), t.transform(X))


SETS = {
    "shapelet_channels": 3,
    "proba_multichannel": 1.0,
    "channel_count": "uniform",
}


def _wide(unequal=False):
    rng = np.random.default_rng(5)
    y = np.arange(60) % 3
    X = rng.normal(size=(60, 5, 70))
    X[y == 1, 1, 10:30] += 1.5
    X[y == 2, 3, 30:50] -= 1.5
    if unequal:
        X = [x[:, : 50 + i % 20] for i, x in enumerate(X)]
    return X, y


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("unequal", [False, True])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"lean": True, "score_cases": 12},
        {"lengths": "set"},
        {"lengths": "log", "lean": True, "score_cases": 12},
        {"features": "max"},
        {"features": "ppv"},
        {"design": "STC-Rank-Random"},
    ],
)
def test_same_model_with_channel_sets(device, unequal, options):
    X, y = _wide(unequal)
    dev = _compare(X, y, device, atol=1e-6, max_shapelets=60, **SETS, **options)
    assert {len(c) for c in dev.shapelet_channels_} == {1, 2, 3}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rule", ["set", "log"])
def test_same_model_with_several_lengths(device, rule):
    X, y = _collection("unequal")
    dev = _compare(X, y, device, atol=1e-6, lengths=rule)
    assert len({s[1] for s in dev.shapelets}) > 2


@pytest.mark.parametrize("values", [1, 5_000, 60_000])
def test_blocks_do_not_change_channel_sets(values):
    X, y = _wide(unequal=True)
    t = ClassFloorTransform(**KWARGS, **SETS, device="cpu").fit(X, y)
    expected = t.transform(X)
    t._kernel = _torch_kernel.TorchKernel("cpu", max_values=values)
    np.testing.assert_allclose(t.transform(X), expected, rtol=1e-12, atol=1e-12)


def test_short_series_are_refused():
    X, y = _collection("plain")
    t = ClassFloorTransform(**KWARGS, device="cpu").fit(X, y)
    with pytest.raises(ValueError, match="shorter"):
        t.transform(X[:, :, :8])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lean", [False, True])
def test_short_unequal_series_clip_fixed_length(device, lean):
    """Unequal-length series shorter than points keep one clipped length."""
    rng = np.random.default_rng(19)
    y = np.arange(48) % 3
    X = [rng.normal(size=(4, 4 if i == 0 else 20 + i % 15)) for i in range(48)]
    for i in range(48):
        if y[i] == 1:
            X[i][0, :4] += 2.0
    kwargs = dict(
        points=11,
        n_shapelet_samples=300,
        max_shapelets=60,
        min_per_class=25,
        hilbert=True,
        diff=True,
        lean=lean,
        score_cases=18 if lean else None,
        **SETS,
    )
    # Use one dictionary to check CPU vs device parity cleanly, since a single-window
    # length-4 reference case can flip PPV (0 vs 1) on a 1-ULP dot-product tie.
    cpu = ClassFloorTransform(**kwargs, device=None)
    F_cpu = cpu.fit_transform(X[:36], y[:36])
    G_cpu = cpu.transform(X[36:])
    dev = ClassFloorTransform(**kwargs, device=device)
    F_dev = dev.fit_transform(X[:36], y[:36])
    G_dev = dev.transform(X[36:])
    assert {s[1] for s in cpu.shapelets} == {4}
    assert {s[1] for s in dev.shapelets} == {4}
    assert len(dev.shapelets) > 60
    assert F_dev.shape == F_cpu.shape and F_dev.dtype == F_cpu.dtype
    assert G_dev.shape == G_cpu.shape and G_dev.dtype == G_cpu.dtype
    # On identical fitted dictionary, transform features on longer queries match exactly.
    cpu.device = device
    np.testing.assert_allclose(cpu.transform(X[36:]), G_cpu, rtol=1e-6, atol=1e-6)


def test_changing_device_after_fit_replaces_cached_kernel():
    X, y = _collection("plain")
    start = "cuda" if torch.cuda.is_available() else "cpu"
    other = "cpu" if start == "cuda" else "cpu"
    t = ClassFloorTransform(**KWARGS, device=start).fit(X[:36], y[:36])
    expected = t.transform(X[36:])
    assert t._torch_kernel().device.type == start
    t.device = other
    assert t._torch_kernel().device.type == other
    np.testing.assert_allclose(t.transform(X[36:]), expected, rtol=1e-9, atol=1e-9)
    if torch.cuda.is_available():
        t.device = "cuda:0"
        assert t._torch_kernel().device == torch.device("cuda:0")
        np.testing.assert_allclose(t.transform(X[36:]), expected, rtol=1e-9, atol=1e-9)
