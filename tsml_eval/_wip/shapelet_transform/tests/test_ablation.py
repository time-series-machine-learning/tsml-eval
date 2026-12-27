"""Ablations of STRIDER: each arm removes or replaces one part."""

import json
from pathlib import Path

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import _class_floor, pooling
from tsml_eval._wip.shapelet_transform._class_floor import ClassFloorTransform
from tsml_eval._wip.shapelet_transform._quality_study import (
    ABLATIONS,
    CHECKPOINT_THREE_ABLATION_ARMS,
    CHECKPOINT_THREE_ABLATION_CHANNEL_ARMS,
    CHECKPOINT_THREE_ARMS,
    FINAL_ABLATION_ARMS,
)
from tsml_eval._wip.shapelet_transform.compare import evaluate
from tsml_eval._wip.shapelet_transform.tests.test_lengths import THREE, _data, _fit

BASE = "STC-C3-Lean-S1000-K2000"
FOLDER = Path(_class_floor.__file__).parent


def test_arms_change_one_part():
    for arms, name in (
        (CHECKPOINT_THREE_ABLATION_ARMS, BASE),
        (CHECKPOINT_THREE_ABLATION_CHANNEL_ARMS, BASE + "-MCR3"),
    ):
        for suffix, change in ABLATIONS.items():
            expected = {**CHECKPOINT_THREE_ARMS[name], **change}
            assert arms[name + suffix] == expected
            assert CHECKPOINT_THREE_ARMS[name + suffix] == expected
    assert set(CHECKPOINT_THREE_ABLATION_CHANNEL_ARMS) - {
        BASE + "-MCR3" + s for s in ABLATIONS
    } == {BASE + "-MCR3-RankRandom"}


def test_final_arms_change_one_part():
    for name in (BASE + "-LenSet", BASE + "-MCR3-LenSet"):
        for suffix, change in ABLATIONS.items():
            arm = CHECKPOINT_THREE_ARMS[name + suffix]
            assert arm == {**CHECKPOINT_THREE_ARMS[name], **change}
            assert arm["lengths"] == "set"
        assert CHECKPOINT_THREE_ARMS[name + "-RankRandom"]["design"]


def test_defaults_are_strider():
    X, y = _data()
    a, F = _fit(X, y)
    b, G = _fit(X, y, features="both", use_dilation=True, proba_normalisation=0.8)
    np.testing.assert_array_equal(F, G)
    np.testing.assert_array_equal(a.draw_ids_, b.draw_ids_)


@pytest.mark.parametrize("channels", [1, 4])
@pytest.mark.parametrize("which", ["max", "ppv"])
def test_one_feature(channels, which):
    X, y = _data(channels)
    extra = THREE if channels > 1 else {}
    both, _ = _fit(X, y, **extra)
    one, F = _fit(X, y, features=which, **extra)
    assert both.proposal_sha256_ == one.proposal_sha256_
    assert F.shape[1] == len(one.shapelets)
    np.testing.assert_allclose(F, one.transform(X), rtol=1e-9, atol=1e-9)
    # The kept half of the full features of the same dictionary.
    one.features = "both"
    full = one.transform(X)
    half = full[:, : F.shape[1]] if which == "max" else full[:, F.shape[1] :]
    np.testing.assert_allclose(F, half, rtol=1e-9, atol=1e-9)
    # Ranked by that feature alone.
    assert np.all(one.ppv_wins_ == (which == "ppv"))


@pytest.mark.parametrize("which", ["max", "ppv"])
def test_scores_use_one_feature(which):
    X, y = _data()
    options = {"score_cases": None, "min_per_class": 0}
    t, F = _fit(X, y, features=which, **options)
    counts = np.bincount(y).astype(float)
    klog = getattr(t, "_klog", np.zeros(1))
    measure = pooling.QUALITY_MEASURES["binary_f"]
    for column, s in zip(F.T, t.shapelets):
        expected = pooling._shapelet_quality(
            -column.astype(np.float64), y, s[5], t._class_counts, klog, measure, -1
        )
        np.testing.assert_allclose(s[0], expected, rtol=1e-3)
    assert counts.sum() == len(y)


@pytest.mark.parametrize("channels", [1, 4])
@pytest.mark.parametrize("unequal", [False, True])
def test_no_dilation(channels, unequal):
    X, y = _data(channels, unequal, classes=6)
    extra = THREE if channels > 1 else {}
    t, F = _fit(
        X,
        y,
        use_dilation=False,
        n_shapelet_samples=60,
        max_shapelets=12,
        min_per_class=30,
        **extra,
    )
    added = t.draw_ids_ >= 60
    assert added.sum() > 50
    assert np.all(t.dilations_ == 1)
    starts = np.array([s[2] for s in t.shapelets])
    room = np.array([np.shape(X[s[4]])[1] - 11 for s in t.shapelets])
    assert np.all((starts >= 0) & (starts <= room))
    # The floor's draws reach the whole series, not only where a dilated one fits.
    assert starts[added].max() > 0.8 * room.max()
    assert starts[added].min() < 0.2 * room.max()
    np.testing.assert_allclose(F, t.transform(X), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_normalisation(p):
    X, y = _data(classes=6)
    t, F = _fit(
        X,
        y,
        proba_normalisation=p,
        n_shapelet_samples=60,
        max_shapelets=12,
        min_per_class=30,
    )
    assert np.any(t.draw_ids_ >= 60)
    assert np.all(t.normalise_ == bool(p))
    np.testing.assert_allclose(F, t.transform(X), rtol=1e-9, atol=1e-9)


def test_no_floor():
    X, y = _data(classes=6)
    options = {"n_shapelet_samples": 60, "max_shapelets": 12}
    t, _ = _fit(X, y, min_per_class=0, **options)
    assert np.all(t.draw_ids_ < 60) and len(t.shapelets) <= 12
    floor, _ = _fit(X, y, min_per_class=30, **options)
    assert len(floor.shapelets) > len(t.shapelets)
    # The floor only adds: the first shapelets are the same.
    np.testing.assert_array_equal(floor.draw_ids_[: len(t.shapelets)], t.draw_ids_)


def test_rejects():
    with pytest.raises(ValueError, match="features"):
        ClassFloorTransform(features="min")
    with pytest.raises(ValueError, match="Stopping"):
        ClassFloorTransform(features="max", stopping="loo")


def test_problem_lists():
    for name, whole, size in (
        ("ucr_floor36.txt", "ucr142.txt", 36),
        ("multiverse_floor13.txt", "multiverse_core66.txt", 13),
    ):
        problems = (FOLDER / name).read_text().split()
        assert len(problems) == len(set(problems)) == size
        assert set(problems) <= set((FOLDER / whole).read_text().split())


@pytest.mark.parametrize(
    "arm",
    [
        *CHECKPOINT_THREE_ABLATION_ARMS,
        *CHECKPOINT_THREE_ABLATION_CHANNEL_ARMS,
        *FINAL_ABLATION_ARMS,
    ],
)
def test_evaluate(arm):
    X, y = _data(4 if "MCR3" in arm else 1)
    probs, stats = evaluate(arm, X, y, X[:12], draws=300, stc_steps=True, train_estimate=True)
    assert probs.shape == (12, 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1)
    assert stats["oob_probabilities"].shape == (60, 3)
    suffix = arm.removeprefix(BASE).removeprefix("-MCR3").removeprefix("-LenSet")
    assert stats["checkpoint"] == arm
    head = {"-RidgeOnly": "Ridge-PreVal", "-ForestOnly": "SimpleRotF"}
    assert stats["head"] == head.get(suffix, "SimpleRotF-PreVal")
    assert stats["use_dilation"] == (suffix != "-NoDilation")
    assert stats["proba_normalisation"] == {"-AllNorm": 1.0, "-NoNorm": 0.0}.get(
        suffix, 0.8
    )
    assert stats["min_per_class"] == (0 if suffix == "-NoFloor" else 100)
    json.dumps({k: v for k, v in stats.items() if k != "oob_probabilities"})


def test_local_plan():
    from tsml_eval._wip.shapelet_transform import ablation

    sizes = {}
    for collection in ablation.COLLECTIONS:
        plan = ablation.fits(collection)
        assert len(plan) == len(set(plan))
        assert {name for _, name, _ in plan} <= set(CHECKPOINT_THREE_ARMS)
        sizes[collection] = len(plan)
    # STRIDER, 11 changes and one length; one channel on the Multiverse; NoFloor.
    assert sizes == {"UCR": 13 * 142 + 36, "Multiverse": 14 * 66 + 13}
