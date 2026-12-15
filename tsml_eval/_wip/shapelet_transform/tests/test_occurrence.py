"""Occurrence counts and PPV use the same templates and valid starts."""

from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tsml_eval._wip.shapelet_transform import (
    BatchShapeletTransform,
    analyse,
    compare,
    confirmation,
    hali,
)
from tsml_eval._wip.shapelet_transform._quality_study import OCCURRENCE_ARMS
from tsml_eval._wip.shapelet_transform.occurrence import _distances, augment, thresholds


@pytest.mark.parametrize("normalise", [True, False])
@pytest.mark.parametrize("stride", [1, 3])
def test_window_distances(normalise, stride):
    x = np.array([1, 2, 5, 1, 1, 1, 1, 1, 1, 1, 3, 6, 2], dtype=float)
    t = np.array([2.0, 1.0, 3.0])
    windows = np.lib.stride_tricks.sliding_window_view(x, 1 + 2 * stride)[:, ::stride]
    if normalise:
        sd = windows.std(axis=1, keepdims=True)
        windows = (windows - windows.mean(axis=1, keepdims=True)) / np.where(
            sd > 1e-8, sd, 1.0
        )
    out = np.empty(len(x))
    n = _distances(x, t, stride, normalise, out)
    assert n == len(windows)
    assert_allclose(out[:n], ((windows - t) ** 2).mean(axis=1))


def test_strict_cutoff_and_denominators():
    model = SimpleNamespace(
        shapelets=[None],
        n_channels_=1,
        _transform_channels=np.array([0]),
        _transform_values=np.array([0.0, 0.0]),
        _transform_offsets=np.array([0, 2]),
        dilations_=np.array([2]),
        normalise_=np.array([False]),
        _pack_collection=BatchShapeletTransform._pack_collection,
    )
    # [0,0] and [1,1] have MSE 0 and 1. Exclude equality at threshold 1.
    X = [np.array([[0.0, 1.0, 0.0, 1.0]]), np.array([[0.0, 1.0, 0.0, 1.0, 0.0]])]
    minima = np.zeros((2, 1))
    args = model, X, minima, np.ones(1)
    assert_array_equal(augment(*args, ppv=False), [[0, 1], [0, 2]])
    assert_allclose(augment(*args, ppv=True), [[0, 1 / 2], [0, 2 / 3]])


def test_threshold_source():
    X = np.array([[[1.0, 1.0, 1.0]], [[3.0, 3.0, 3.0]], [[6.0, 6.0, 6.0]]])
    model = SimpleNamespace(
        shapelets=[(1.0, 2, 0, 0, i, 0, -1, np.zeros(2)) for i in range(3)],
        dilations_=np.ones(3, dtype=int),
        normalise_=np.zeros(3, dtype=bool),
    )
    assert_array_equal(thresholds(model, X, np.array([0, 0, 1]), 0), [9.0, 1.0, 36.0])


def test_paired_files(tmp_path, monkeypatch):
    X = [np.random.default_rng(i).normal(size=(2, 30 + i)) for i in range(24)]
    y = np.arange(24) % 2
    monkeypatch.setattr(
        compare, "load_experiment_data", lambda *a: (X, y, X[:4], y[:4], False)
    )
    monkeypatch.setattr(
        confirmation,
        "run_step",
        lambda *a: confirmation._step_worker(*a, draws=80, trees=3),
    )
    compare.compare(".", tmp_path, "Tiny", stc_occurrence=True)
    rows = analyse.read_triplet(
        tmp_path, "Tiny", OCCURRENCE_ARMS, expected_labels=y[:4]
    )
    assert rows[0]["variable_length"]
    assert rows[0]["width"] * 2 == rows[1]["width"] == rows[2]["width"]
    assert len(analyse.summarise(pd.DataFrame(rows), stc_occurrence=True)) == 3
    path = tmp_path / OCCURRENCE_ARMS[2] / "Predictions/Tiny/testResample0.csv"
    lines = path.read_text().splitlines()
    meta = json.loads(lines[1])
    meta["thresholds_sha256"] = "broken"
    lines[1] = json.dumps(meta)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="thresholds"):
        analyse.read_triplet(tmp_path, "Tiny", OCCURRENCE_ARMS)
    with pytest.raises(ValueError, match="resample 0"):
        compare.compare(".", tmp_path, "Tiny", 1, stc_occurrence=True)
    for collection in ("ucr", "mv"):
        e = SimpleNamespace(
            name=f"stc-occurrence-{collection}-r0",
            task="stc-comparison",
            resamples=(0,),
            extra_args=("--stc-occurrence",),
            n_jobs=1,
            estimators=[SimpleNamespace(name="STC")],
        )
        assert hali.paired_module(e) == compare.__name__
