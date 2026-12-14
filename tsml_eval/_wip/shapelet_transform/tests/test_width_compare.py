"""Tests for the paired resample 0 width intervention."""

import json
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from tsml_eval._wip.shapelet_transform import BatchShapeletTransform, compare, hali
from tsml_eval._wip.shapelet_transform._quality_study import DILATION_ARMS, WIDTH_ARMS
from tsml_eval._wip.shapelet_transform.width_compare import (
    _counts,
    evaluate_width,
    match_columns,
)


def test_highest_ranked_columns_and_shortfall():
    """Preserve ties and source classes when one class has a shortage."""
    X = np.random.default_rng(42).normal(size=(29, 1, 28))
    model = BatchShapeletTransform(n_shapelet_samples=200, random_state=3)
    train = model.fit_transform(X[:24], np.arange(24) % 3)
    test = model.transform(X[24:])
    available = _counts(model)
    target = np.array([2, available[1] + 5, 1])
    subset, keep = match_columns(model, target)
    assert_array_equal(_counts(subset), np.minimum(available, target))
    assert_array_equal(_counts(model), available)
    for c in range(3):
        assert [i for i in keep if model.shapelets[i][5] == c] == [
            i for i, s in enumerate(model.shapelets) if s[5] == c
        ][: target[c]]
    assert_array_equal(subset.transform(X[:24]), train[:, keep])
    assert_array_equal(subset.transform(X[24:]), test[:, keep])
    assert_array_equal(model.transform(X[24:]), test)


def test_same_for_both_orders_and_reference():
    X = np.random.default_rng(71).normal(size=(36, 1, 20))
    y = np.arange(30) % 3
    args = X[:30], y, X[30:]
    params = dict(draws=201, trees=4)
    reference, _ = compare.evaluate("STC-Batch", *args, **params)
    _, fixed = compare.evaluate("STC-Fixed", *args, **params)
    runs = evaluate_width(WIDTH_ARMS, *args, **params)
    reverse = evaluate_width(WIDTH_ARMS[::-1], *args, **params)
    for name in WIDTH_ARMS:
        assert_array_equal(runs[name][0], reverse[name][0])
    assert_array_equal(reference, runs[WIDTH_ARMS[0]][0])
    full, matched = [runs[name][1] for name in WIDTH_ARMS]
    assert full["discovery_s"] == matched["discovery_s"]
    assert full["selection_s"] == 0 < matched["selection_s"]
    assert matched["width"] < full["width"]
    assert matched["width"] + sum(matched["shortfall"]) == fixed["width"]


def test_width_runner(tmp_path, monkeypatch):
    """Use one publication per arm and skip successful reruns."""
    X = np.random.default_rng(2).normal(size=(27, 1, 18))
    y = np.arange(27) % 3
    monkeypatch.setattr(
        compare,
        "load_experiment_data",
        lambda *a: (X[:21], y[:21], X[21:], y[21:], False),
    )
    monkeypatch.setattr(
        compare,
        "evaluate_width",
        lambda *a, **kw: evaluate_width(*a, draws=51, trees=2),
    )
    compare.compare(".", tmp_path, "Tiny", matched_width=True)
    for name in WIDTH_ARMS:
        path = tmp_path / name / "Predictions/Tiny/testResample0.csv"
        lines = path.read_text().splitlines()
        assert lines[0].startswith(f"Tiny,{name},TEST,0,MILLISECONDS")
        assert json.loads(lines[1])["seed"] == 0
        assert len(lines) == 9
    monkeypatch.setattr(compare, "load_experiment_data", None)
    compare.compare(".", tmp_path, "Tiny", matched_width=True)
    with pytest.raises(ValueError, match="resample 0"):
        compare.compare(".", tmp_path, "Tiny", 1, matched_width=True)


def test_width_controller():
    """Require both prediction files and protect the paused studies."""

    @dataclass
    class Task:
        estimator: str

    runner = SimpleNamespace(
        TASKS={"classification": ()}, result_files=lambda e, t: [t.estimator]
    )
    hali.configure(runner)
    exp = SimpleNamespace(
        name="stc-width-r0",
        task="stc-comparison",
        resamples=(0,),
        extra_args=("--matched-width",),
        n_jobs=1,
        estimators=[SimpleNamespace(name="STC")],
    )
    assert runner._entry_module(exp).endswith(".compare")
    assert runner.result_files(exp, Task("STC")) == list(WIDTH_ARMS)
    exp.name = "stc-quality-r0"
    with pytest.raises(ValueError):
        runner._entry_module(exp)
    exp.extra_args = ("--quality",)
    assert runner._entry_module(exp).endswith(".compare")
    assert len(runner.result_files(exp, Task("STC"))) == 6
    exp.name = "stc-dilation-r0"
    exp.extra_args = ("--dilation",)
    assert runner._entry_module(exp).endswith(".compare")
    assert runner.result_files(exp, Task("STC")) == list(DILATION_ARMS)
    exp.resamples = (1,)
    with pytest.raises(ValueError):
        runner._entry_module(exp)
