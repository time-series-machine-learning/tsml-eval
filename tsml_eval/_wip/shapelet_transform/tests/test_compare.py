"""Checks for the STC resample 0 study."""

import json

import numpy as np
import pytest
from aeon.classification.shapelet_based import ShapeletTransformClassifier
from aeon.classification.sklearn import RotationForestClassifier
from numpy.testing import assert_array_equal

from tsml_eval._wip.shapelet_transform import compare
from tsml_eval.utils.resampling import stratified_resample_data


@pytest.mark.parametrize("classes, seed", [(2, 0), (3, 0), (3, 29)])
def test_reference_is_aeon_stc(classes, seed):
    """Compare probabilities, including the derived Rotation Forest seed."""
    rng = np.random.default_rng(76)
    X = rng.normal(size=(25, 1, 30))
    y = np.arange(18) % classes
    model = ShapeletTransformClassifier(
        n_shapelet_samples=125,
        estimator=RotationForestClassifier(n_estimators=7),
        random_state=seed,
    ).fit(X[:18], y)
    probs, stats = compare.evaluate(
        "STC", X[:18], y, X[18:], draws=125, trees=7, seed=seed
    )
    assert_array_equal(probs, model.predict_proba(X[18:]))
    assert stats["width"] == len(model.transformer_.shapelets)
    assert 0 < stats["fit_transform_s"] <= stats["fit_s"]
    assert 0 < stats["transform_s"] <= stats["predict_s"]


def test_paired_files(tmp_path, monkeypatch):
    """A retry must complete the triplet before the runner sees the reference."""
    X = np.random.default_rng(1).normal(size=(16, 1, 24))
    y = np.array(["left", "right"] * 8)
    monkeypatch.setattr(
        compare, "load_experiment_data", lambda *args: (X, y, X[:4], y[:4], False)
    )
    evaluate = compare.evaluate

    def small(name, *args, **kwargs):
        return evaluate(name, *args, draws=30, trees=2)

    monkeypatch.setattr(compare, "evaluate", small)
    write = compare._write_prediction

    def interrupt(root, name, *args):
        if name == "STC-Fixed":
            raise RuntimeError("interrupted")
        write(root, name, *args)

    monkeypatch.setattr(compare, "_write_prediction", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        compare.compare(".", tmp_path, "Tiny")
    assert not (tmp_path / "STC").exists()
    monkeypatch.setattr(compare, "_write_prediction", write)
    compare.compare(".", tmp_path, "Tiny")
    for name, transform in compare.TRANSFORMS.items():
        path = tmp_path / name / "Predictions" / "Tiny" / "testResample0.csv"
        lines = path.read_text().splitlines()
        assert lines[0].startswith(f"Tiny,{name},TEST,0,MILLISECONDS,")
        assert len(lines) == 7
        assert json.loads(lines[1])["transform"] == transform.__name__
        assert [int(row.split(",")[0]) for row in lines[3:]] == [0, 1, 0, 1]


def test_resamples_share_split_seed_and_skip_completed_files(tmp_path, monkeypatch):
    """Exercise both endpoints of the follow-up run in one results tree."""
    X = np.arange(20 * 8).reshape(20, 1, 8)
    y = np.arange(20) % 2
    source = X[:12], y[:12], X[12:], y[12:]
    monkeypatch.setattr(
        compare, "load_experiment_data", lambda *args: (*source, True)
    )
    calls = []

    def record(name, train, labels, test, *, seed=None, **kwargs):
        if seed is not None:
            a, b, c, _ = stratified_resample_data(*source, random_state=seed)
            assert_array_equal(train, a)
            assert_array_equal(labels, b)
            assert_array_equal(test, c)
            calls.append((seed, name))
        return np.full((len(test), 2), 0.5), {"fit_s": 1, "predict_s": 1}

    monkeypatch.setattr(compare, "evaluate", record)
    for seed in (1, 29):
        compare.compare(".", tmp_path, "Tiny", seed)
        compare.compare(".", tmp_path, "Tiny", seed)
        assert sorted(n for s, n in calls if s == seed) == sorted(compare.TRANSFORMS)
    for name in compare.TRANSFORMS:
        folder = tmp_path / name / "Predictions" / "Tiny"
        assert sorted(f.name for f in folder.iterdir()) == [
            "testResample1.csv",
            "testResample29.csv",
        ]
        for seed in (1, 29):
            lines = (folder / f"testResample{seed}.csv").read_text().splitlines()
            assert lines[0].split(",")[3] == str(seed)
            assert json.loads(lines[1])["seed"] == seed
