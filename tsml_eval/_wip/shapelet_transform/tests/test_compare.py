"""Checks for the STC resample 0 study."""

import json

import numpy as np
import pytest
from aeon.classification.shapelet_based import ShapeletTransformClassifier
from aeon.classification.sklearn import RotationForestClassifier
from numpy.testing import assert_array_equal

from tsml_eval._wip.shapelet_transform import compare


@pytest.mark.parametrize("classes", [2, 3])
def test_reference_is_aeon_stc(classes):
    """Compare probabilities, including the derived Rotation Forest seed."""
    rng = np.random.default_rng(76)
    X = rng.normal(size=(25, 1, 30))
    y = np.arange(18) % classes
    model = ShapeletTransformClassifier(
        n_shapelet_samples=125,
        estimator=RotationForestClassifier(n_estimators=7),
        random_state=0,
    ).fit(X[:18], y)
    probs, stats = compare.evaluate("STC", X[:18], y, X[18:], draws=125, trees=7)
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
