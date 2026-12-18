"""Tests for heads on saved STC features."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import hali
from tsml_eval._wip.shapelet_transform._transform_export import save_transform
from tsml_eval._wip.shapelet_transform.heads import (
    ENSEMBLE_HEADS,
    PREFIX,
    SIMPLE_HEADS,
    TRAIN_HEADS,
    run,
)
from tsml_eval.evaluation.storage import load_classifier_results


def _features(tmp_path):
    rng = np.random.default_rng(0)
    y_train = np.repeat(["a", "b", "c"], 10)
    y_test = np.repeat(["a", "b", "c"], 5)
    shift = {"a": 0.0, "b": 1.0, "c": 2.0}
    train = rng.normal(size=(30, 12)) + [[shift[c]] for c in y_train]
    test = rng.normal(size=(15, 12)) + [[shift[c]] for c in y_test]
    save_transform(tmp_path / "data", "Toy", train, test, y_train, y_test, "toy")
    return tmp_path / "data"


def test_train_estimate_keeps_the_test_predictions(tmp_path):
    """fit_predict_proba must build the same forest as fit."""
    data = _features(tmp_path)
    name = TRAIN_HEADS[0]
    run(data, tmp_path / "plain", name, "Toy", 0)
    run(data, tmp_path / "train", name, "Toy", 0, train=True)
    folder = tmp_path / "train" / name / "Predictions" / "Toy"
    plain = load_classifier_results(
        str(tmp_path / "plain" / name / "Predictions" / "Toy" / "testResample0.csv")
    )
    test = load_classifier_results(str(folder / "testResample0.csv"))
    train = load_classifier_results(str(folder / "trainResample0.csv"))
    np.testing.assert_array_equal(test.probabilities, plain.probabilities)
    assert train.split.upper() == "TRAIN"
    assert train.probabilities.shape == (30, 3)
    np.testing.assert_allclose(train.probabilities.sum(axis=1), 1.0)
    np.testing.assert_array_equal(train.class_labels, np.repeat([0, 1, 2], 10))


def test_train_estimate_only_for_train_heads(tmp_path):
    data = _features(tmp_path)
    with pytest.raises(ValueError, match="no train estimate"):
        run(data, tmp_path / "out", PREFIX + "ExtraTrees", "Toy", 0, train=True)


@pytest.mark.parametrize("collection", ["mv", "ucr"])
def test_heads_train_hali(collection):
    exp = SimpleNamespace(
        name=f"stc-heads-train-{collection}-r0",
        task="stc-comparison",
        resamples=(0,),
        extra_args=(),
        n_jobs=1,
        train_files=True,
        data_dir=Path("C1") / "ShapeletBased" / "Transforms",
        estimators=[SimpleNamespace(name=TRAIN_HEADS[0])],
    )
    assert hali.paired_module(exp).endswith(".heads")
    exp.train_files = False
    with pytest.raises(ValueError):
        hali.paired_module(exp)
    exp.name = f"stc-heads-{collection}-r0"
    with pytest.raises(ValueError):
        hali.paired_module(exp)


def test_ensemble_heads_write_train_files(tmp_path):
    data = _features(tmp_path)
    for name in ENSEMBLE_HEADS:
        run(data, tmp_path / "out", name, "Toy", 0, train=True)
        folder = tmp_path / "out" / name / "Predictions" / "Toy"
        train = load_classifier_results(str(folder / "trainResample0.csv"))
        test = load_classifier_results(str(folder / "testResample0.csv"))
        assert train.probabilities.shape == (30, 3) and test.n_cases == 15
        kind = "LOO" if name.endswith("PreVal") else "5-fold-CV"
        assert f'"train_estimate": "ProbabilityHead-{kind}"' in (
            folder / "trainResample0.csv"
        ).read_text()


def test_simple_rotf_train_estimate_keeps_the_test_predictions(tmp_path):
    data = _features(tmp_path)
    name = SIMPLE_HEADS[0]
    run(data, tmp_path / "plain", name, "Toy", 0)
    run(data, tmp_path / "train", name, "Toy", 0, train=True)
    folder = tmp_path / "train" / name / "Predictions" / "Toy"
    plain = load_classifier_results(
        str(tmp_path / "plain" / name / "Predictions" / "Toy" / "testResample0.csv")
    )
    test = load_classifier_results(str(folder / "testResample0.csv"))
    train = load_classifier_results(str(folder / "trainResample0.csv"))
    np.testing.assert_array_equal(test.probabilities, plain.probabilities)
    assert train.probabilities.shape == (30, 3)
    assert '"train_estimate": "SimpleRotationForest-OOB"' in (
        folder / "trainResample0.csv"
    ).read_text()


@pytest.mark.parametrize("collection", ["mv", "ucr"])
@pytest.mark.parametrize(
    "study", ["simple_rotf", "rotf_ablation", "tree_class", "head_ensemble"]
)
def test_simple_rotf_hali_configs(collection, study):
    import tomllib

    path = Path(hali.__file__).parent / f"hali_{study}_{collection}.toml"
    config = tomllib.loads(path.read_text())
    e = config["experiment"]
    exp = SimpleNamespace(
        name=e["name"],
        task=e["task"],
        resamples=tuple(e["resamples"]),
        extra_args=tuple(e["extra_args"]),
        n_jobs=e["n_jobs"],
        train_files=e["train_files"],
        data_dir=Path(e["data_dir"]),
        estimators=[
            SimpleNamespace(name=n) for n in config["estimators"]["ShapeletBased"]
        ],
    )
    assert hali.paired_module(exp).endswith(".heads")
    exp.train_files = False
    with pytest.raises(ValueError):
        hali.paired_module(exp)
    exp.train_files = True
    exp.estimators = [SimpleNamespace(name=TRAIN_HEADS[0])]
    with pytest.raises(ValueError):
        hali.paired_module(exp)


def test_heads_has_no_top_level_tsml_eval_imports():
    """hali.py imports heads.py as a top-level module on the login node, where
    tsml_eval is the installed package, so tsml_eval imports must be lazy."""
    import ast

    from tsml_eval._wip.shapelet_transform import heads

    tree = ast.parse(Path(heads.__file__).read_text())
    for node in tree.body:
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        assert not any(n.split(".")[0] == "tsml_eval" for n in names), names
