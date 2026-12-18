"""STC checkpoint 2: the C1 transform with the Gini sqrt Rotation Forest head."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import compare, confirmation, hali
from tsml_eval._wip.shapelet_transform._quality_study import (
    CHECKPOINT,
    CHECKPOINT_ARMS,
    CHECKPOINT_TWO,
)
from tsml_eval._wip.shapelet_transform.heads import TRAIN_HEADS, run
from tsml_eval.evaluation.storage import load_classifier_results


def _data():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(45, 1, 50))
    y = np.arange(45) % 3
    X[y == 1, 0, 10:20] += 2.0
    X[y == 2, 0, 30:40] -= 2.0
    return X[:30], y[:30], X[30:], y[30:]


def test_c2_is_the_c1_transform_with_the_gini_head(tmp_path):
    """C2 must equal the heads.py Gini sqrt head on the saved C1 features."""
    X, y, Z, v = _data()
    export = {
        "directory": str(tmp_path / "Transforms"),
        "dataset": "Toy",
        "y_train": y,
        "y_test": v,
    }
    _, c1 = compare.evaluate(
        CHECKPOINT, X, y, Z, seed=0, draws=300, stc_steps=True, export=export
    )
    probs, c2 = compare.evaluate(
        CHECKPOINT_TWO, X, y, Z, seed=0, draws=300, stc_steps=True, train_estimate=True
    )
    assert c2["dictionary_sha256"] == c1["dictionary_sha256"]
    assert (c2["criterion"], c2["max_features"]) == ("gini", "sqrt")
    run(tmp_path / "Transforms", tmp_path / "heads", TRAIN_HEADS[0], "Toy", 0, True)
    folder = tmp_path / "heads" / TRAIN_HEADS[0] / "Predictions" / "Toy"
    test = load_classifier_results(str(folder / "testResample0.csv"))
    train = load_classifier_results(str(folder / "trainResample0.csv"))
    np.testing.assert_allclose(probs, test.probabilities, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        c2["oob_probabilities"], train.probabilities, rtol=0, atol=1e-12
    )


def _fast_step(name, X, y, test, *, seed=0, train_estimate=False, export=None):
    return compare.evaluate(
        name,
        X,
        y,
        test,
        seed=seed,
        draws=200,
        trees=3,
        stc_steps=True,
        train_estimate=train_estimate,
        export=export,
    )


def test_c2_writes_train_and_test_files(tmp_path, monkeypatch):
    X, y, Z, v = _data()
    monkeypatch.setattr(compare, "load_experiment_data", lambda *a: (X, y, Z, v, False))
    monkeypatch.setattr(confirmation, "run_step", _fast_step)
    compare.compare(".", tmp_path, "Toy", 3, rank=CHECKPOINT_TWO, train=True)
    folder = tmp_path / CHECKPOINT_TWO / "Predictions" / "Toy"
    train = load_classifier_results(str(folder / "trainResample3.csv"))
    test = load_classifier_results(str(folder / "testResample3.csv"))
    assert train.split.upper() == "TRAIN" and train.n_cases == 30
    assert test.n_cases == 15
    np.testing.assert_allclose(train.probabilities.sum(axis=1), 1.0)
    with pytest.raises(ValueError):
        compare.compare(".", tmp_path, "Toy", 3, rank=CHECKPOINT_TWO)
    with pytest.raises(ValueError):
        compare.compare(".", tmp_path, "Toy", 3, rank=CHECKPOINT, train=True)


def test_c1_split_zero_can_skip_the_transforms(tmp_path, monkeypatch):
    X, y, Z, v = _data()
    monkeypatch.setattr(compare, "load_experiment_data", lambda *a: (X, y, Z, v, False))
    monkeypatch.setattr(confirmation, "run_step", _fast_step)
    compare.compare(".", tmp_path, "Toy", 0, rank=CHECKPOINT, export_transforms=False)
    assert (
        tmp_path / CHECKPOINT / "Predictions" / "Toy" / "testResample0.csv"
    ).is_file()
    assert not (tmp_path / "Transforms").exists()


@pytest.mark.parametrize("collection", ["mv", "ucr"])
def test_c2_and_slow_c1_hali(collection):
    def exp(name, estimators, extra_args=(), train_files=False):
        return SimpleNamespace(
            name=name,
            task="stc-comparison",
            resamples=tuple(range(30)),
            extra_args=extra_args,
            n_jobs=1,
            train_files=train_files,
            data_dir=Path("Data"),
            estimators=[SimpleNamespace(name=e) for e in estimators],
        )

    c2 = exp(f"stc-c2-{collection}-r0-29", [CHECKPOINT_TWO], train_files=True)
    assert hali.paired_module(c2).endswith(".compare")
    c2.train_files = False
    with pytest.raises(ValueError):
        hali.paired_module(c2)
    slow = exp(f"stc-c1-slow-{collection}-r0-29", CHECKPOINT_ARMS, ("--no-transforms",))
    assert hali.paired_module(slow).endswith(".compare")
    slow.extra_args = ()
    with pytest.raises(ValueError):
        hali.paired_module(slow)
