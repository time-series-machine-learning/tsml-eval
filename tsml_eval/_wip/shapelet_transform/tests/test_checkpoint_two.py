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
    SIMPLE_HEAD_ARMS,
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


def test_simple_heads_fit_the_c2_features(tmp_path):
    """Each extra head must equal heads.py's head on the saved C1 features,
    and the C2 forest must not change."""
    X, y, Z, v = _data()
    export = {
        "directory": str(tmp_path / "Transforms"),
        "dataset": "Toy",
        "y_train": y,
        "y_test": v,
    }
    compare.evaluate(
        CHECKPOINT, X, y, Z, seed=0, draws=300, stc_steps=True, export=export
    )
    args = dict(seed=0, draws=300, stc_steps=True, train_estimate=True)
    alone, _ = compare.evaluate(CHECKPOINT_TWO, X, y, Z, **args)
    probs, c2 = compare.evaluate(
        CHECKPOINT_TWO, X, y, Z, **args, extra_heads=SIMPLE_HEAD_ARMS
    )
    np.testing.assert_array_equal(probs, alone)
    assert c2["head_fit_s"] > 0 and list(c2["extra_heads"]) == list(SIMPLE_HEAD_ARMS)
    for name, (head_probs, stats) in c2["extra_heads"].items():
        run(tmp_path / "Transforms", tmp_path / "heads", name, "Toy", 0, True)
        folder = tmp_path / "heads" / name / "Predictions" / "Toy"
        test = load_classifier_results(str(folder / "testResample0.csv"))
        train = load_classifier_results(str(folder / "trainResample0.csv"))
        np.testing.assert_allclose(head_probs, test.probabilities, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            stats["oob_probabilities"], train.probabilities, rtol=0, atol=1e-12
        )
        assert stats["dictionary_sha256"] == c2["dictionary_sha256"]
        assert stats["checkpoint"] == CHECKPOINT and stats["trees"] == 200
        assert "criterion" not in stats and "fit_memory_bytes" not in stats
        assert stats["fit_s"] == stats["fit_transform_s"] + stats["head_fit_s"]


def _fast_step(
    name, X, y, test, *, seed=0, train_estimate=False, export=None, extra_heads=()
):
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
        extra_heads=extra_heads,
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


def test_simple_heads_write_train_and_test_files(tmp_path, monkeypatch):
    X, y, Z, v = _data()
    monkeypatch.setattr(compare, "load_experiment_data", lambda *a: (X, y, Z, v, False))
    monkeypatch.setattr(confirmation, "run_step", _fast_step)
    compare.compare(
        ".", tmp_path, "Toy", 3, rank=CHECKPOINT_TWO, train=True, simple_heads=True
    )
    for name in (CHECKPOINT_TWO, *SIMPLE_HEAD_ARMS):
        folder = tmp_path / name / "Predictions" / "Toy"
        train = load_classifier_results(str(folder / "trainResample3.csv"))
        test = load_classifier_results(str(folder / "testResample3.csv"))
        assert (train.n_cases, test.n_cases, test.classifier_name) == (30, 15, name)
        np.testing.assert_allclose(train.probabilities.sum(axis=1), 1.0)
    with pytest.raises(ValueError):
        compare.compare(".", tmp_path, "Toy", 3, rank=CHECKPOINT, simple_heads=True)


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


@pytest.mark.parametrize("collection", ["mv", "ucr"])
def test_rotf_heads_hali(collection):
    import tomllib
    from dataclasses import dataclass

    path = Path(hali.__file__).parent / f"hali_rotf_heads_{collection}.toml"
    config = tomllib.loads(path.read_text())
    e = config["experiment"]
    exp = SimpleNamespace(
        name=e["name"],
        task=e["task"],
        resamples=tuple(range(e["resamples"])),
        extra_args=tuple(e["extra_args"]),
        n_jobs=e["n_jobs"],
        train_files=e["train_files"],
        data_dir=Path(e["data_dir"]),
        estimators=[
            SimpleNamespace(name=n) for n in config["estimators"]["ShapeletBased"]
        ],
    )
    assert hali.paired_module(exp).endswith(".compare")
    for change in ({"extra_args": ()}, {"train_files": False}):
        with pytest.raises(ValueError):
            hali.paired_module(SimpleNamespace(**{**vars(exp), **change}))

    @dataclass(frozen=True)
    class Task:
        estimator: str

    runner = SimpleNamespace(
        result_files=lambda experiment, task: [
            Path(task.estimator, "test"),
            Path(task.estimator, "train"),
        ],
        TASKS={"classification": None},
    )
    hali.configure(runner)
    files = runner.result_files(exp, Task(CHECKPOINT_TWO))
    assert len(files) == 6
    assert {f.parent.name for f in files} == {CHECKPOINT_TWO, *SIMPLE_HEAD_ARMS}
