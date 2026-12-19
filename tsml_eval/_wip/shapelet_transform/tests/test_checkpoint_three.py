"""STC checkpoint 3: the C1 transform with the SimpleRotF and PreVal vote head."""

import tomllib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import compare, confirmation, hali
from tsml_eval._wip.shapelet_transform._probability_heads import VoteHead
from tsml_eval._wip.shapelet_transform._quality_study import (
    CHECKPOINT,
    CHECKPOINT_THREE,
    CHECKPOINT_THREE_ARMS,
    CHECKPOINT_THREE_EXTRA,
    checkpoint_three_outputs,
)
from tsml_eval._wip.shapelet_transform.heads import make_head, run
from tsml_eval._wip.shapelet_transform.tests.test_checkpoint_two import (
    _data,
    _fast_step,
)
from tsml_eval.evaluation.storage import load_classifier_results


def _features(seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(60) % 3
    X = rng.normal(size=(60, 12))
    X[np.arange(60), y] += 3
    return X, y


def test_vote_is_the_mean_of_its_members():
    X, y = _features()
    vote, info = make_head("STC-C1-SimpleRotF-PreVal", 4)
    assert info["head_type"] == "VoteHead"
    assert info["members"] == ["SimpleRotF", "Ridge-PreVal"]
    members = [make_head(f"STC-C1-{m}", 4)[0] for m in info["members"]]
    train = vote.fit_predict_proba(X[:45], y[:45])
    expected = [m.fit_predict_proba(X[:45], y[:45]) for m in members]
    np.testing.assert_allclose(train, np.mean(expected, axis=0), atol=1e-12)
    np.testing.assert_allclose(
        vote.predict_proba(X[45:]),
        np.mean([m.predict_proba(X[45:]) for m in members], axis=0),
        atol=1e-12,
    )
    # The train estimate does not change the fitted vote.
    again = make_head("STC-C1-SimpleRotF-PreVal", 4)[0].fit(X[:45], y[:45])
    np.testing.assert_allclose(again.predict_proba(X[45:]), vote.predict_proba(X[45:]))
    assert vote.train_estimate_kind == "MemberMean"
    with pytest.raises(ValueError, match="at least one"):
        VoteHead([]).fit(X, y)


def test_c3_heads_fit_the_c1_features(tmp_path):
    """The vote, the class vote and the ridge must equal heads.py's heads on
    the saved C1 features."""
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
    probs, c3 = compare.evaluate(
        CHECKPOINT_THREE,
        X,
        y,
        Z,
        seed=0,
        draws=300,
        stc_steps=True,
        train_estimate=True,
        extra_heads=tuple(CHECKPOINT_THREE_EXTRA.values()),
    )
    assert c3["dictionary_sha256"] == c1["dictionary_sha256"]
    assert c3["checkpoint"] == CHECKPOINT_THREE and c3["head"] == "SimpleRotF-PreVal"
    assert c3["train_estimate"] == "VoteHead-MemberMean"
    outputs = {"STC-C1-SimpleRotF-PreVal": (probs, c3), **c3["extra_heads"]}
    for name, (head_probs, stats) in outputs.items():
        run(tmp_path / "Transforms", tmp_path / "heads", name, "Toy", 0, True)
        folder = tmp_path / "heads" / name / "Predictions" / "Toy"
        test = load_classifier_results(str(folder / "testResample0.csv"))
        train = load_classifier_results(str(folder / "trainResample0.csv"))
        np.testing.assert_allclose(head_probs, test.probabilities, rtol=0, atol=1e-6)
        np.testing.assert_allclose(
            stats["oob_probabilities"], train.probabilities, rtol=0, atol=1e-6
        )
    for name, (_, stats) in c3["extra_heads"].items():
        assert stats["checkpoint"] == CHECKPOINT_THREE
        assert stats["checkpoint_hilbert"] is True
        assert "member_0" not in stats or name.endswith("Class-PreVal")
        assert stats["fit_s"] == stats["fit_transform_s"] + stats["head_fit_s"]
    ridge = c3["extra_heads"]["STC-C1-Ridge-PreVal"][1]
    assert ridge["train_estimate"] == "ProbabilityHead-LOO"


@pytest.mark.parametrize("rank", list(CHECKPOINT_THREE_ARMS))
def test_c3_arms_write_train_and_test_files(tmp_path, monkeypatch, rank):
    X, y, Z, v = _data()
    monkeypatch.setattr(compare, "load_experiment_data", lambda *a: (X, y, Z, v, False))
    monkeypatch.setattr(confirmation, "run_step", _fast_step)
    compare.compare(".", tmp_path, "Toy", 0, rank=rank, train=True)
    config = CHECKPOINT_THREE_ARMS[rank]
    for name in checkpoint_three_outputs(rank):
        folder = tmp_path / name / "Predictions" / "Toy"
        train = load_classifier_results(str(folder / "trainResample0.csv"))
        test = load_classifier_results(str(folder / "testResample0.csv"))
        assert (train.n_cases, test.n_cases, test.classifier_name) == (30, 15, name)
        np.testing.assert_allclose(train.probabilities.sum(axis=1), 1.0)
        meta = (folder / "testResample0.csv").read_text().splitlines()[1]
        assert f'"checkpoint": "{rank}"' in meta
        assert f'"checkpoint_diff": {str(config["diff"]).lower()}' in meta
    with pytest.raises(ValueError):
        compare.compare(".", tmp_path, "Toy", 0, rank=rank)


def test_only_c3_itself_runs_resamples():
    for rank in CHECKPOINT_THREE_ARMS:
        if rank != CHECKPOINT_THREE:
            with pytest.raises(ValueError):
                compare.compare(".", ".", "Toy", 3, rank=rank, train=True)


@pytest.mark.parametrize(
    "config",
    [f"{s}_{c}" for s in ("c3", "c3_diff") for c in ("mv", "ucr")] + ["c3_mc_mv"],
)
def test_c3_hali(config):
    study = config.rsplit("_", 1)[0]
    path = Path(hali.__file__).parent / f"hali_{config}.toml"
    config = tomllib.loads(path.read_text())
    e = config["experiment"]
    resamples = e["resamples"]
    exp = SimpleNamespace(
        name=e["name"],
        task=e["task"],
        resamples=tuple(range(resamples) if isinstance(resamples, int) else resamples),
        extra_args=tuple(e["extra_args"]),
        n_jobs=e["n_jobs"],
        train_files=e["train_files"],
        data_dir=Path(e["data_dir"]),
        estimators=[
            SimpleNamespace(name=n) for n in config["estimators"]["ShapeletBased"]
        ],
    )
    assert hali.paired_module(exp).endswith(".compare")
    assert exp.resamples == (tuple(range(30)) if study == "c3" else (0,))
    for change in ({"train_files": False}, {"resamples": (0, 1)}):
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
    for estimator in exp.estimators:
        files = runner.result_files(exp, Task(estimator.name))
        assert len(files) == 6
        assert {f.parent.name for f in files} == set(
            checkpoint_three_outputs(estimator.name)
        )



def test_c3_arms_are_command_line_choices(monkeypatch, tmp_path):
    """argparse accepts each arm, so the run gets as far as loading data."""
    import runpy
    import sys
    import warnings

    for rank in CHECKPOINT_THREE_ARMS:
        argv = ["compare.py", str(tmp_path), str(tmp_path / "out"), rank, "No", "0"]
        monkeypatch.setattr(sys, "argv", [*argv, "-tr"])
        with pytest.raises(Exception), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            runpy.run_module(compare.__name__, run_name="__main__")
