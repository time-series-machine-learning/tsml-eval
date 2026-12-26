"""One fit writes the regressor's file and four for its heads."""

from types import SimpleNamespace

import numpy as np

from tsml_eval._wip.shapelet_transform import hali, regression_heads
from tsml_eval.evaluation.storage import load_regressor_results
from tsml_eval.experiments.regression_experiments import run_experiment


def _write(folder, name):
    rng = np.random.default_rng(7)
    (folder / name).mkdir()
    for split, n in (("TRAIN", 30), ("TEST", 8)):
        X = rng.normal(size=(n, 30))
        with (folder / name / f"{name}_{split}.ts").open("w") as stream:
            stream.write(f"@problemName {name}\n@timestamps false\n@univariate true\n")
            stream.write("@equalLength true\n@targetlabel true\n@data\n")
            for x in X:
                stream.write(",".join(map(str, x)) + f":{x[:9].mean()}\n")


def test_five_files(tmp_path, capsys):
    """The main file matches the standard code, and the heads average to it."""
    name, data = "STRIDER-LenSet-Split", "Tiny"
    _write(tmp_path, data)
    small = dict(draws=60, trees=5)
    ours, standard = tmp_path / "ours", tmp_path / "standard"
    regression_heads.run(str(tmp_path), ours, name, data, 0, **small)
    args = [str(tmp_path), str(standard), name, data, "0"]
    args += ["-kw", "draws", "60", "int", "-kw", "trees", "5", "int"]
    run_experiment(args)
    files = regression_heads.outputs(ours, name, data, 0)
    assert len(files) == 5 and all(p.is_file() for p in files)
    test, forest, forest_train, ridge, ridge_train = (
        load_regressor_results(str(p)) for p in files
    )
    other = load_regressor_results(
        str(regression_heads.outputs(standard, name, data, 0)[0])
    )
    np.testing.assert_array_equal(test.predictions, other.predictions)
    assert test.fit_time > 0
    np.testing.assert_allclose(
        test.predictions, (forest.predictions + ridge.predictions) / 2, atol=1e-9
    )
    for part in (forest_train, ridge_train):
        assert len(part.predictions) == 30
        np.testing.assert_array_equal(part.target_labels, forest_train.target_labels)
    # Complete tasks are skipped, and one missing file runs the task again.
    capsys.readouterr()
    regression_heads.run(str(tmp_path), ours, name, data, 0, **small)
    assert "already present" in capsys.readouterr().out
    files[-1].unlink()
    regression_heads.run(str(tmp_path), ours, name, data, 0, **small)
    assert files[-1].is_file()


def test_runner_waits_for_the_same_files():
    """The controller's list of outputs is the one the task writes."""
    from dataclasses import dataclass
    from pathlib import Path

    @dataclass(frozen=True)
    class Task:
        estimator: str
        dataset: str = "Tiny"

    def result_files(experiment, task):
        root = Path("r") / task.estimator / "Predictions" / task.dataset
        return [root / "testResample0.csv"]

    runner = SimpleNamespace(result_files=result_files, TASKS={"classification": 0})
    hali.configure(runner)
    experiment = SimpleNamespace(
        name=hali.REGRESSION_EXPERIMENT,
        task="regression",
        resamples=(0,),
        extra_args=(),
        n_jobs=1,
        train_files=False,
        estimators=[SimpleNamespace(name=n) for n in hali.REGRESSION_ARMS],
    )
    for arm in hali.REGRESSION_ARMS:
        expected = regression_heads.outputs("r", arm, "Tiny", 0)
        assert runner.result_files(experiment, Task(arm)) == expected
    assert runner._entry_module(experiment).endswith(".regression_heads")
