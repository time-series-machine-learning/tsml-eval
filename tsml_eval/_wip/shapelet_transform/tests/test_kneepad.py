"""The KneE-PAD case study, on a small archive laid out like the published one."""

import csv
import io
import sys
import threading
import zipfile
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import kneepad
from tsml_eval._wip.shapelet_transform._strider_classifier import STRIDERClassifier


def _measured(call):
    start = perf_counter()
    return call(), perf_counter() - start, 1


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Ten patients, three trials a class. The classes differ on one injured shin."""
    rng = np.random.default_rng(0)
    folder = tmp_path_factory.mktemp("kneepad")
    with zipfile.ZipFile(folder / "dataset.zip", "w") as z:
        for patient in range(1, 11):
            for label in range(7):
                for trial in range(1, 4):
                    n = int(rng.integers(110, 150))
                    x = rng.normal(scale=0.3, size=(2, 4, 6, n))
                    wave = np.sin(np.linspace(0, 6, n)) * (1 + label % 3)
                    x[1 if patient in kneepad.LEFT_INJURED else 0, 2, 3] += wave
                    x = x.reshape(48, n)
                    if (patient, label, trial) == (2, 0, 3):
                        x = x[:, :0]
                    buffer = io.BytesIO()
                    np.save(buffer, x)
                    name = f"dataset/Subject_{patient}/{label}/Trial_{trial}/imu.npy"
                    z.writestr(name, buffer.getvalue())
    kneepad.prepare(folder / "dataset.zip", folder / "kneepad.npz")
    return folder / "kneepad.npz"


def test_channels():
    assert len(kneepad.CHANNELS) == 48
    assert kneepad.CHANNELS[0] == "injured rectus femoris acc x"
    assert kneepad.CHANNELS[24 + 6] == "healthy hamstrings acc x"
    assert len(kneepad.keep_channels("STRIDER")) == 48
    assert len(kneepad.keep_channels("STRIDER-no-healthy-gastrocnemius")) == 42
    assert kneepad.keep_channels("STRIDER-no-injured") == list(range(24, 48))
    assert len(kneepad.REMOVED) == 10


def test_align():
    """The mirror image of a trial, with the other leg injured, gives the same case."""
    x = np.random.default_rng(1).normal(size=(2, 4, 6, 300))
    signs = np.array([-1, 1, 1, 1, -1, -1])[:, None]
    mirrored = x[::-1] * signs
    right = kneepad.align(x.reshape(48, 300), False)
    left = kneepad.align(mirrored.reshape(48, 300), True)
    np.testing.assert_array_equal(right, left)
    assert right.shape == (48, kneepad.LENGTH)
    np.testing.assert_allclose(right[:, [0, -1]], x.reshape(48, 300)[:, [0, -1]])


def test_prepare(data):
    d = kneepad.load(data, "Squat")
    assert d["X"].shape == (89, 48, kneepad.LENGTH)  # one trial is empty
    assert len(kneepad.load(data, "Extension")["y"]) == 90
    for folds in d["fold"]:
        assert set(folds) == set(range(kneepad.FOLDS))
        for patient in set(d["patient"]):
            assert len(set(folds[d["patient"] == patient])) == 1
        for f in range(kneepad.FOLDS):
            assert set(d["y"][folds != f]) == {0, 1, 2}
    partitions = {
        frozenset(frozenset(d["patient"][f == k]) for k in range(kneepad.FOLDS))
        for f in d["fold"]
    }
    assert len(partitions) == kneepad.REPEATS
    # The informative channel is on the injured shin whichever leg that was.
    spread = d["X"].std(axis=2)
    assert (spread.argmax(axis=1) == 2 * 6 + 3).all()


def test_shapelets_and_matches(data):
    d = kneepad.load(data, "Extension")
    X = d["X"].astype(np.float64)
    model = STRIDERClassifier(draws=500, trees=10).fit(X, d["y"])
    transform = model.transform_
    rows = kneepad.shapelet_rows(transform, d["y"], d["patient"], d["trial"])
    scores = [r["binary_f"] for r in rows]
    assert scores == sorted(scores, reverse=True)
    assert "injured tibialis anterior gyro x" in rows[0]["channels"]
    features = transform.transform(X[:7])
    for row in rows[:20]:
        i = row["index"]
        start, best, series = kneepad.best_matches(transform, i, X[:7])
        np.testing.assert_allclose(best, features[:, i], rtol=1e-4, atol=1e-4)
        assert series.shape == (7, len(row["channels"].split(";")), kneepad.LENGTH)
        # The case, start, gap and channels recorded are those the values came from.
        case = np.flatnonzero(
            (d["patient"] == row["patient"]) & (d["trial"] == row["trial"])
            & (d["y"] == row["class"])
        )
        _, _, source = kneepad.best_matches(transform, i, X[case])
        at = row["start"] + row["gap"] * np.arange(row["points"])
        window = source[0][:, at]
        if row["normalised"]:
            window = window - window.mean(axis=1, keepdims=True)
            window /= window.std(axis=1, keepdims=True)
        values = transform.shapelets[i][7].reshape(window.shape)
        np.testing.assert_allclose(values, window, atol=1e-3)


def test_one_channel(data):
    d = kneepad.load(data, "Squat")
    X = d["X"].astype(np.float64)
    model = STRIDERClassifier(draws=300, trees=5)
    with kneepad.one_channel():
        single = model.fit(X, d["y"]).transform_.shapelet_channels_
    several = model.fit(X, d["y"]).transform_.shapelet_channels_
    assert {len(c) for c in single} == {1}
    assert {len(c) for c in several} == {1, 2, 3}


def test_one_and_score(data, tmp_path, capsys):
    results = tmp_path / "results"
    methods = ("STRIDER", kneepad.ONE_CHANNEL, "STRIDER-no-injured")
    for method in methods:
        row = kneepad.one(data, results, "Squat", method, 0, 0, _measured)
        assert row["train_cases"] + row["test_cases"] == 89
        assert row["channels"] == (24 if method == "STRIDER-no-injured" else 48)
    folder = kneepad.fit_folder(results, "Squat", "STRIDER", 0, 0)
    with np.load(folder / "examples.npz", allow_pickle=False) as z:
        assert z["0_series"].shape[0] == len(z["y"]) == len(z["0_start"])
    fits = kneepad.score(data, results, tmp_path / "out")
    assert len(fits) == 3
    with open(tmp_path / "out" / "shapelets.csv", newline="", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == kneepad.TOP
    assert "3 rows scored" in capsys.readouterr().out


def test_ensembles(data, tmp_path, monkeypatch):
    """Components leave tsml files, and the ensembles are built from what they left."""
    from tsml_eval.evaluation.storage import load_classifier_results

    def measure(name, X, y, X_test, measured, fit):
        assert fit == "fit_predict_proba"
        rng = np.random.default_rng(len(name))
        info = dict.fromkeys(("warm_up_s", "fit_s", "predict_s"), 2.0)
        # Many ties, as TDE has: the files must still agree with their accuracy.
        measured(lambda: rng.permuted(np.tile([0.5, 0.5, 0.0], (len(y), 1)), axis=1))
        info |= dict.fromkeys(("fit_peak_bytes", "predict_peak_bytes"), len(name))
        probs = rng.dirichlet(np.ones(3), len(X_test))
        probs[0] = [1 + 2e-16, 0, 0]
        return probs, info

    monkeypatch.setattr(kneepad, "measure", measure)
    d = kneepad.load(data, "Squat")
    for method in kneepad.GROUPS["components"]:
        row = kneepad.one(data, tmp_path, "Squat", method, 1, 2, _measured)
        folder = tmp_path / "tsml" / method / "Predictions" / "Squat"
        train = load_classifier_results(folder / "trainResample7.csv")
        test = load_classifier_results(folder / "testResample7.csv")
        in_test = d["fold"][1] == 2
        np.testing.assert_array_equal(train.class_labels, d["y"][~in_test])
        np.testing.assert_array_equal(test.class_labels, d["y"][in_test])
        assert row["train_accuracy"] == pytest.approx(train.accuracy, abs=1e-6)
    fits = {f["method"]: f for f in kneepad.score(data, tmp_path, tmp_path / "out")}
    assert set(fits) == {*kneepad.GROUPS["components"], *kneepad.ENSEMBLES}
    assert fits["HC2"]["fit_s"] == 8
    assert fits["HC2"]["fit_peak_bytes"] == len("DrCIF-500")


def test_combine():
    """The same vote as aeon's, given the same weights."""
    from aeon.classification.hybrid import HIVECOTEV2

    rng = np.random.default_rng(0)
    probs = [rng.dirichlet(np.ones(3), 20) for _ in range(4)]
    accuracies, prior = [0.9, 0.7, 0.8, 0.6], np.array([0.5, 0.3, 0.2])
    model = HIVECOTEV2()
    model.n_classes_, model.class_prior_ = 3, prior
    model.weights_ = [a**model.alpha for a in accuracies]
    np.testing.assert_allclose(
        kneepad.combine(probs, accuracies, prior), model._combine(probs)
    )


def test_run(data, tmp_path, monkeypatch):
    """Every missing fit is launched once, with a command that main reads back."""
    made, lock = [], threading.Lock()

    def one(source, results, exercise, method, repeat, fold):
        assert source == data.resolve()
        made.append((exercise, method, repeat, fold))
        folder = kneepad.fit_folder(results, exercise, method, repeat, fold)
        (folder / "result.json").write_text("{}", encoding="utf-8")

    def launch(command, stdout, stderr, env):
        assert command[0] == "taskset" and command[2] in ("6", "7")
        assert env["NUMBA_NUM_THREADS"] == "1"
        with lock:
            monkeypatch.setattr(sys, "argv", command[5:])
            kneepad.main()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(kneepad, "one", one)
    monkeypatch.setattr(kneepad, "physical_cores", lambda: list(range(8)))
    monkeypatch.setattr(kneepad.shutil, "which", lambda name: name)
    monkeypatch.setattr(kneepad.subprocess, "run", launch)
    steps = (("main", True, 8), ("main", False, 192), ("sensors", False, 500))
    for group, first, new in steps:
        before = len(made)
        assert kneepad.run(data, tmp_path, kneepad.GROUPS[group], 2, first) == 0
        assert len(made) - before == new
    assert len(set(made)) == 700


@pytest.mark.parametrize("method", ["RDST", "MR-Hydra", *kneepad.ENSEMBLES["HC2"]])
def test_methods_exist(method):
    from tsml_eval._wip.shapelet_transform.timing import CODE_NAMES
    from tsml_eval.experiments import get_classifier_by_name

    get_classifier_by_name(CODE_NAMES.get(method, method), random_state=0, n_jobs=1)


def test_summary():
    y = np.array([0, 1, 0, 1, 2])
    patient = np.array([1, 1, 2, 2, 2])
    probs = np.eye(3)[[0, 0, 0, 1, 2]]
    people, pooled, _ = kneepad.summarise(y, patient, probs)
    assert people == 0.75
    assert pooled == pytest.approx((1 + 0.5 + 1) / 3)
