"""The MONSTER runner on a toy dataset in MONSTER's layout."""

import json

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import monster
from tsml_eval._wip.shapelet_transform._strider_classifier import STRIDERClassifier

SMALL = dict(draws=300, trees=5)


@pytest.fixture
def toy(tmp_path):
    """A dataset of 120 cases, whose label 9 is in the test part of fold 1 only."""
    rng = np.random.default_rng(0)
    y = np.tile([3, 5], 60)
    X = rng.normal(size=(120, 2, 40)).astype(np.float32)
    X[y == 5, 1, 5:20] += 2
    y[0] = 9
    folder = tmp_path / "Toy"
    folder.mkdir()
    np.save(folder / "Toy_X.npy", X)
    np.save(folder / "Toy_y.npy", y)
    np.savetxt(folder / "test_indices_fold_1.txt", np.arange(0, 120, 4), fmt="%d")
    return tmp_path, X.astype(np.float64), y


def test_run(toy, tmp_path, monkeypatch):
    """Blocks give the classifier's own predictions, and a finished fold is skipped."""
    root, X, y = toy
    monkeypatch.setattr(monster, "BLOCK_CASES", 7)
    row = monster.run(root, tmp_path / "out", "Toy", 1, **SMALL)
    test = np.arange(0, 120, 4)
    train = np.setdiff1d(np.arange(120), test)
    clf = STRIDERClassifier(random_state=1, **SMALL).fit(X[train], y[train])
    out = tmp_path / "out" / "STRIDER"
    path = out / "Predictions" / "Toy" / "testResample1.csv"
    lines = path.read_text().splitlines()
    assert len(lines) == 3 + len(test)
    saved = np.array([[float(v) for v in l.split(",")[3:6]] for l in lines[3:]])
    np.testing.assert_allclose(saved[:, :2], clf.predict_proba(X[test]), atol=1e-5)
    assert (saved[:, 2] == 0).all()
    assert row["accuracy"] == np.mean(clf.predict(X[test]) == y[test])
    assert (row["train_cases"], row["test_cases"], row["classes"]) == (90, 30, 3)
    assert json.loads((out / "Runs/Toy/fold1.json").read_text()) == row
    assert not [p for p in out.rglob("tmp*")]
    assert monster.run(root, tmp_path / "out", "Toy", 1, **SMALL) is None


def test_large(toy, tmp_path, monkeypatch):
    """Many test cases give a small .npz, and a sample (rounded down) can be fitted."""
    root, _, y = toy
    monkeypatch.setattr(monster, "FILE_CASES", 10)
    row = monster.run(root, tmp_path / "big", "Toy", 1, train_cases=40, **SMALL)
    assert row["train_cases"] == 39 and row["train_cases_available"] == 90
    out = np.load(tmp_path / "big/STRIDER/Predictions/Toy/testResample1.npz")
    codes = np.unique(y, return_inverse=True)[1][::4]
    assert np.mean(out["predicted"] == codes) == row["accuracy"]


def test_check(toy):
    """Shapes, classes and cases with missing values."""
    root, X, _ = toy
    path = root / "Toy" / "Toy_X.npy"
    assert monster.check(root, "Toy", [1])["cases_with_missing"] == 0
    X[5, 0, 3] = np.nan
    np.save(path, X)
    row = monster.check(root, "Toy", [1])
    assert (row["cases_with_missing"], row["fold1"]) == (1, [90, 30, 0])
    with pytest.raises(ValueError, match="missing"):
        monster.run(root, root / "bad", "Toy", 1, **SMALL)


def test_mr_hydra(toy, tmp_path):
    """MR-Hydra gives aeon's own predictions, in its own folder."""
    pytest.importorskip("torch")
    from aeon.classification.convolution_based import MultiRocketHydraClassifier

    root, X, y = toy
    out = tmp_path / "mrh"
    with pytest.raises(ValueError, match="CPU"):
        monster.run(root, out, "Toy", 1, device="cpu", classifier="MR-Hydra")
    row = monster.run(root, out, "Toy", 1, classifier="MR-Hydra")
    test = np.arange(0, 120, 4)
    train = np.setdiff1d(np.arange(120), test)
    clf = MultiRocketHydraClassifier(random_state=1).fit(X[train], y[train])
    assert row["accuracy"] == np.mean(clf.predict(X[test]) == y[test])
    assert "shapelets" not in row and row["classes"] == 3
    path = out / "MR-Hydra/Predictions/Toy/testResample1.csv"
    assert "MR-Hydra" in path.read_text().splitlines()[0]
    assert not (out / "STRIDER").exists()
