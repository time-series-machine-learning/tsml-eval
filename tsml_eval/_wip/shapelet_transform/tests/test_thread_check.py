"""The thread timing script on a tiny problem."""

import sys

import numpy as np
import pandas as pd

from tsml_eval._wip.shapelet_transform import thread_check


def test_thread_check(tmp_path, monkeypatch):
    """One row for each number of threads and repeat, all with the same model."""
    rng = np.random.default_rng(0)
    y = np.arange(48) % 2
    X = rng.normal(size=(48, 2, 50))
    X[y == 1, 0, :20] += 1
    folder = tmp_path / "Tiny"
    folder.mkdir()
    np.save(folder / "Tiny_X.npy", X)
    np.save(folder / "Tiny_y.npy", y)
    np.savetxt(folder / "test_indices_fold_0.txt", np.arange(30, 48), fmt="%d")
    out = tmp_path / "out.csv"
    options = "--jobs 1 3 --repeats 1 --draws 300 --trees 4".split()
    monkeypatch.setattr(sys, "argv", ["thread_check", str(out), str(folder), *options])
    thread_check.main()
    rows = pd.read_csv(out)
    assert rows.jobs.tolist() == [1, 3]
    assert rows.repeat.tolist() == [0, 0]
    assert rows.same_model.all()
    assert (rows.total_fit_s > 0).all() and (rows.peak_gb > 0).all()
    assert rows.accuracy.nunique() == 1
