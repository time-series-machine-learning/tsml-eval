"""The study of time and memory against cases and length."""

import json

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import scaling


@pytest.fixture
def problem(tmp_path):
    folder = tmp_path / "data" / "Try"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for part, n in (("TRAIN", 60), ("TEST", 120)):
        lines = ["@problemName Try", "@timestamps false", "@missing false"]
        lines += ["@univariate true", "@equalLength true", "@seriesLength 40"]
        lines += ["@classLabel true a b", "@data"]
        for i in range(n):
            x = rng.normal(size=40) + (i % 2) * np.sin(np.arange(40))
            lines.append(",".join(f"{v:.4f}" for v in x) + f":{'ab'[i % 2]}")
        text = "\n".join(lines) + "\n"
        (folder / f"Try_{part}.ts").write_text(text, encoding="utf-8")
    return folder


def test_sample():
    X = np.arange(200)[:, None, None] + np.linspace(0, 1, 11)[None, None]
    y = np.arange(200) % 2
    a, b, c = scaling.sample(X, y, 50, 21, 0)
    assert a.shape == (50, 1, 21) and c.shape == (100, 1, 21) and b.sum() == 25
    np.testing.assert_allclose(np.diff(a[:, 0]), 0.05)
    assert not set(a[:, 0, 0]) & set(c[:, 0, 0])


def test_measured_sees_memory():
    _, seconds, grown = scaling.measured(lambda: np.ones(20_000_000).sum())
    assert seconds > 0 and grown > 100e6


def test_growth():
    assert scaling.growth([1, 2, 4], [3, 12, 48]) == pytest.approx(2)


def test_run_and_score(problem, tmp_path, monkeypatch):
    sizes = {"cases": [(20, 30), (40, 30)], "length": [(20, 30), (20, 60)]}
    monkeypatch.setattr(scaling, "SIZES", sizes)
    out = tmp_path / "results"
    assert scaling.run(problem, out, ["RDST", "STC"], [0], repeats=1) == 0
    rows, table = scaling.score(out, tmp_path / "s.csv")
    assert len(rows) == 6 and all(r["fit_s"] > 0 for r in rows)
    assert ("STC", "length", "fit_s") in table
    # A line ends after the first fit over the limit, also when it is found finished.
    big = scaling.result_file(out, "RDST", 20, 30, 0)
    row = json.loads(big.read_text(encoding="utf-8"))
    big.write_text(json.dumps({**row, "fit_s": 1e6}), encoding="utf-8")
    scaling.result_file(out, "RDST", 40, 30, 0).unlink()
    assert scaling.run(problem, out, ["RDST"], [0], repeats=1) == 0
    assert not scaling.result_file(out, "RDST", 40, 30, 0).exists()
