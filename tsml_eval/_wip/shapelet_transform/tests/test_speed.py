"""One speed task runs every arm and marks itself finished with STC-C3-Fast."""

import json
from pathlib import Path

import numpy as np

from tsml_eval._wip.shapelet_transform import speed


def test_speed_task(tmp_path, monkeypatch):
    rng = np.random.default_rng(4)
    X = rng.normal(size=(30, 2, 40))
    y = np.arange(30) % 3
    X[y == 1, 0, 5:20] += 2
    monkeypatch.setattr(
        "tsml_eval.utils.datasets.load_experiment_data",
        lambda *a: (X[:20].copy(), y[:20], X[20:].copy(), y[20:], False),
    )
    # The reference is this checkout, so it must agree exactly.
    monkeypatch.setenv("STC_REFERENCE_DIR", str(Path(speed.__file__).parents[3]))
    speed.speed("data", tmp_path, "Toy", 0, draws=150, trees=4)
    lines = {
        arm: (tmp_path / arm / "Predictions/Toy/testResample0.csv")
        .read_text(encoding="utf-8")
        .splitlines()
        for arm in (speed.FAST, speed.REFERENCE, speed.RDST)
    }
    assert lines[speed.FAST][3:] == lines[speed.REFERENCE][3:]
    assert all(len(v) == 13 for v in lines.values())
    assert (tmp_path / speed.FAST / "Predictions/Toy/trainResample0.csv").is_file()
    stats = json.loads(lines[speed.FAST][1])
    assert stats["reference"]["same_dictionary"]
    assert stats["reference"]["train"]["max_probability_change"] == 0
    assert stats["plain"]["max_probability_change"] == 0
    assert stats["rdst"]["fit_s"] > 0
    monkeypatch.setattr(speed, "run_arm", None)
    speed.speed("data", tmp_path, "Toy", 0)
