"""The side by side timing of STRIDER, RDST and MultiROCKET-Hydra."""

import json
import subprocess
import threading
from time import perf_counter, sleep

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import timing
from tsml_eval._wip.shapelet_transform.timing import METHODS


def _measured(call):
    start = perf_counter()
    return call(), perf_counter() - start, 1


def _text(value):
    return "?" if np.isnan(value) else f"{value:.5f}"


def _write(folder, name, channels, version="", unequal=False, missing=False):
    rng = np.random.default_rng(0)
    (folder / name).mkdir(parents=True, exist_ok=True)
    for part, n in (("TRAIN", 12), ("TEST", 6)):
        lines = [f"@problemName {name}", "@timestamps false", f"@missing {str(missing).lower()}"]
        lines += [f"@univariate {str(channels == 1).lower()}"]
        lines += [f"@dimensions {channels}"] if channels > 1 else []
        lines += ["@equalLength false"] if unequal else ["@equalLength true"]
        lines += [] if unequal else ["@seriesLength 30"]
        lines += ["@classLabel true b a"]
        lines += ["@data"]
        for i in range(n):
            x = rng.normal(size=(channels, 30)) + (i % 2) * np.sin(np.arange(30))
            x = x[:, : 30 - i % 5] if unequal else x
            x[0, 3:6] = np.nan if missing else x[0, 3:6]
            series = ":".join(",".join(map(_text, c)) for c in x)
            lines.append(f"{series}:{'ab'[i % 2]}")
        file = folder / name / f"{name}{version}_{part}.ts"
        file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_problems():
    assert len(timing.problems("UCR")) == 142
    assert len(timing.problems("Multiverse")) == 62
    for collection, name in (("UCR", "ucr142"), ("Multiverse", "multiverse_core66")):
        text = (timing.HERE / f"{name}.txt").read_text(encoding="utf-8")
        assert set(timing.problems(collection)) <= set(text.split())
    # The largest fit has to go beside others in the default budget.
    needs = timing.needs().values()
    assert max(timing.memory(n, m) for n in needs for m in METHODS) < 130


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("channels", [1, 3])
def test_one(tmp_path, method, channels):
    if method == "MR-Hydra":
        pytest.importorskip("torch")
    _write(tmp_path / "data", "Try", channels)
    args = (str(tmp_path / "data"), tmp_path, "UCR", method, "Try")
    a = timing.one(*args, measured=_measured)
    file = timing.result_file(tmp_path, "UCR", method, "Try")
    assert json.loads(file.read_text(encoding="utf-8")) == a
    assert a["fit_s"] > 0 and a["predict_s"] > 0 and a["warm_up_s"] > 0
    assert (a["train_cases"], a["test_cases"], a["channels"]) == (12, 6, channels)
    b = timing.one(*args, measured=_measured)
    assert a["predictions_md5"] == b["predictions_md5"]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "problem", ["JapaneseVowels", "HouseholdPowerConsumption1_disc"]
)
def test_unequal_or_missing(tmp_path, method, problem):
    if method == "MR-Hydra":
        pytest.importorskip("torch")
    unequal = problem == "JapaneseVowels"
    data, version = tmp_path / "data", timing.VERSIONS[problem]
    _write(data, problem, 3, unequal=unequal, missing=not unequal)
    _write(data, problem, 3, version)
    row = timing.one(str(data), tmp_path, "Multiverse", method, problem, _measured)
    assert (row["channels"], row["length"], row["train_cases"]) == (3, 30, 12)
    used = timing.data_file(data, method, problem, "TRAIN").name
    assert used == f"{problem}{'' if method == 'STRIDER' else version}_TRAIN.ts"


def test_versions_are_timed_problems():
    assert set(timing.VERSIONS) <= set(timing.problems("Multiverse"))


def test_memory_is_shared_in_order():
    shared, now, seen, order = timing._Memory(10), [], [], []
    lock = threading.Lock()

    def use(need):
        with shared.hold(need):
            with lock:
                now.append(min(need, 10))
                seen.append(sum(now))
                order.append(need)
            sleep(0.05)
            with lock:
                now.remove(min(need, 10))

    wanted = [6, 5, 9, 1, 2, 30]
    threads = [threading.Thread(target=use, args=(n,)) for n in wanted]
    for t in threads:
        t.start()
        sleep(0.01)
    for t in threads:
        t.join(10)
    # A small fit does not overtake the large one, so that is never starved.
    assert order[:3] == [6, 5, 9] and sorted(order) == sorted(wanted)
    assert max(seen) <= 10 and shared.free == 10 and not shared.queue


def test_run(tmp_path, monkeypatch):
    calls = []

    def fake(command, **options):
        collection, method, problem = command[-3:]
        calls.append((command[2], method, problem))
        path = timing.result_file(tmp_path, collection, method, problem)
        path.parent.mkdir(parents=True, exist_ok=True)
        if (method, problem) != ("RDST", "Coffee"):
            path.write_text(json.dumps({"method": method}), encoding="utf-8")
        assert options["env"]["OMP_NUM_THREADS"] == "1"
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(timing.subprocess, "run", fake)
    monkeypatch.setattr(timing.shutil, "which", lambda name: name)
    monkeypatch.setattr(timing, "physical_cores", lambda: [0, 1, 2, 3])
    names = ["Coffee", "GunPoint", "Beef"]
    for name in names:
        _write(tmp_path / "data", name, 1)
    data = {"UCR": str(tmp_path / "data")}
    assert timing.run(data, tmp_path, jobs=2, only=names) == 1
    assert len(calls) == 9
    for name in names:
        mine = [c for c in calls if c[2] == name]
        assert len({core for core, _, _ in mine}) == 1
        assert {m for _, m, _ in mine} == set(METHODS)
    assert {c[0] for c in calls} <= {"2", "3"}
    calls.clear()
    assert timing.run(data, tmp_path, jobs=2, only=names) == 1
    assert [c[1:] for c in calls] == [("RDST", "Coffee")]
    assert len(timing.score(tmp_path, tmp_path / "timing.csv")) == 8


def test_stc_only(tmp_path, monkeypatch):
    _write(tmp_path / "data", "Try", 1)
    row = timing.one(str(tmp_path / "data"), tmp_path, "UCR", "STC", "Try", _measured)
    assert row["method"] == "STC" and row["fit_s"] > 0
    order = []

    def fake(task, cores, shared, methods):
        order.append((task[3], methods, timing.memory(task[-1], "STC")))
        return 0

    monkeypatch.setattr(timing, "_problem", fake)
    monkeypatch.setattr(timing, "physical_cores", lambda: [0])
    names = ["Coffee", "KeplerLightCurves"]
    for name in names:
        _write(tmp_path / "data", name, 1)
    data = {"UCR": str(tmp_path / "data")}
    assert timing.run(data, tmp_path, only=names, methods=["STC"]) == 0
    assert [o[:2] for o in order] == [("KeplerLightCurves", ["STC"]), ("Coffee", ["STC"])]
    needs = [n for (c, _), n in timing.needs().items() if c == "UCR"]
    assert max(8 * timing.memory(n, "STC") for n in needs) < 130
