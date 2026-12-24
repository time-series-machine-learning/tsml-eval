"""STC checkpoint 3: the C1 transform with the SimpleRotF and PreVal vote head."""

import tomllib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import compare, confirmation, hali
from tsml_eval._wip.shapelet_transform._class_floor import ClassFloorTransform
from tsml_eval._wip.shapelet_transform._probability_heads import VoteHead
from tsml_eval._wip.shapelet_transform._quality_study import (
    CHECKPOINT,
    CHECKPOINT_THREE,
    CHECKPOINT_THREE_ARMS,
    CHECKPOINT_THREE_EXTRA,
    CHECKPOINT_THREE_RESAMPLED,
    CHECKPOINT_THREE_TREES,
    CHECKPOINT_THREE_TREES_HEAD,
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


def test_c3_only_reproduces_vote(tmp_path, monkeypatch):
    """Dropping the extra heads preserves both sets of vote predictions."""
    X, y, Z, v = _data()
    monkeypatch.setattr(compare, "load_experiment_data", lambda *a: (X, y, Z, v, False))
    monkeypatch.setattr(confirmation, "run_step", _fast_step)
    split = 3
    for only in (False, True):
        compare.compare(
            ".", tmp_path / str(only), "Toy", split, rank=CHECKPOINT_THREE,
            train=True, c3_only=only,
        )
    assert [f.name for f in (tmp_path / "True").iterdir()] == [CHECKPOINT_THREE]
    for kind in ("train", "test"):
        path = Path(CHECKPOINT_THREE, "Predictions", "Toy", f"{kind}Resample{split}.csv")
        old, new = (
            (tmp_path / str(only) / path).read_text().splitlines()[3:]
            for only in (False, True)
        )
        assert old and old == new


def test_only_c3_itself_runs_resamples():
    for rank in CHECKPOINT_THREE_ARMS:
        if rank != CHECKPOINT_THREE:
            with pytest.raises(ValueError):
                compare.compare(".", ".", "Toy", 3, rank=rank, train=True)


@pytest.mark.parametrize("rank", CHECKPOINT_THREE_RESAMPLED)
def test_stopping_arms_resample_with_vote_only(tmp_path, monkeypatch, rank):
    """Study C's resamples 1-29 write the vote alone, as at split 0."""
    X, y, Z, v = _data()
    monkeypatch.setattr(compare, "load_experiment_data", lambda *a: (X, y, Z, v, False))
    monkeypatch.setattr(confirmation, "run_step", _fast_step)
    for split, only in ((0, False), (0, True), (3, True)):
        compare.compare(
            ".", tmp_path / f"{split}{only}", "Toy", split, rank=rank,
            train=True, c3_only=only,
        )
    assert [f.name for f in (tmp_path / "3True").iterdir()] == [rank]
    for kind in ("train", "test"):
        path = Path(rank, "Predictions", "Toy", f"{kind}Resample0.csv")
        old, new = ((tmp_path / f"0{only}" / path).read_text().splitlines()[3:] for only in (False, True))
        assert old and old == new
        assert (tmp_path / "3True" / rank / "Predictions" / "Toy" / f"{kind}Resample3.csv").exists()
    for other in set(CHECKPOINT_THREE_ARMS) - {CHECKPOINT_THREE, *CHECKPOINT_THREE_RESAMPLED}:
        with pytest.raises(ValueError):
            compare.compare(".", tmp_path, "Toy", 0, rank=other, train=True, c3_only=True)


@pytest.mark.parametrize(
    "config",
    [f"hali_{s}_{c}" for s in ("c3", "c3_diff") for c in ("mv", "ucr")]
    + [
        "hali_c3_mc_mv",
        "hali_c3_ucr142",
        "iridis6_c3_next_ucr",
        "iridis6_c3_next_mv",
        "iridis6_c3_eeg_core90",
        "iridis6_c3_mcr3_d20k_mv",
        "iridis6_c3_mv66",
        "hali_c3_stop_ucr",
        "hali_c3_stop_mv",
        "iridis6_c3_stop_r1_29_ucr",
        "iridis6_c3_stop_r1_29_mv",
        "iridis6_c3_mcr3_r1_29_mv",
        "iridis6_c3_cov_mv",
        "iridis6_c3_mcr3ts_eeg_core90",
        "iridis6_c3_mcr3ts_mv66",
        "iridis6_c3_t500_ucr",
        "hali_c3_t500_ucr",
        "hali_c3_dict_ucr",
        "iridis6_c3_lean_ucr",
        "iridis6_c3_lean_k2000_ucr",
        "iridis6_c3_lean_s1000_k2000_ucr",
        "iridis6_c3_lean_s1000_k2000_mv66",
        "iridis6_c3_lean_s1000_k2000_mcr3_mv66",
        "iridis6_c3_lean_s1000_k2000_mcr3_eeg_core90",
        "iridis6_c3_diff_hilbert_ucr",
        "iridis6_strider_kernels_ucr",
        "hali_strider_select_ucr",
        "hali_strider_lengths_ucr",
        "iridis6_strider_kernels_mv66",
        "iridis6_strider_ablation_ucr_r0",
        "iridis6_strider_ablation_mv66_r0",
        "iridis6_strider_ablation_floor_ucr_r0",
        "iridis6_strider_ablation_floor_mv_r0",
    ],
)
def test_c3_hali(config):
    study = config.split("_", 1)[1].rsplit("_", 1)[0]
    path = Path(hali.__file__).parent / f"{config}.toml"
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
    if "r1_29" in path.name:
        assert exp.resamples == tuple(range(1, 30))
    elif "eeg" in path.name:
        assert exp.resamples == (0,)
    elif "diff_hilbert" in path.name or "s1000_k2000" in path.name:
        assert exp.resamples == tuple(range(30))
    elif "t500" in path.name:
        assert exp.resamples == tuple(range(30 if "iridis6" in path.name else 1))
    else:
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
        if "--c3-only" in exp.extra_args:
            assert files == [Path(estimator.name, k) for k in ("test", "train")]
            continue
        if "--c3-trees" in exp.extra_args:
            assert files == [Path(CHECKPOINT_THREE_TREES, k) for k in ("test", "train")]
            continue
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


def test_next_arms_change_one_thing():
    """The next-study arms differ from STC-C3 only in draws or channel count."""
    base = CHECKPOINT_THREE_ARMS[CHECKPOINT_THREE]
    for name in ("STC-C3-D20K", "STC-C3-D40K"):
        config = dict(CHECKPOINT_THREE_ARMS[name])
        assert config.pop("draws") == int(name[-3:-1]) * 1000
        assert config == base
    for name, k in (("STC-C3-MCR3", 3), ("STC-C3-MCR8", 8)):
        config = dict(CHECKPOINT_THREE_ARMS[name])
        assert config.pop("shapelet_channels") == k
        assert config.pop("proba_multichannel") == 1.0
        assert config.pop("channel_count") == "uniform"
        assert config == base


def test_dictionary_arms_change_only_the_cap():
    base = CHECKPOINT_THREE_ARMS[CHECKPOINT_THREE]
    for k in (2000, 4000):
        config = dict(CHECKPOINT_THREE_ARMS[f"STC-C3-K{k}"])
        assert config.pop("dictionary") == k
        assert config == base
    config = dict(CHECKPOINT_THREE_ARMS["STC-C3-Lean-K2000"])
    assert config.pop("dictionary") == 2000
    assert config == CHECKPOINT_THREE_ARMS["STC-C3-Lean"]
    config = dict(CHECKPOINT_THREE_ARMS["STC-C3-Lean-S1000-K2000"])
    assert config.pop("dictionary") == 2000
    assert config == CHECKPOINT_THREE_ARMS["STC-C3-Lean-S1000"]
    config = dict(CHECKPOINT_THREE_ARMS["STC-C3-Lean-S1000-K2000-MCR3"])
    assert config.pop("shapelet_channels") == 3
    assert config.pop("proba_multichannel") == 1.0
    assert config.pop("channel_count") == "uniform"
    assert config == CHECKPOINT_THREE_ARMS["STC-C3-Lean-S1000-K2000"]


@pytest.mark.parametrize("n", [100, 240])
def test_bigger_dictionaries_nest(n):
    """Same draws, more kept; at 10 n <= 1,000 the arms equal STC-C3."""
    rng = np.random.default_rng(3)
    y = np.arange(n) % 2
    X = rng.normal(size=(n, 1, 40))
    X[y == 1, :, 10:20] += 1.5
    kept, stats = {}, {}
    for rank in ("STC-C3", "STC-C3-K2000", "STC-C3-K4000"):
        cap = CHECKPOINT_THREE_ARMS[rank].get("dictionary")
        t = ClassFloorTransform(
            n_shapelet_samples=3000,
            hilbert=True,
            max_shapelets=None if cap is None else min(10 * n, cap),
        ).fit(X, y)
        kept[rank] = set(t.draw_ids_.tolist())
        stats[rank] = (t.proposal_sha256_, t.n_shapelet_samples_)
    small, middle, large = kept.values()
    assert len(set(stats.values())) == 1
    assert small <= middle <= large
    if n == 100:
        assert small == large
    else:
        assert len(small) <= 1000 < len(middle) <= 2000 < len(large) <= 2400


@pytest.mark.parametrize("n, expected", [(30, 300), (300, 3000), (900, 4000)])
def test_dictionary_cap_passed_by_compare(monkeypatch, n, expected):
    from tsml_eval._wip.shapelet_transform import _class_floor

    seen = {}

    class Stop(Exception):
        pass

    class Spy(_class_floor.ClassFloorTransform):
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)
            super().__init__(*args, **kwargs)

        def fit_transform(self, *args, **kwargs):
            raise Stop

    monkeypatch.setattr(_class_floor, "ClassFloorTransform", Spy)
    X, y = np.random.default_rng(0).normal(size=(n, 1, 30)), np.arange(n) % 3
    for rank, cap in (("STC-C3-K4000", expected), ("STC-C3", None)):
        seen.clear()
        with pytest.raises(Stop):
            compare.evaluate(rank, X, y, X[:3], seed=0, draws=300, stc_steps=True)
        assert seen.get("max_shapelets") == cap
        assert seen["n_shapelet_samples"] == 300


def test_draw_arms_use_more_draws(monkeypatch):
    """compare.py builds the D20K transform with 20,000 draws."""
    from tsml_eval._wip.shapelet_transform import _class_floor

    X, y, Z, _ = _data()
    seen = {}

    class Stop(Exception):
        pass

    class Spy(_class_floor.ClassFloorTransform):
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)
            super().__init__(*args, **kwargs)

        def fit_transform(self, *args, **kwargs):
            raise Stop

    monkeypatch.setattr(_class_floor, "ClassFloorTransform", Spy)
    with pytest.raises(Stop):
        compare.evaluate("STC-C3-D20K", X, y, Z, seed=0, draws=300, stc_steps=True)
    assert seen["n_shapelet_samples"] == 20000
    seen.clear()
    with pytest.raises(Stop):
        compare.evaluate("STC-C3-MCR3", X, y, Z, seed=0, draws=300, stc_steps=True)
    assert seen["n_shapelet_samples"] == 300
    assert seen["channel_count"] == "uniform" and seen["shapelet_channels"] == 3
    seen.clear()
    with pytest.raises(Stop):
        compare.evaluate(
            "STC-C3-MCR3-D20K", X, y, Z, seed=0, draws=300, stc_steps=True
        )
    assert seen["n_shapelet_samples"] == 20000
    assert seen["channel_count"] == "uniform" and seen["shapelet_channels"] == 3


def test_500_tree_forest_nests_the_200_tree_forest():
    """With one seed, SimpleRotF500's first 200 trees are SimpleRotF's."""
    X, y = _features()
    small, info = make_head("STC-C1-SimpleRotF", 7)
    large, large_info = make_head("STC-C1-SimpleRotF500", 7)
    assert info["n_estimators"] == 200 and large_info["n_estimators"] == 500
    assert {k: v for k, v in large_info.items() if k != "n_estimators"} == {
        k: v for k, v in info.items() if k != "n_estimators"
    } | {"head": "SimpleRotF500"}
    small.fit(X[:45], y[:45])
    large.fit(X[:45], y[:45])
    large.estimators_ = large.estimators_[:200]
    np.testing.assert_array_equal(large.predict_proba(X[45:]), small.predict_proba(X[45:]))
    vote, vote_info = make_head(CHECKPOINT_THREE_TREES_HEAD, 7)
    assert vote_info["members"] == ["SimpleRotF500", "Ridge-PreVal"]
    assert vote_info["n_estimators"] == 500


def test_c3_trees_writes_only_the_500_tree_vote(tmp_path, monkeypatch):
    """--c3-trees: the STC-C3 transform, only STC-C3-T500 written, train files too."""
    import json

    X, y, Z, v = _data()
    monkeypatch.setattr(compare, "load_experiment_data", lambda *a: (X, y, Z, v, False))
    monkeypatch.setattr(confirmation, "run_step", _fast_step)
    for split in (0, 4):
        compare.compare(
            ".", tmp_path / "t", "Toy", split, rank=CHECKPOINT_THREE, train=True,
            c3_trees=True,
        )
    compare.compare(".", tmp_path / "c3", "Toy", 0, rank=CHECKPOINT_THREE, train=True)
    assert [f.name for f in (tmp_path / "t").iterdir()] == [CHECKPOINT_THREE_TREES]
    folder = tmp_path / "t" / CHECKPOINT_THREE_TREES / "Predictions" / "Toy"
    assert sorted(f.name for f in folder.iterdir()) == [
        f"{k}Resample{s}.csv" for k in ("test", "train") for s in (0, 4)
    ]
    meta = json.loads((folder / "testResample0.csv").read_text().splitlines()[1])
    base = tmp_path / "c3" / CHECKPOINT_THREE / "Predictions" / "Toy" / "testResample0.csv"
    c3 = json.loads(base.read_text().splitlines()[1])
    assert meta["dictionary_sha256"] == c3["dictionary_sha256"]
    assert meta["checkpoint"] == CHECKPOINT_THREE and meta["n_estimators"] == 500
    assert meta["head"] == "SimpleRotF500-PreVal"
    assert meta["c3_head_fit_s"] > 0 and "c3_head_predict_s" in meta
    assert meta["fit_s"] == meta["fit_transform_s"] + meta["head_fit_s"]
    for kwargs in (
        {"rank": CHECKPOINT_THREE, "c3_only": True},
        {"rank": CHECKPOINT_THREE + "-Stop"},
    ):
        with pytest.raises(ValueError, match="c3-trees"):
            compare.compare(".", tmp_path / "x", "Toy", 0, train=True, c3_trees=True, **kwargs)
