"""Check the ExtraTrees classifier on a fixed Binary F transform."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import compare, confirmation, hali
from tsml_eval._wip.shapelet_transform._quality_study import EXTRA_TREES


def test_extra_trees(tmp_path, monkeypatch):
    X = np.random.default_rng(4).normal(size=(43, 2, 35))
    y = np.arange(43) % 10
    monkeypatch.setattr(
        compare,
        "load_experiment_data",
        lambda *a: (X[:30], y[:30], X[30:], y[30:], False),
    )
    monkeypatch.setattr(
        confirmation,
        "run_step",
        lambda *a, seed, trees: confirmation._step_worker(
            *a, draws=121, trees=trees, seed=seed
        ),
    )
    compare.compare(".", tmp_path, "Tiny", 0, rank=EXTRA_TREES)
    path = tmp_path / EXTRA_TREES / "Predictions" / "Tiny" / "testResample0.csv"
    lines = path.read_text().splitlines()
    meta = json.loads(lines[1])
    assert meta["trees"] == 500
    assert meta["classifier_type"] == "ExtraTreesClassifier"
    assert meta["criterion"] == "entropy"
    assert meta["max_features"] == "sqrt"
    _, ref = compare.evaluate(
        "STC-Rank-BinaryF",
        X[:30],
        y[:30],
        X[30:],
        seed=0,
        draws=121,
        trees=2,
        stc_steps=True,
    )
    for k in [
        "proposal_sha256",
        "dictionary_sha256",
        "thresholds_sha256",
        "templates",
        "quality_measure",
    ]:
        assert meta[k] == ref[k]
    assert len(lines) == 16
    with pytest.raises(ValueError):
        compare.compare(".", tmp_path, "Tiny", 1, rank=EXTRA_TREES)


@pytest.mark.parametrize("collection", ["mv", "ucr"])
def test_extra_hali(collection):
    exp = SimpleNamespace(
        name=f"stc-extra-{collection}-r0",
        task="stc-comparison",
        resamples=(0,),
        extra_args=(),
        n_jobs=1,
        estimators=[SimpleNamespace(name=EXTRA_TREES)],
    )
    assert hali.paired_module(exp).endswith(".compare")
    exp.estimators[0].name = "STC-Rank-BinaryF"
    with pytest.raises(ValueError):
        hali.paired_module(exp)
