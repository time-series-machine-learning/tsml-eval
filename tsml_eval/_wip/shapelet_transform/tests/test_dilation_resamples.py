"""Check the follow-up against both the pilot and the pinned aeon reference."""

from types import SimpleNamespace

import numpy as np
import pytest
from aeon.classification.shapelet_based import RDSTClassifier
from numpy.testing import assert_array_equal

from tsml_eval._wip.shapelet_transform import (
    analyse,
    compare,
    confirmation,
    dilation,
    hali,
)
from tsml_eval._wip.shapelet_transform._batch_shapelet_transform import _numba_threads
from tsml_eval._wip.shapelet_transform._quality_study import CONFIRM_ARMS
from tsml_eval.utils.resampling import stratified_resample_data


@pytest.mark.parametrize("seed", [1, 29])
def test_confirm_predictions(seed):
    """Check a full RDST prediction and both strides."""
    X = np.random.default_rng(11).normal(size=(545, 1, 54))
    train, test = X[:30], X[30:]
    y = np.arange(30) % 3
    ref = RDSTClassifier(max_shapelets=75, random_state=seed, n_jobs=1).fit(train, y)
    with _numba_threads(1):
        out = {
            name: confirmation._evaluate(name, train, y, test, seed, 75, 15)
            for name in CONFIRM_ARMS
        }
    assert_array_equal(out["RDST"][0], ref.predict_proba(test))
    assert out["RDST"][1]["retained"] == len(ref.transformer_.shapelets_[2])
    assert out["RDST"][1]["selection_s"] == 0
    assert out["RDST"][1]["template_budget"] == 75
    with _numba_threads(1):
        before = dilation._evaluate_pool("MinIG-Dilated", train, y, test, 75, 15, seed)
    for arm in ["MinIG-Count", "MinIG-Dilated"]:
        assert_array_equal(out[arm][0], before[arm][0])
        assert (
            out[arm][1]["candidate_histogram"] == out["RDST"][1]["candidate_histogram"]
        )
    for arm in ["MinIG-Count", "MinIG-Count-Contiguous"]:
        assert out[arm][1]["features"] == [0, 2]
        assert out[arm][1]["width"] == 2 * out[arm][1]["retained"] <= 30
    assert all(
        d == 1 for _, d, _ in out["MinIG-Count-Contiguous"][1]["candidate_histogram"]
    )


def test_confirmation_files(tmp_path, monkeypatch):
    """Require nonzero paired splits with the resample ID as the model seed."""
    X = np.random.default_rng(32).normal(size=(30, 1, 48))
    y = np.arange(30) % 3
    data = X[:24], y[:24], X[24:], y[24:]
    monkeypatch.setattr(compare, "load_experiment_data", lambda *args: (*data, True))
    real = confirmation.run_isolated

    def small(name, train, labels, test, seed):
        assert seed == 29
        return real(name, train, labels, test, seed, draws=51, width=9)

    monkeypatch.setattr(confirmation, "run_isolated", small)
    with pytest.raises(ValueError, match="1-29"):
        compare.compare(".", tmp_path, "Tiny", 0, confirm_dilation=True)
    compare.compare(".", tmp_path, "Tiny", 29, confirm_dilation=True)
    labels = stratified_resample_data(*data, random_state=29)[3]
    rows = analyse.read_triplet(
        tmp_path, "Tiny", CONFIRM_ARMS, resample=29, expected_labels=labels
    )
    assert {row["classifier"] for row in rows} == set(CONFIRM_ARMS)
    assert all(row["fit_s"] >= row["train_transform_s"] > 0 for row in rows)
    assert all(row["predict_s"] >= row["test_transform_s"] > 0 for row in rows)
    for row in rows:
        assert row["peak_rss_bytes"] >= row["fit_peak_rss_bytes"] > 0
        assert row["fit_memory_bytes"] >= 0
        if row["rss_scope"] == "phase":
            assert 0 < row["predict_peak_rss_bytes"] <= row["peak_rss_bytes"]
        else:
            assert row["predict_peak_rss_bytes"] is None


def test_rdst_only(tmp_path, monkeypatch):
    """Reproduce the RDST arm without running unrelated comparisons."""
    X = np.random.default_rng(32).normal(size=(30, 1, 48))
    y = np.arange(30) % 3
    data = X[:24], y[:24], X[24:], y[24:]
    monkeypatch.setattr(compare, "load_experiment_data", lambda *args: (*data, True))
    calls = []

    def small(name, train, labels, test, seed):
        calls.append((name, seed))
        return confirmation._evaluate(name, train, labels, test, seed, 51, 9)

    monkeypatch.setattr(confirmation, "run_isolated", small)
    compare.compare(".", tmp_path, "Tiny", 8, rdst_only=True)
    assert calls == [("RDST", 8)]
    labels = stratified_resample_data(*data, random_state=8)[3]
    analyse.read_triplet(
        tmp_path, "Tiny", ("RDST",), resample=8, expected_labels=labels
    )


def test_confirm_controller():
    """Keep the pilot and follow-up controller configurations separate."""
    experiment = SimpleNamespace(
        task="stc-comparison",
        name="stc-dilation-r1-29",
        resamples=tuple(range(1, 30)),
        extra_args=("--confirm-dilation",),
        n_jobs=1,
        estimators=[SimpleNamespace(name="STC")],
    )
    assert hali.paired_module(experiment) == compare.__name__
    experiment.extra_args = ("--dilation",)
    with pytest.raises(ValueError, match="Unexpected STC"):
        hali.paired_module(experiment)
