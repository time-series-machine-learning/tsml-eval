"""Verify identical pooling inputs across the quality study."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from tsml_eval._wip.shapelet_transform._quality_study import RANKS
from tsml_eval._wip.shapelet_transform._shapelet_quality import (
    QUALITY_MEASURES,
    _shapelet_quality,
)
from tsml_eval._wip.shapelet_transform.pooling import PoolingTransform


def test_binary_f_resamples(tmp_path, monkeypatch):
    """Use the split ID for the partition, transform, forest and output."""
    import json

    from tsml_eval._wip.shapelet_transform import compare, confirmation

    X = np.random.default_rng(31).normal(size=(24, 2, 34))
    y = np.arange(24) % 2
    monkeypatch.setattr(
        compare,
        "load_experiment_data",
        lambda data, ds, r, pre: (X[:16], y[:16], X[16:], y[16:], bool(r)),
    )
    monkeypatch.setattr(
        confirmation,
        "run_step",
        lambda *a, seed=0, train_estimate=False: confirmation._step_worker(
            *a, draws=107, trees=3, seed=seed, train_estimate=train_estimate
        ),
    )
    name = "STC-Rank-BinaryF"
    for r in (0, 1, 29):
        compare.compare(".", tmp_path, "Tiny", r, rank=name)
        lines = (
            (tmp_path / name / "Predictions" / "Tiny" / f"testResample{r}.csv")
            .read_text()
            .splitlines()
        )
        assert int(lines[0].split(",")[3]) == r
        meta = json.loads(lines[1])
        assert meta["seed"] == r
        a, b, c, d = X[:16], y[:16], X[16:], y[16:]
        if r:
            a, b, c, d = compare.stratified_resample_data(a, b, c, d, random_state=r)
        prob, ref = compare.evaluate(
            name, a, b, c, seed=r, draws=107, trees=3, stc_steps=True
        )
        assert meta["proposal_sha256"] == ref["proposal_sha256"]
        assert meta["thresholds_sha256"] == ref["thresholds_sha256"]
        assert_array_equal([float(line.split(",")[0]) for line in lines[3:]], d)
        assert_array_equal(
            [float(line.split(",")[1]) for line in lines[3:]], prob.argmax(1)
        )
    for rank, r in ((name, 30), ("STC-Rank-IG", 1)):
        with pytest.raises(ValueError, match="Only STC-Rank"):
            compare.compare(".", tmp_path, "Tiny", r, rank=rank)
    folder = tmp_path / name / "Predictions" / "Tiny"
    test = folder / "testResample0.csv"
    original = test.read_bytes()
    with pytest.raises(ValueError, match="split zero"):
        compare.compare(".", tmp_path, "Tiny", 1, rank=name, binaryf_train=True)
    compare.compare(".", tmp_path, "Tiny", 0, rank=name, binaryf_train=True)
    assert test.read_bytes() == original
    train = (folder / "trainResample0.csv").read_text().splitlines()
    assert train[0].split(",")[2:4] == ["TRAIN", "0"]
    assert json.loads(train[1])["train_estimate"] == "RotationForest-OOB"
    assert train[2].split(",")[6] == "Custom"
    assert_array_equal([float(row.split(",")[0]) for row in train[3:]], y[:16])


def test_rank_replay():
    X = np.random.default_rng(11).normal(size=(18, 2, 32))
    y = np.arange(18) % 3
    hashes = set()
    for name, (measure, exclude) in RANKS.items():
        m = PoolingTransform(name, n_shapelet_samples=211, max_shapelets=60)
        features = m.fit_transform(X, y)
        assert_array_equal(features, m.transform(X))
        hashes.add(
            (
                m.proposal_sha256_,
                m.pool_stats_["candidate_cutoffs_sha256"],
                m.pool_stats_["calibration_sha256"],
            )
        )
        for j, s in enumerate(m.shapelets):
            if measure == "random":
                assert (
                    s[0]
                    == 1 - np.random.default_rng([0, 4]).random(211)[m.draw_ids_[j]]
                )
            else:
                args = (
                    y,
                    s[5],
                    m._class_counts,
                    m._klog,
                    QUALITY_MEASURES[measure],
                    s[4] if exclude else -1,
                )
                assert s[0] == max(
                    _shapelet_quality(-features[:, i], *args)
                    for i in (j, j + len(m.shapelets))
                )
    assert len(hashes) == 1
