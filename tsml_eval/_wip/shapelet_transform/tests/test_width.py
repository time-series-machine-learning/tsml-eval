"""Checks for the training replay and the matched STC/RDST snapshot."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal

from tsml_eval._wip.shapelet_transform import (
    BatchShapeletTransform,
    FixedRandomShapeletTransform,
)
from tsml_eval._wip.shapelet_transform.analyse import NAMES
from tsml_eval._wip.shapelet_transform.compare import _write_prediction
from tsml_eval._wip.shapelet_transform.width_replay import (
    _greedy_ids,
    _heap_ids,
    replay_bank,
)
from tsml_eval._wip.shapelet_transform.width_report import (
    METHODS,
    METRICS,
    describe,
    matched_means,
    read_snapshot,
)


def test_overlap_chain_and_quota():
    """The middle window loses to the last after it has eliminated the first."""
    coords = np.array([[0, 4, i, 0] for i in (0, 3, 6)], dtype=np.int64)
    args = (coords, np.array([0.1, 0.2, 0.3]), np.array([0], dtype=np.int64), 1)
    assert _heap_ids(*args, 8, 3, False) == ([2], 0)
    assert _heap_ids(*args, 8, 3, True) == ([2, 0], 0)
    assert_array_equal(_greedy_ids(*args, 2, 3, cap_first=True), [2])
    assert_array_equal(_greedy_ids(*args, 2, 3), [2, 0])


def test_replay_agrees_with_estimators():
    """Include a partial last batch and check the actual selected feature order."""
    X = np.random.default_rng(71).normal(size=(21, 1, 18))
    y = np.arange(len(X)) % 3
    opts = dict(n_shapelet_samples=219, batch_size=31, random_state=5)
    fixed = FixedRandomShapeletTransform(**opts).fit_transform(X, y)
    batch = BatchShapeletTransform(**opts).fit_transform(X, y)
    f, _ = replay_bank(X, y, "fixed", draws=219, batch=31, seed=5)
    b, features = replay_bank(X, y, "batch", draws=219, batch=31, seed=5)
    assert f["heap"] == fixed.shape[1]
    assert b["greedy"] == batch.shape[1]
    assert_array_equal(features, batch)


def test_match_before_averaging():
    """Omit an incomplete dataset entirely when requiring two resamples."""
    rows = [
        dict(
            dataset=dataset,
            seed=seed,
            classifier=method,
            accuracy=0.5 + seed / 10,
            **dict.fromkeys(METRICS, 1 + dataset * (method == "STC-Batch")),
        )
        for method in METHODS
        for dataset in (1, 2, 3)
        for seed in (0, 1)
        if (dataset, seed, method) != (1, 1, "STC")
    ]
    frame = pd.DataFrame(rows)
    assert len(matched_means(frame, [0])) == 12
    means = matched_means(frame, [0, 1])
    assert len(means) == 8
    assert (means.accuracy == 0.55).all()
    table, pairs = describe(means)
    assert (table.n == 2).all()
    assert (pairs.ties == 2).all()
    assert pairs.iloc[2].ratio_width == 3.5
    assert pairs.iloc[2].rho == pytest.approx(1.0)
    assert pairs.loc[pairs.reference == "RDST", "ratio_total_s"].isna().all()
    with pytest.raises(ValueError, match="No complete datasets"):
        matched_means(frame, [0, 1, 2])


def test_rdst_pairing(tmp_path):
    """Check test labels against Universe, even when the STC trio agrees."""
    root = tmp_path / "UCR-r1-29" / "ShapeletBased"
    data = dict(
        host="h",
        job=4,
        classes=[0, 1],
        order=list(NAMES),
        aeon="276368489",
        tsml_eval="v",
        numpy="n",
        numba="b",
        sklearn="s",
        seed=1,
        draws=10000,
        trees=200,
        width=100,
        fit_s=2,
        predict_s=1,
        fit_transform_s=1,
        transform_s=0.25,
    )
    for method in NAMES:
        _write_prediction(root, method, "Tiny", np.array([0, 1]), np.eye(2), data)
    folder = tmp_path / "Tiny"
    folder.mkdir()
    path = folder / "testResample1.csv"
    header = (
        "Tiny,RDST (RDSTClassifier),TEST,1,MILLISECONDS,\n"
        "{'random_state': 1, 'max_shapelets': 10000, 'n_jobs': 1}\n"
        "1,300,250,-1,-1,2,,-1,-1\n"
    )
    path.write_text(header + "0,0,,1,0\n1,1,,0,1\n")
    frame = read_snapshot(tmp_path, tmp_path, ["Tiny"], seeds=[1])
    assert frame.loc[frame.classifier == "RDST", "total_s"].item() == 0.55
    assert frame.loc[frame.classifier == "STC", "forest_s"].item() == 1.75
    path.write_text(header + "1,1,,0,1\n0,0,,1,0\n")
    with pytest.raises(ValueError, match="Unpaired test labels"):
        read_snapshot(tmp_path, tmp_path, ["Tiny"], seeds=[1])
