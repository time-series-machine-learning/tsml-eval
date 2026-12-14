"""Tests for class-supervised ranking and matched-width analysis."""

import numpy as np
import pandas as pd
import pytest
from aeon.classification.shapelet_based import RDSTClassifier
from numpy.testing import assert_array_equal

from tsml_eval._wip.shapelet_transform import analyse_width
from tsml_eval._wip.shapelet_transform.supervised_screen import (
    dictionaries,
    feature_scores,
    ridge_predictions,
    select_groups,
)


def test_pilot_reference_and_validation_isolation():
    """Match pinned aeon and check that validation order leaves training unchanged."""
    X = np.random.default_rng(2).normal(size=(40, 1, 28))
    y = np.arange(30) % 3
    train, val = X[:30], X[30:]
    params = dict(seed=1, draws=60, dilated_width=12)
    first = dict(dictionaries(train, y, val, **params))
    second = dict(dictionaries(train, y, val[::-1].copy(), **params))
    ref = RDSTClassifier(max_shapelets=60, n_jobs=1, random_state=1).fit(train, y)
    a, b = first["RDST"]
    assert_array_equal(ridge_predictions(a, y, b), ref.predict(val))
    for name, (a, b) in first.items():
        assert_array_equal(a, second[name][0])
        assert_array_equal(b, second[name][1][::-1])
    for i in (0, 1):
        assert_array_equal(first["MinIG-distance"][i], first["MinIG"][i][:, ::3])
        assert first["MinIG"][i].shape == first["Random"][i].shape


def test_aligned_feature_scores_and_quotas():
    """Two classes with perfect signal in different columns of each triplet."""
    y = np.array([0, 0, 1, 1])
    sources = np.array([0, 0, 1, 1])
    features = np.zeros((4, 12))
    features[:, 0] = [0, 1, 2, 0]
    features[:, 4] = y
    features[:, 6] = features[:, 0]
    features[:, 11] = y
    scores = feature_scores(features, y, sources)
    assert scores.shape == (4, 3)
    assert scores[1, 1] == scores[3, 2] == 1
    assert 0 < scores[0, 0] == scores[2, 0] < 1
    choices = select_groups(scores, sources, 2, 10, 42)
    assert_array_equal(choices["MinIG"], [0, 2])
    assert_array_equal(choices["GroupIG"], [1, 3])
    for selected in choices.values():
        assert_array_equal(sources[selected], [0, 1])


def test_matched_analysis_rejects_wrong_quota(tmp_path, monkeypatch):
    """Matching needs the correct per-class counts even when totals agree."""
    monkeypatch.setattr(
        analyse_width, "_read_rdst", lambda *a: ({"accuracy": 0.75}, [0, 1])
    )
    values = dict(
        fixed_counts=[4, 3],
        batch_counts=[2, 6],
        draws=10000,
        trees=200,
        quality_measure="information_gain",
        shortfall=[2, 0],
        calibration_s=4,
        discovery_s=2,
        transform_s=3,
        test_transform_s=1,
        train_transform_s=2,
        aeon="a",
        tsml_eval="t",
        sklearn="s",
        selection_s=0,
    )
    full = dict(values, width=8, retained_counts=[2, 6], accuracy=0.5, total_s=8)
    matched = dict(values, width=5, retained_counts=[2, 3], accuracy=0.75, total_s=6)
    monkeypatch.setattr(analyse_width, "read_triplet", lambda *a, **kw: [full, matched])
    row = analyse_width.paired_row(tmp_path, "Small", tmp_path)
    stats = analyse_width.summarise_pairs(pd.DataFrame([row]), 142)
    assert stats["exact"] == 0
    assert stats["delta_pp"] == 25
    assert stats["ratio_total_s"] == 0.75
    assert stats["ratio_with_calibration"] == 1.25
    assert "p_two_sided" not in stats
    matched["retained_counts"] = [1, 4]
    with pytest.raises(ValueError, match="Inconsistent width"):
        analyse_width.paired_row(tmp_path, "Small", tmp_path)
