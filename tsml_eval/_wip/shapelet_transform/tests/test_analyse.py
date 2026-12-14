"""Tests for paired analysis of the STC results."""

import pandas as pd
import pytest
from numpy.testing import assert_allclose

from tsml_eval._wip.shapelet_transform.analyse import NAMES, summarise


def test_dataset_pairing_and_holm():
    """Check signed differences, ties, ratio direction and p-value ordering."""
    rows = [
        {
            "dataset": dataset,
            "classifier": name,
            "accuracy": 0.1 + dataset / 100 + (0.01 if name == "STC-Fixed" else 0),
            "transform_s": (dataset + 1) * cost,
            "total_s": (dataset + 1) * (cost + 2),
        }
        for dataset in range(10)
        for name, cost in zip(NAMES, [4, 2, 1])
    ]
    frame = pd.DataFrame(rows).sample(frac=1, random_state=42)
    table = summarise(frame)
    assert_allclose(table.delta_pp, [1, 0, -1])
    assert_allclose(table.low_pp, [1, 0, -1])
    assert_allclose(table.high_pp, [1, 0, -1])
    assert_allclose(table.transform_speedup, [2, 4, 2])
    assert_allclose(table.total_speedup, [1.5, 2, 4 / 3])
    assert_allclose(table.p_holm, [3 * 2 / 1024, 1, 3 * 2 / 1024])
    assert table.wins.tolist() == [10, 0, 0]
    assert table.ties.tolist() == [0, 10, 0]
    assert table.losses.tolist() == [0, 0, 10]
    with pytest.raises(ValueError, match="three results"):
        summarise(frame.iloc[1:])
