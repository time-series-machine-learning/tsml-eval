"""Regression tests for supervised dilation and the length controls."""

import json

import numpy as np
import pandas as pd
import pytest
from aeon.transformations.collection.shapelet_based import (
    RandomDilatedShapeletTransform,
)
from numpy.testing import assert_array_equal

from tsml_eval._wip.shapelet_transform import compare, dilation
from tsml_eval._wip.shapelet_transform.analyse_dilation import (
    contrasts,
    length_summary,
    profile,
)
from tsml_eval._wip.shapelet_transform._batch_shapelet_transform import _numba_threads
from tsml_eval._wip.shapelet_transform._quality_study import DILATION_ARMS
from tsml_eval._wip.shapelet_transform.supervised_screen import (
    dictionaries,
    ridge_predictions,
)


@pytest.mark.parametrize(
    "length, expected",
    [(15, [5, 7]), (23, [5, 11]), (46, [5, 11, 23]), (96, [5, 11, 23, 47])],
)
def test_points_and_span(length, expected):
    """Clip candidate point counts and keep every window within its source."""
    X = np.random.default_rng(7).normal(size=(24, 1, length))
    y = np.arange(24) % 3
    lengths = dilation.point_counts(length, True)
    assert_array_equal(lengths, expected)
    with _numba_threads(1):
        for allow in (True, False):
            pool = dilation.sample_pool(X, y, lengths, allow, 60, 0)
            assert np.isin(pool[2], expected).all()
            assert (pool[3] >= 1).all()
            assert (pool[1] + (pool[2] - 1) * pool[3] < length).all()
            if not allow:
                assert (pool[3] == 1).all()
            if allow and length == 96:
                assert (pool[3] > 1).any()


def test_pinned_extraction_and_trimmed_prediction():
    """A packed subset must equal slicing its triplets from the full feature bank."""
    X = np.random.default_rng(11).normal(size=(38, 1, 96))
    y = np.arange(30) % 3
    for mixed in (False, True):
        lengths = dilation.point_counts(96, mixed)
        model = RandomDilatedShapeletTransform(
            max_shapelets=100,
            shapelet_lengths=lengths if mixed else None,
            n_jobs=1,
            random_state=0,
        )
        model.fit(X[:30], y)
        with _numba_threads(1):
            pool = dilation.sample_pool(X[:30], y, lengths, True, 100, 0)
            for a, b in zip(pool, model.shapelets_, strict=True):
                assert_array_equal(a, b)
            ids = np.arange(1, len(pool[2]), 3)
            keep = tuple(a[ids] for a in pool)
            actual = dilation._transform(X[30:], keep)
        cols = (3 * ids[:, None] + np.arange(3)).ravel()
        assert_array_equal(actual, model.transform(X[30:])[:, cols])


def test_same_predictions_as_pilot_and_feature_controls(monkeypatch):
    X = np.random.default_rng(11).normal(size=(38, 1, 62))
    y = np.arange(30) % 3
    pilot = dict(dictionaries(X[:30], y, X[30:], 0, draws=80, dilated_width=15))
    fit = dilation._fit_arm
    seen = []

    def capture(train, labels, test):
        seen.append((train, test))
        return fit(train, labels, test)

    monkeypatch.setattr(dilation, "_fit_arm", capture)
    out = dilation.evaluate_dilation(
        DILATION_ARMS, X[:30], y, X[30:], draws=80, width=15
    )
    assert set(out) == set(DILATION_ARMS)
    for arm, ref in [
        ("MinIG-Dilated", "MinIG"),
        ("MinIG-Distance", "MinIG-distance"),
        ("Random-Dilated", "Random"),
    ]:
        a, b = pilot[ref]
        assert_array_equal(out[arm][0].argmax(1), ridge_predictions(a, y, b))
        assert out[arm][1]["width"] == a.shape[1]
    for i, cols in enumerate([[0, 1, 2], [0], [0, 1], [0, 2]]):
        for expected, actual in zip(pilot["MinIG"], seen[i], strict=True):
            ref = expected.reshape(len(expected), -1, 3)[:, :, cols]
            assert_array_equal(actual, ref.reshape(len(expected), -1))


def test_paired_runner(tmp_path, monkeypatch):
    """Publish eight outputs, restricted to the supplied split."""
    X = np.random.default_rng(32).normal(size=(30, 1, 48))
    y = np.arange(30) % 3
    monkeypatch.setattr(
        compare,
        "load_experiment_data",
        lambda *a: (X[:24], y[:24], X[24:], y[24:], False),
    )
    real = dilation.evaluate_dilation
    monkeypatch.setattr(
        dilation, "evaluate_dilation", lambda *a, **kw: real(*a, draws=51, width=9)
    )
    compare.compare(".", tmp_path, "Tiny", dilation=True)
    for name in DILATION_ARMS:
        path = tmp_path / name / "Predictions/Tiny/testResample0.csv"
        lines = path.read_text().splitlines()
        meta = json.loads(lines[1])
        assert len(lines) == 9
        assert sorted(meta["order"]) == sorted(DILATION_ARMS)
        assert meta["retained"] == sum(n for k, d, n in meta["retained_histogram"])
        assert meta["width"] == len(meta["features"]) * meta["retained"]
        assert meta["fit_s"] >= meta["fit_transform_s"] > 0
    with pytest.raises(ValueError, match="resample 0"):
        compare.compare(".", tmp_path, "Tiny", 1, dilation=True)


def test_profiles_and_fixed_point_screen():
    """Validate the actual span and the common panel for fixed point counts."""
    X = np.random.default_rng(42).normal(size=(18, 1, 96))
    y = np.arange(15) % 3
    with _numba_threads(1):
        single = dilation._evaluate_pool(
            "MinIG-Dilated", X[:15], y, X[15:], 50, 9, 0, fixed_points=23
        )
    assert list(single) == ["MinIG-Dilated"]
    assert single["MinIG-Dilated"][1]["point_counts"] == [23]
    row = dict(
        classifier="MinIG-Multi-Dilated",
        dataset="Tiny",
        seed=0,
        series_length=96,
        point_counts=[5, 11, 23, 47],
        allow_dilation=True,
        features=[0, 1, 2],
        ranking="MinIG",
        width=12,
        retained=4,
        template_budget=5,
        candidates=16,
        draws=20,
        candidate_histogram=[[k, 2, 4] for k in [5, 11, 23, 47]],
        retained_histogram=[[k, 2, 1] for k in [5, 11, 23, 47]],
    )
    spans = pd.DataFrame(profile(row))
    assert spans.span.tolist() == [9, 21, 45, 93]
    assert (length_summary(spans).retention_pct == 25).all()
    row["candidate_histogram"][-1][1] = 3
    row["retained_histogram"][-1][1] = 3
    with pytest.raises(ValueError, match="Invalid span"):
        profile(row)


def test_require_full_panel_for_significance():
    data = pd.DataFrame(
        [
            dict(dataset=i, classifier=name, accuracy=0.5, rdst_accuracy=0.5)
            for i in range(142)
            for name in DILATION_ARMS
        ]
    )
    part = data[data.dataset < 10]
    assert "p" not in contrasts(part)
    with pytest.raises(ValueError, match="142"):
        contrasts(part, complete=True)
    assert (contrasts(data, complete=True).p_holm == 1).all()
