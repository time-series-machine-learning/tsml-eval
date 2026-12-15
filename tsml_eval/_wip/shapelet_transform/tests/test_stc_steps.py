"""Dilation changes template spacing while preserving STC scoring and selection."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tsml_eval._wip.shapelet_transform import BatchShapeletTransform, compare, hali
from tsml_eval._wip.shapelet_transform._batch_shapelet_transform import (
    _dilate,
    _draw_candidates,
    _select,
)
from tsml_eval._wip.shapelet_transform._quality_study import STEP_ARMS
from tsml_eval._wip.shapelet_transform._shapelet_distance import _match


def _normalise(x):
    return (x - x.mean()) / x.std() if x.std() > 1e-8 else np.zeros_like(x)


@pytest.mark.parametrize("stride", [1, 2, 5, 13])
def test_every_start(stride):
    """Include unsampled phases, constants and the final valid start."""
    rng = np.random.default_rng(32)
    k = 5
    for extra in (0, 1, stride + 3):
        series = rng.normal(size=(k - 1) * stride + 1 + extra)
        template = _normalise(rng.normal(size=k))
        order = np.argsort(-np.abs(template)).astype(np.int32)
        for signal in (series, np.ones_like(series)):
            expected = min(
                np.mean(
                    (_normalise(signal[i : i + k * stride : stride]) - template) ** 2
                )
                for i in range(extra + 1)
            )
            for pos in (0, 1, len(signal) + 3):
                assert_allclose(_match(signal, template, order, pos, stride), expected)
        last = _normalise(series[extra::stride])
        assert _match(series, last, order, 0, stride) < 1e-20


def test_paired_coordinates():
    offsets = np.array([0, 300, 500])
    ids = np.arange(1000)
    draws = np.random.RandomState(0).random_sample((len(ids), 3))
    u = np.random.default_rng([0, 1]).random(len(ids))
    base = np.empty((len(ids), 4), dtype=np.int64)
    _draw_candidates(offsets, 2, draws, 0, 3, 150, base, ids)
    candidates = base.copy()
    strides = np.zeros(len(ids), dtype=np.int64)
    _dilate(offsets, 2, 100, np.column_stack((draws, u)), candidates, ids, strides)
    assert_array_equal(candidates[:, [0, 1, 3]], base[:, [0, 1, 3]])
    limit = np.maximum(1, 99 // (base[:, 1] - 1))
    assert_array_equal(strides, np.floor(2 ** (u * np.log2(limit))))
    starts = np.diff(offsets)[base[:, 0]] // 2 - (base[:, 1] - 1) * strides
    assert_array_equal(candidates[:, 2], np.floor(draws[:, 2] * starts))
    assert_array_equal(candidates[strides == 1], base[strides == 1])


def test_span_overlap():
    coords = np.array([[0, 3, 0, 0], [0, 3, 6, 0], [0, 3, 7, 0]])
    slots = np.arange(3)
    n = _select(
        coords,
        np.array([3.0, 2.0, 1.0]),
        slots,
        3,
        np.array([0]),
        1,
        3,
        True,
        np.array([3, 1, 1]),
    )
    assert_array_equal(slots[:n], [0, 2])


@pytest.mark.parametrize("fixed", [False, True])
def test_dilated_staging_and_training_cache(fixed):
    rng = np.random.default_rng(123)
    X = [rng.normal(size=(2, 60 + j)) for j in range(21)]
    y = np.arange(len(X)) % 3
    options = dict(
        n_shapelet_samples=250, batch_size=19, random_state=0, use_dilation=True
    )
    if fixed:
        options.update(min_shapelet_length=11, max_shapelet_length=11)
    reference = BatchShapeletTransform(**options)
    a = reference.fit_transform(X, y)
    assert_array_equal(a, reference.transform(X))
    assert 0 < reference.n_dilated_candidates_ < 250
    assert np.any(reference.dilations_ > 1)
    for j, (shape, stride) in enumerate(zip(reference.shapelets, reference.dilations_)):
        _, k, start, channel, case, _, _, values = shape
        if fixed:
            assert k == 11
        raw = X[case][channel, start : start + k * stride : stride]
        assert_allclose(values, _normalise(raw), atol=1e-12)
        assert a[case, j] < 1e-20
    staged = BatchShapeletTransform(**options, execution_batch_size=6, n_jobs=2)
    assert_array_equal(staged.fit_transform(X, y), a)
    assert_array_equal(staged.dilations_, reference.dilations_)
    assert_array_equal(staged.transform(X), a)
    with pytest.raises(ValueError, match="span"):
        reference.transform([X[0][:, :3]])


def test_no_feasible_dilation_is_exact_baseline():
    X = np.random.default_rng(4).normal(size=(30, 2, 24))
    y = np.arange(24) % 2
    args = X[:24], y, X[24:]
    options = dict(
        n_shapelet_samples=93,
        min_shapelet_length=11,
        max_shapelet_length=11,
        random_state=0,
    )
    a = BatchShapeletTransform(**options)
    b = BatchShapeletTransform(**options, use_dilation=True)
    assert_array_equal(a.fit_transform(*args[:2]), b.fit_transform(*args[:2]))
    assert_array_equal(a.transform(X), b.transform(X))
    assert b.n_dilated_candidates_ == 0
    params = dict(draws=93, trees=3)
    old, _ = compare.evaluate("STC-Batch", *args, **params)
    new, stats = compare.evaluate(STEP_ARMS[0], *args, **params, stc_steps=True)
    assert_array_equal(old, new)
    assert stats["dilated_candidates"] == stats["dilated_retained"] == 0


def test_steps_only_on_supplied_splits():
    with pytest.raises(ValueError, match="resample 0"):
        compare.compare(".", ".", "Tiny", 1, stc_steps=True)
    for panel in ("mv", "ucr"):
        e = SimpleNamespace(
            name=f"stc-steps-{panel}-r0",
            task="stc-comparison",
            resamples=(0,),
            extra_args=("--stc-steps",),
            n_jobs=1,
            estimators=[SimpleNamespace(name="STC")],
        )
        assert hali.paired_module(e) == compare.__name__
        e.resamples = (1,)
        with pytest.raises(ValueError, match="Unexpected"):
            hali.paired_module(e)


def test_step_files_and_pairs(tmp_path, monkeypatch):
    import pandas as pd

    from tsml_eval._wip.shapelet_transform import analyse, confirmation

    rng = np.random.default_rng(5)
    X = [rng.normal(size=(2, 7 + i)) for i in range(24)]
    y = np.arange(len(X)) % 2
    test = [x[:, :6] if i == 0 else x for i, x in enumerate(X[:4])]
    monkeypatch.setattr(
        compare, "load_experiment_data", lambda *a: (X, y, test, y[:4], False)
    )
    monkeypatch.setattr(
        confirmation,
        "run_step",
        lambda *a: confirmation._step_worker(*a, draws=51, trees=3),
    )
    compare.compare(".", tmp_path, "Tiny", stc_steps=True)
    rows = analyse.read_triplet(tmp_path, "Tiny", STEP_ARMS, expected_labels=y[:4])
    assert [r["step"] for r in rows] == [0, 1, 2]
    assert all(r["padded_test_cases"] == 1 and r["peak_rss_bytes"] > 0 for r in rows)
    result = analyse.summarise(pd.DataFrame(rows), stc_steps=True)
    assert list(result.reference) == list(STEP_ARMS[:2])
    assert list(result.candidate) == list(STEP_ARMS[1:])
