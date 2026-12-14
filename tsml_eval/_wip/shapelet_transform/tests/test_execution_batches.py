"""Verify that distance execution batches do not affect the statistical model."""

import pickle

import numpy as np
import pytest
from numba import get_num_threads
from numpy.testing import assert_array_equal

from tsml_eval._wip.shapelet_transform import BatchShapeletTransform
from tsml_eval._wip.shapelet_transform import _batch_shapelet_transform as batch
from tsml_eval._wip.shapelet_transform._quality_study import SELECTORS
from tsml_eval._wip.shapelet_transform._shapelet_distance import _batch_distances


def test_standalone_distances():
    """Match rising and falling templates with no estimator or training labels."""
    # Rising, falling, flat and a series whose only rise is at the final start.
    series = np.array([1.0, 2.0, 2.0, 1.0, 3.0, 3.0, 3.0, 2.0, 3.0])
    out = np.full((4, 4), -1.0)
    _batch_distances(
        series,
        np.array([0, 2, 4, 6, 9]),
        1,
        np.zeros(2, dtype=np.int32),
        np.zeros(2, dtype=np.int32),
        np.array([-1.0, 1.0, 1.0, -1.0]),
        np.array([0, 1, 0, 1], dtype=np.int32),
        np.array([0, 2, 4]),
        out[:, 1:3],
    )
    assert_array_equal(out[:, 1:3], [[0.0, 4.0], [4.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    assert_array_equal(out[:, [0, 3]], -1.0)


@pytest.mark.parametrize("step", [1, 4, 11, 50])
@pytest.mark.parametrize("measure,exclude", SELECTORS.values())
def test_execution_parity(step, measure, exclude):
    """Change worker count, cache use and execution size on the same draws."""
    rng = np.random.default_rng(29)
    X = [rng.normal(size=(2, 9 + i)).astype(np.float32) for i in range(15)]
    X[0][:] = 7
    X[3] = X[2].copy()
    y = np.array(["a", "b", "c"] * 5)
    queries = [rng.normal(size=(2, n)) for n in (3, 18, 30)]
    params = dict(
        n_shapelet_samples=49,
        max_shapelets=12,
        min_shapelet_length=4,
        max_shapelet_length=15,
        batch_size=11,
        random_state=23,
        quality_measure=measure,
        exclude_source=exclude,
    )
    reference = BatchShapeletTransform(**params)
    expected = reference.fit_transform(X, y)
    predicted = reference.transform(queries)
    assert expected.shape[1] > 0

    model = BatchShapeletTransform(execution_batch_size=step, n_jobs=2, **params)
    assert_array_equal(model.fit_transform(X, y), expected)
    assert_array_equal(model.transform(X), expected)
    assert_array_equal(model.transform(queries), predicted)
    assert_array_equal(pickle.loads(pickle.dumps(model)).transform(queries), predicted)
    model.fit(X, y)
    assert model.n_shapelet_samples_ == 49
    assert_array_equal(model.transform(X), expected)
    for got, want in zip(model.shapelets, reference.shapelets, strict=True):
        assert got[:7] == want[:7]
        assert_array_equal(got[7], want[7])


def test_distance_dispatch(monkeypatch):
    """Exercise the label-free distance boundary and count selection calls."""
    X = np.random.default_rng(2).normal(size=(18, 1, 30))
    y = np.arange(18) % 3
    match = batch._batch_distances
    select = batch._select
    calls = []

    def measure_block(values, offsets, channels, pos, dims, bank, order, bounds, out):
        calls.append(out.shape)
        match(values, offsets, channels, pos, dims, bank, order, bounds, out)

    def select_once(*args):
        calls.append("select")
        return select(*args)

    monkeypatch.setattr(batch, "_batch_distances", measure_block)
    monkeypatch.setattr(batch, "_select", select_once)
    model = BatchShapeletTransform(
        time_limit_in_minutes=5,
        contract_max_n_shapelet_samples=25,
        batch_size=11,
        execution_batch_size=4,
        random_state=1,
    )
    train = model.fit_transform(X, y)
    assert calls == [(18, 4), (18, 4), (18, 3), "select"] * 2 + [(18, 3), "select"]
    calls.clear()
    assert_array_equal(model.transform(X[:3]), train[:3])
    assert calls == [
        (3, min(4, train.shape[1] - i)) for i in range(0, train.shape[1], 4)
    ]


def test_empty_result_and_thread_restoration(monkeypatch):
    """A failed execution block or an empty selection must restore thread state."""
    X = np.zeros((8, 1, 12))
    y = np.arange(8) % 2
    model = BatchShapeletTransform(n_shapelet_samples=13, execution_batch_size=3)
    assert model.fit_transform(X, y).shape == (8, 0)
    assert model.transform(X).shape == (8, 0)
    before = get_num_threads()

    def fail(*args):
        raise RuntimeError("distance failure")

    monkeypatch.setattr(batch, "_batch_distances", fail)
    with pytest.raises(RuntimeError, match="distance failure"):
        model.fit(X, y)
    assert get_num_threads() == before


@pytest.mark.parametrize("size", [0, -1, 1.5, True, "auto"])
def test_invalid_execution_batch_size(size):
    """Reject invalid sizes before entering any kernels."""
    with pytest.raises(ValueError, match="execution_batch_size"):
        BatchShapeletTransform(execution_batch_size=size).fit(
            np.ones((4, 1, 8)), np.arange(4) % 2
        )
