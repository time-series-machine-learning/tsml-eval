"""Regression tests for shapelet discovery, scoring and compiled batches."""

import pickle

import numpy as np
import pytest
from numba import get_num_threads
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import f_oneway
from sklearn.metrics import mutual_info_score, roc_auc_score

from tsml_eval._wip.shapelet_transform import (
    BatchShapeletTransform,
    FixedRandomShapeletTransform,
)
from tsml_eval._wip.shapelet_transform._fixed_shapelet_transform import (
    _is_self_similar,
    _online_shapelet_distance,
)
from tsml_eval._wip.shapelet_transform._shapelet_quality import (
    QUALITY_MEASURES,
    _shapelet_quality,
)

_TRANSFORMS = [FixedRandomShapeletTransform, BatchShapeletTransform]


@pytest.mark.parametrize("cls", _TRANSFORMS)
@pytest.mark.parametrize("constant", [True, False])
def test_uninformative_ties(cls, constant):
    """No distance threshold separates these labels, even for partial ties."""
    a = [0.0, 2.0, 0.0, 2.0]
    b = a if constant else a[::-1]
    X = np.array([a, a, b, b])[:, None, :]
    rst = cls(n_shapelet_samples=4, min_shapelet_length=4, random_state=0)
    Xt = rst.fit_transform(X, np.array([0, 1, 0, 1]))
    assert rst.shapelets == []
    assert Xt.shape == rst.transform(X).shape == (4, 0)


@pytest.mark.parametrize("cls", _TRANSFORMS)
def test_identical_series_with_unequal_classes(cls):
    """Source and duplicate series must tie even for non-integer values."""
    series = np.random.default_rng(123).normal(size=17)
    X = np.tile(series, (7, 1, 1))
    rst = cls(n_shapelet_samples=16, random_state=2)
    Xt = rst.fit_transform(X, np.array([1, 0, 0, 1, 0, 1, 1]))
    assert Xt.shape == (7, 0)


@pytest.mark.parametrize("cls", _TRANSFORMS)
def test_legal_split(cls):
    """A mixed tie group must contribute all its labels before scoring."""
    a = [0.0, 2.0, 0.0, 2.0]
    b = a[::-1]
    X = np.array([a, a, a, b, b])[:, None, :]
    rst = cls(n_shapelet_samples=1, min_shapelet_length=4, random_state=0)
    rst.fit(X, np.array([1, 0, 0, 1, 1]))
    assert rst.shapelets[0][0] == pytest.approx(0.419973094)


@pytest.mark.parametrize("cls", _TRANSFORMS)
def test_distinct_channels(cls):
    """The same template on different channels can give different features."""
    a = [0.0, 2.0, 0.0, 2.0]
    b = a[::-1]
    X = np.array([[a, b], [b, a], [a, b], [b, b], [b, b], [b, a]])
    # Leave room for every draw so this tests deduplication independently
    # of the class quota and the order of overlap removal.
    rst = cls(
        n_shapelet_samples=36, max_shapelets=36, min_shapelet_length=4, random_state=0
    )
    Xt = rst.fit_transform(X, np.arange(6) % 2)
    assert Xt.shape == (6, 4)
    assert {s[3] for s in rst.shapelets} == {0, 1}
    assert np.unique(Xt, axis=1).shape[1] == 4
    assert_allclose(Xt, rst.transform(X))


@pytest.mark.parametrize("cls", _TRANSFORMS)
def test_short_query(cls):
    """A short query is normalised when it takes the role of template."""
    X = np.array([np.arange(5.0), -np.arange(5.0)])[:, None, :]
    rst = cls(n_shapelet_samples=1, min_shapelet_length=5, random_state=0)
    rst.fit(X, np.array([0, 1]))
    queries = np.array([np.arange(3.0), np.arange(3.0) + 10])[:, None, :]
    assert_allclose(rst.transform(queries), np.zeros((2, 1)), atol=1e-12)


def test_high_offset_distance():
    """A large constant offset should not destroy small, representable changes."""
    series = np.random.default_rng(7).integers(-32, 32, size=100) * 2.0**-20
    window = series[60:80]
    template = (window - window.mean()) / window.std()
    order = np.argsort(-np.abs(template)).astype(np.int32)
    # Start away from the optimum to exercise the rolling moments.
    for position in (0, 80):
        distance = _online_shapelet_distance(
            series + 1e8, template, order, position, 20
        )
        assert distance == pytest.approx(0.0, abs=1e-12)


def test_adjacent_intervals():
    """Touching is allowed, sharing even one point is not."""
    left = (1.0, 3, 0, 0, 0, 0, -1)
    adjacent = (1.0, 3, 3, 0, 0, 0, -1)
    overlap = (1.0, 3, 2, 0, 0, 0, -1)
    assert not _is_self_similar(left, adjacent)
    assert not _is_self_similar(adjacent, left)
    assert _is_self_similar(left, overlap)


def test_sample_bounds():
    """Both ends of the length and position ranges should be reachable."""
    X = np.arange(10.0).reshape(2, 1, 5)
    rst = FixedRandomShapeletTransform(min_shapelet_length=3, max_shapelet_length=4)
    rst._set_fit_attributes(X, np.array([0, 1]))
    _, offsets = rst._pack_collection(X)
    rng = np.random.RandomState(0)
    draws = {rst._sample_shapelet(offsets, rng, 0)[1:3] for _ in range(100)}
    assert draws == {(3, 0), (3, 1), (3, 2), (4, 0), (4, 1)}


def test_heap_after_pruning():
    """Each merge must keep the top scores, even after filtering a previous heap."""
    X = np.random.default_rng(0).normal(size=(12, 1, 32))
    y = np.arange(12) % 2

    class CheckHeap(FixedRandomShapeletTransform):
        @staticmethod
        def _merge_shapelets(heap, batch, capacity, label):
            expected = [s[0] for s in heap]
            expected.extend(s[0] for s in batch if s[5] == label and s[0] > 0)
            FixedRandomShapeletTransform._merge_shapelets(heap, batch, capacity, label)
            assert sorted(s[0] for s in heap) == sorted(expected)[-capacity:]
            assert heap[0][0] == min(s[0] for s in heap)

    CheckHeap(
        n_shapelet_samples=180, max_shapelets=16, batch_size=12, random_state=8
    ).fit_transform(X, y)


@pytest.mark.parametrize("cls", _TRANSFORMS)
def test_contract_clips_last_batch(cls, capsys):
    """A finite cap is respected even inside a partial last batch."""
    X = np.random.default_rng(1).normal(size=(8, 1, 16))
    rst = cls(
        batch_size=10,
        time_limit_in_minutes=5,
        contract_max_n_shapelet_samples=13.0,
        verbose=1,
        random_state=42,
    )
    rst.fit(X, np.arange(8) % 2)
    assert "extracted=13" in capsys.readouterr().out


@pytest.mark.parametrize("cls", _TRANSFORMS)
def test_float32_cache_and_refit(cls):
    """Retained templates use the precision used for scoring and reset on refit."""
    X = np.random.default_rng(7).normal(size=(10, 1, 18)).astype(np.float32)
    y = np.arange(10) % 2
    rst = cls(n_shapelet_samples=24, batch_size=12, max_shapelets=6, random_state=0)
    cached = rst.fit_transform(X, y)
    assert cached.shape[1] > 0
    assert_allclose(cached, rst.transform(X), atol=1e-12, rtol=1e-12)
    for column, shapelet in enumerate(rst.shapelets):
        assert cached[shapelet[4], column] == 0.0
    rst.set_params(n_shapelet_samples=0)
    assert rst.fit_transform(X, y).shape == (10, 0)
    assert rst.transform(X).shape == (10, 0)


# Mutual information has its own reference in test_selection_arms.py.
@pytest.mark.parametrize(
    "measure", [m for m in QUALITY_MEASURES if m != "mutual_information"]
)
def test_quality_against_reference(measure):
    """Check the compiled scores against independent implementations with ties."""
    x = np.array([0.0, 0.0, 0.5, 1.0, 0.3, 0.5, 0.4, 0.7, 0.6])
    y = np.arange(len(x)) % 3
    klog = np.arange(len(x) + 1, dtype=float)
    klog[1:] *= np.log2(klog[1:])
    score = _shapelet_quality(x, y, 1, np.bincount(y), klog, QUALITY_MEASURES[measure])
    if measure == "information_gain":
        expected = max(mutual_info_score(y == 1, x <= t) for t in x) / np.log(2)
    elif measure == "auc":
        expected = abs(2 * roc_auc_score(y == 1, x) - 1)
    elif measure == "binary_f":
        expected = f_oneway(x[y == 1], x[y != 1]).statistic
    elif measure == "group_f":
        # Class means order 1, 0, 2: the source alone or together with class 0.
        expected = max(
            f_oneway(x[y == 1], x[y != 1]).statistic,
            f_oneway(x[y < 2], x[y == 2]).statistic,
        )
    elif measure == "best_class_f":
        expected = max(f_oneway(x[y == c], x[y != c]).statistic for c in range(3))
    else:
        expected = f_oneway(*(x[y == c] for c in range(3))).statistic
    assert score == pytest.approx(expected)


@pytest.mark.parametrize("measure", list(QUALITY_MEASURES))
def test_batch_threads_and_cache(measure):
    """Scheduling must not change winners or cached rows on ragged input."""
    rng = np.random.default_rng(3)
    X = [rng.normal(size=(2, 10 + i)) for i in range(12)]
    y = np.array(["cat", "dog", "fox"] * 4)
    params = dict(
        n_shapelet_samples=53,
        batch_size=9,
        max_shapelets=9,
        quality_measure=measure,
        random_state=1,
    )
    before = get_num_threads()
    serial = BatchShapeletTransform(**params)
    serial_cached = serial.fit_transform(X, y)
    parallel = BatchShapeletTransform(n_jobs=2, **params)
    cached = parallel.fit_transform(X, y)
    assert cached.shape[1] > 0
    assert [s[:7] for s in serial.shapelets] == [s[:7] for s in parallel.shapelets]
    assert_array_equal(cached, serial_cached)
    recomputed = parallel.transform(X)
    assert_array_equal(recomputed, serial.transform(X))
    assert_allclose(cached, recomputed, atol=1e-12, rtol=1e-12)
    uncached = BatchShapeletTransform(n_jobs=2, **params).fit(X, y)
    assert_array_equal(uncached.transform(X), recomputed)
    restored = pickle.loads(pickle.dumps(parallel))
    assert_array_equal(restored.transform(X[:1]), recomputed[:1])
    assert get_num_threads() == before


@pytest.mark.parametrize("params", [{"batch_size": 0}, {"quality_measure": "unknown"}])
def test_invalid_batch_parameters(params):
    """Invalid options fail before dispatch."""
    X = np.arange(12.0).reshape(2, 1, 6)
    with pytest.raises(ValueError, match=next(iter(params))):
        BatchShapeletTransform(**params).fit(X, np.arange(2))
