"""Tests for group F (diagnostic only) and the best-class credit floor arm."""

from itertools import combinations

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import compare
from tsml_eval._wip.shapelet_transform._class_floor import ClassFloorTransform
from tsml_eval._wip.shapelet_transform._quality_study import CREDIT_FLOOR, CREDIT_RANK
from tsml_eval._wip.shapelet_transform._shapelet_quality import (
    _best_class_f,
    _f_statistic,
    _group_f,
)


def _binary_f(values, in_group):
    a, b = values[in_group], values[~in_group]
    n = len(values)
    m = values.mean()
    between = len(a) * (a.mean() - m) ** 2 + len(b) * (b.mean() - m) ** 2
    within = ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()
    return between / (within / (n - 2))


def _brute(values, y, source, k):
    """Best group containing the source whose classes all respond at least as
    strongly on average as the weakest class in the group."""
    means = np.array([values[y == c].mean() for c in range(k)])
    best, mask = _binary_f(values, y == source), 1 << source
    others = [c for c in range(k) if c != source]
    for size in range(1, k - 1):
        for extra in combinations(others, size):
            group = (source, *extra)
            limit = means[list(group)].max()
            # Only groups that are prefixes in sorted class means.
            if any(means[c] < limit for c in range(k) if c not in group):
                continue
            score = _binary_f(values, np.isin(y, group))
            if score > best + 1e-9:
                best, mask = score, sum(1 << c for c in group)
    return best, mask


@pytest.mark.parametrize("seed", range(20))
def test_group_f_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(3, 7))
    y = np.repeat(np.arange(k), rng.integers(2, 6, size=k))
    values = rng.normal(size=len(y)) + rng.normal(size=k)[y]
    source = int(rng.integers(k))
    score, mask = _group_f(values, y, source, k)
    expected, expected_mask = _brute(values, y, source, k)
    assert score == pytest.approx(expected)
    assert mask == expected_mask
    assert mask >> source & 1
    assert score >= _f_statistic(values, y, source, k, True)


def test_group_f_credits_shared_pattern():
    # Classes 0 and 1 share a strong (small) response, class 2 does not.
    y = np.repeat([0, 1, 2], 5)
    values = np.array([0.0, 0.1, 0.2, 0.1, 0.0] * 2 + [5.0, 5.1, 4.9, 5.0, 5.2])
    score, mask = _group_f(values, y, 0, 3)
    assert mask == 0b011
    assert score > _f_statistic(values, y, 0, 3, True)
    # Binary problems reduce to Binary F with the source alone.
    b = y < 2
    assert _group_f(values[b], y[b], 0, 2) == (
        _f_statistic(values[b], y[b], 0, 2, True),
        1,
    )


@pytest.mark.parametrize("seed", range(10))
def test_best_class_f(seed):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(2, 7))
    y = np.repeat(np.arange(k), rng.integers(2, 6, size=k))
    values = rng.normal(size=len(y)) + rng.normal(size=k)[y]
    score, label = _best_class_f(values, y, k)
    scores = [_f_statistic(values, y, c, k, True) for c in range(k)]
    assert score == pytest.approx(max(scores))
    assert label == (0 if k == 2 else int(np.argmax(scores)))


def test_credit_floor_records_classes():
    X = np.random.default_rng(3).normal(size=(30, 1, 60))
    y = np.repeat([0, 1, 2], 10)
    # A pattern drawn from any class that marks class 2 is credited to class 2.
    X[20:, 0, 20:31] += 4 * np.sin(np.linspace(0, np.pi, 11))
    m = ClassFloorTransform(n_shapelet_samples=150, min_per_class=20, design=CREDIT_RANK)
    m.fit(X, y)
    s = m.pool_stats_
    assert s["quality_measure"] == "best_class_f"
    credited = np.array([t[5] for t in m.shapelets])
    assert s["credited_class"] == credited.tolist()
    assert s["retained_per_class"] == np.bincount(credited, minlength=3).tolist()
    assert all(c >= 20 or short > 0 for c, short in zip(
        s["retained_per_class"], s["shortfall_per_class"]
    ))
    assert s["source_per_class"] == np.bincount(m.source_classes_, minlength=3).tolist()
    assert s["credited_elsewhere"] == int(np.count_nonzero(credited != m.source_classes_))
    assert s["credited_elsewhere"] > 0
    np.testing.assert_allclose(m.fit(X, y).transform(X), m.transform(X))


def test_credit_floor_study():
    X = np.random.default_rng(7).normal(size=(30, 2, 40))
    _, s = compare.evaluate(
        CREDIT_FLOOR,
        X[:24],
        np.arange(24) % 3,
        X[24:],
        seed=0,
        draws=150,
        trees=2,
        stc_steps=True,
    )
    assert s["quality_measure"] == "best_class_f"
    assert sum(s["retained_per_class"]) == s["templates"]
    assert min(s["retained_per_class"]) >= 100 or sum(s["shortfall_per_class"])
