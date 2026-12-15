"""Invariant checks for alternative candidate proposals."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from tsml_eval._wip.shapelet_transform import dilation
from tsml_eval._wip.shapelet_transform._batch_shapelet_transform import _numba_threads
from tsml_eval._wip.shapelet_transform.sampling_screen import STRATEGIES


@pytest.mark.parametrize("policy", STRATEGIES)
def test_sampling_preserves_budget_and_sources(policy):
    X = np.random.default_rng(77).normal(size=(48, 1, 96))
    y = np.repeat([0, 1, 2], [26, 14, 8])
    lengths = dilation.point_counts(96, False)
    with _numba_threads(1):
        pools = [
            dilation.sample_pool(X, y, lengths, True, 60, 1, sampling=policy)
            for _ in range(2)
        ]
    for a, b in zip(*pools, strict=True):
        assert_array_equal(a, b)
    pool = pools[0]
    assert len(pool[2]) == 60
    assert (pool[1] + (pool[2] - 1) * pool[3] < 96).all()
    if policy == "class-balanced":
        assert_array_equal(np.bincount(pool[-1]), [20, 20, 20])
    if policy == "dyadic":
        assert set(pool[3]) <= {1, 2, 4, 8}
    if policy == "uniform":
        assert 9 in pool[3]
    for i in np.flatnonzero(~pool[5]):
        source_class = X[y == pool[-1][i], 0, :]
        window = pool[1][i] + pool[3][i] * np.arange(pool[2][i])
        assert (source_class[:, window] == pool[0][i, 0]).all(axis=1).any()
