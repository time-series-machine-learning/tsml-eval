"""Native multi-channel dilation for fixed and ragged series."""

import numpy as np
import pytest
from aeon.classification.shapelet_based import RDSTClassifier
from numpy.testing import assert_array_equal
from threadpoolctl import threadpool_limits

from tsml_eval._wip.shapelet_transform import compare, confirmation
from tsml_eval._wip.shapelet_transform._batch_shapelet_transform import _numba_threads


@pytest.mark.parametrize("ragged", [False, True])
def test_multiverse_reference(ragged):
    rng = np.random.default_rng(82)
    X = rng.normal(size=(32, 3, 72))
    if ragged:
        X = [case[:, : 51 + i % 7].copy() for i, case in enumerate(X)]
    train, test, y = X[:24], X[24:], np.arange(24) % 3
    with threadpool_limits(limits=1), _numba_threads(1):
        ref = RDSTClassifier(max_shapelets=90, random_state=0, n_jobs=1).fit(train, y)
        train_cases, test_cases, padded = confirmation._prepare_cases(train, test)
        assert padded == 0
        for name in compare.CONFIRM_ARMS:
            out, meta = confirmation._evaluate(
                name, train_cases, y, test_cases, 0, 90, 18
            )
            assert meta["n_channels"] == 3
            assert meta["series_length"] == (51 if ragged else 72)
            if name == "RDST":
                assert_array_equal(out, ref.predict_proba(test))
            else:
                assert meta["retained"] <= 18
                assert meta["width"] == len(meta["features"]) * meta["retained"]


def test_short_cases():
    train = [np.ones((2, 12)), np.ones((2, 19))]
    short = np.arange(16).reshape(2, 8)
    long = np.ones((2, 24))
    X, test, n = confirmation._prepare_cases(train, [short, long])
    assert n == 1
    assert_array_equal(X[1], train[1])
    assert_array_equal(test[0][:, :8], short)
    assert_array_equal(test[0][:, 8:], np.repeat(short[:, -1:], 4, axis=1))
    assert_array_equal(test[1], long)
    with pytest.raises(ValueError, match="channel"):
        confirmation._prepare_cases(train, [np.ones((3, 20))])
    with pytest.raises(ValueError, match="resample 0"):
        compare.compare(".", ".", "Tiny", 1, multiverse=True)
