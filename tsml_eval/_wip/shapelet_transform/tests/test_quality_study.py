"""Check that each Phase 2 intervention changes only the intended scores."""

from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from tsml_eval._wip.shapelet_transform import BatchShapeletTransform, compare
from tsml_eval._wip.shapelet_transform import _batch_shapelet_transform as batch
from tsml_eval._wip.shapelet_transform._shapelet_quality import (
    QUALITY_MEASURES,
    _shapelet_quality,
)


@pytest.mark.parametrize("measure", QUALITY_MEASURES.values())
def test_exclude_source_scores(measure):
    """Removing one source is equivalent to scoring the actual smaller vector."""
    y = np.array([0, 1, 2, 1, 0, 1, 2, 0])
    x = np.array([0.2, 0.5, 1, 0, 0.3, 0, 0.7, 0.5])
    klog = np.arange(len(x) + 1, dtype=float)
    klog[1:] *= np.log2(klog[1:])
    keep = np.arange(len(y)) != 3
    ref = _shapelet_quality(x[keep], y[keep], 1, np.bincount(y[keep]), klog, measure)
    assert _shapelet_quality(x, y, 1, np.bincount(y), klog, measure, 3) == ref
    y[3] = 3
    assert _shapelet_quality(x, y, 3, np.bincount(y), klog, measure, 3) == 0


def test_same_draws_and_distances(monkeypatch):
    """Inspect the exact inputs to selection, including discarded candidates."""
    X = np.random.default_rng(2).normal(size=(20, 2, 32))
    y = np.arange(20) % 3
    kernel = batch._evaluate_batch
    seen = []

    def capture(*args):
        candidates, cache, slots, kept = args[11], args[13], args[14], args[15]
        active = slots[kept : kept + len(args[7])].copy()
        n = kernel(*args)
        seen.append((candidates[active], cache[active] if len(cache) else None))
        return n

    monkeypatch.setattr(batch, "_evaluate_batch", capture)
    ref = None
    for (measure, exclude), step in product(compare.SELECTORS.values(), (None, 6)):
        seen.clear()
        model = BatchShapeletTransform(
            random_state=7,
            quality_measure=measure,
            exclude_source=exclude,
            n_shapelet_samples=71,
            max_shapelets=12,
            batch_size=23,
            execution_batch_size=step,
            n_jobs=2,
        )
        train = model.fit_transform(X, y)
        assert_array_equal(train, model.transform(X))
        assert 0 < train.shape[1] <= 12
        if ref is None:
            ref = list(seen)
        for (coords, distances), (expected, values) in zip(seen, ref, strict=True):
            assert_array_equal(coords, expected)
            if measure != "random":
                assert_array_equal(distances, values)
        if measure == "random":
            assert_array_equal(model.set_params(n_jobs=1).fit(X, y).transform(X), train)


def test_quality_files(tmp_path, monkeypatch):
    """A paired job must produce six labelled prediction files."""
    X = np.random.default_rng(21).normal(size=(24, 1, 16))
    y = np.arange(24) % 3
    monkeypatch.setattr(
        compare, "load_experiment_data", lambda *a: (X, y, X[:6], y[:6], False)
    )
    real = compare.evaluate

    def small(*args, **kwargs):
        return real(*args, **{**kwargs, "trees": 2, "draws": 20})

    monkeypatch.setattr(compare, "evaluate", small)
    compare.compare(".", tmp_path, "Tiny", quality=True)
    from tsml_eval._wip.shapelet_transform.analyse import read_triplet

    rows = read_triplet(tmp_path, "Tiny", names=compare.SELECTORS)
    assert [r["classifier"] for r in rows] == list(compare.SELECTORS)
