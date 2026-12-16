"""Uniform source sampling with a fixed supervised dictionary budget."""

import json

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from tsml_eval._wip.shapelet_transform import compare, confirmation
from tsml_eval._wip.shapelet_transform._quality_study import CYCLIC_CASE, UNIFORM_CASE
from tsml_eval._wip.shapelet_transform.pooling import PoolingTransform, _PoolState


def test_uniform_sources():
    """Check alignment across batches, including singleton and unequal lengths."""
    rng = np.random.default_rng(12)
    y = np.array([0, 1, 1, 2, 2, 2, 2, 2])
    X = [rng.normal(size=(2, 41 + i)) for i in range(len(y))]
    draws, seed = 503, 17
    expected = np.random.default_rng([seed, 5]).integers(len(y), size=draws)
    state = _PoolState(UNIFORM_CASE, draws, seed)
    state.allocate(50, 0, y)
    assert_array_equal(state.sources, expected)
    assert_array_equal(y[state.refs], y[expected])
    assert_array_equal(state.refs == expected, expected == 0)
    model = PoolingTransform(UNIFORM_CASE, n_shapelet_samples=draws, random_state=seed)
    features = model.fit_transform(X, y)
    assert_array_equal(features, model.transform(X))
    assert model._max_shapelets == 1000
    assert len(model.shapelets) > 10 * len(y)
    assert model.pool_stats_["quality_measure"] == "binary_f"
    assert_array_equal([s[4] for s in model.shapelets], expected[model.draw_ids_])
    uniforms = np.random.RandomState(seed).random_sample((draws, 3))
    for shape, draw, dilation in zip(
        model.shapelets, model.draw_ids_, model.dilations_
    ):
        _, length, start, channel, case, label, *_ = shape
        assert label == y[case]
        assert channel == int(uniforms[draw, 0] * 2)
        valid = X[case].shape[1] - (length - 1) * dilation
        assert start == int(uniforms[draw, 2] * valid)


@pytest.mark.parametrize("n", [18, 100])
def test_sampling_controls(tmp_path, monkeypatch, n):
    """Only run an extra control when the old cap would bind."""
    X = np.random.default_rng(21).normal(size=(n + 6, 1, 32))
    y = np.arange(len(X)) % 2
    monkeypatch.setattr(
        compare, "load_experiment_data", lambda *a: (X[:n], y[:n], X[n:], y[n:], False)
    )
    monkeypatch.setattr(
        confirmation,
        "run_step",
        lambda *a, seed: confirmation._step_worker(*a, draws=311, trees=3, seed=seed),
    )
    compare.compare(".", tmp_path, "Tiny", 0, rank=UNIFORM_CASE)

    def path(name):
        return tmp_path / name / "Predictions" / "Tiny" / "testResample0.csv"

    info = json.loads(path(UNIFORM_CASE).read_text().splitlines()[1])
    assert info["source_sampling"] == "uniform"
    assert info["max_shapelets"] == 1000
    assert path(CYCLIC_CASE).exists() == (n < 100)
    if n < 100:
        control = json.loads(path(CYCLIC_CASE).read_text().splitlines()[1])
        ref = PoolingTransform(
            "STC-Rank-BinaryF", n_shapelet_samples=311, max_shapelets=1000
        )
        ref.fit_transform(X[:n], y[:n])
        assert control["proposal_sha256"] == ref.proposal_sha256_
        assert control["thresholds_sha256"] == ref.pool_stats_["thresholds_sha256"]
        assert control["source_sampling"] == "round_robin"
        assert info["proposal_sha256"] != control["proposal_sha256"]
        assert info["raw_candidates"] == control["raw_candidates"]
        assert info["dilated_candidates"] == control["dilated_candidates"]
