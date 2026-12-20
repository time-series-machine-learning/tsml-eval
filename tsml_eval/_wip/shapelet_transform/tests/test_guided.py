"""Paired sampling, coverage and evidence checks for the C3 screen."""

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform._class_floor import ClassFloorTransform
from tsml_eval._wip.shapelet_transform._guided import Sampler, location, weights


@pytest.mark.parametrize("size,radius", [(11, 5), (39, 10), (102, 15)])
def test_equal_bin_weights_preserve_every_feasible_start(size, radius):
    """Ten equal weights preserve the uniform law even at the edges."""
    n = size - 2 * radius
    for start in range(n):
        assert location(size, radius, np.ones(10), (start + 0.5) / n) == start


@pytest.mark.parametrize(
    "policy,expected", [("CovHard", [0, 1, 0]), ("CovSoft", [0, 1, 1])]
)
def test_coverage_uses_dilated_taps(policy, expected):
    """Two starts visit opposite parities. Hard coverage then falls back."""
    count = len(expected)
    sampler = Sampler(policy, [22], 1, count)
    candidates = np.tile([0, 11, 0, 0], (count, 1))
    draws = np.full((count, 3), 0.45)
    draws[-1, 2] = 0.55
    if policy == "CovHard":
        draws[-1, 2] = 0.45
    sampler.propose(0, draws, candidates, np.arange(count), np.full(count, 2))
    np.testing.assert_array_equal(candidates[:, 2], expected)


def test_poor_regions_are_suppressed_without_eliminating_them():
    """One bad draw gives Beta(3,2), with probability 11/16 above half."""
    w = weights(np.array([0, 1, 1, 100]), np.array([0, 2, 1, 100]))
    np.testing.assert_allclose(w, [1, 1, 1 - 0.9 * 3 / 8, 0.1])


def test_paired_pilot_and_calibration():
    """Guidance changes positions and channels after a shared uniform pilot."""
    rng = np.random.default_rng(8)
    y = np.repeat([0, 1], [10, 6])
    X = rng.normal(size=(len(y), 3, 65))
    draws = 500
    pilot = draws // 5

    def fit(policy):
        model = ClassFloorTransform(
            policy=policy, n_shapelet_samples=draws, min_per_class=2, hilbert=True
        )
        model.fit_transform(X, y)
        return model.sampling_trace_

    control = fit("Uniform")
    guided = fit("SupBoth")
    for key in ("case", "stride", "normalised", "reference"):
        np.testing.assert_array_equal(guided[key], control[key])
    for key in ("channel", "start", "max_score", "ppv_score"):
        np.testing.assert_array_equal(guided[key][:pilot], control[key][:pilot])
        assert np.any(guided[key][pilot:] != control[key][pilot:])
    case, ref = guided["case"], guided["reference"]
    np.testing.assert_array_equal(y[case], y[ref])
    assert np.all(case != ref)
    assert np.all(guided["start"] + 10 * guided["stride"] < X.shape[-1])
