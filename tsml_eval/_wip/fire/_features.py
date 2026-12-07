"""Random intervals and the interval feature pool for FIRE.

The starting pool is the nine statistics r-STSF and PULSAR use: mean, standard
deviation, slope, median, interquartile range, minimum, maximum, number of mean
crossings and proportion of values above the mean. The same pool is applied to every
representation for now, so a first comparison of representations is not confounded
with features; per-representation pools come later.
"""

__maintainer__ = ["TonyBagnall"]
__all__ = ["FEATURE_NAMES", "random_intervals", "interval_features"]

import numpy as np
from numba import njit

FEATURE_NAMES = (
    "mean",
    "std",
    "slope",
    "median",
    "iqr",
    "min",
    "max",
    "mean_crossings",
    "prop_above_mean",
)
N_FEATURES = len(FEATURE_NAMES)


def random_intervals(
    n_intervals, n_channels, length, rng, min_length=3, max_prop=0.5
):
    """Draw random contiguous intervals as rows of (channel, start, end).

    Lengths are uniform on [min_length, max(min_length, max_prop * length)], starts
    uniform over the valid positions, and each interval gets a channel drawn
    uniformly, as DrCIF does. Series shorter than ``min_length`` get the whole series.
    """
    if length <= min_length:
        lengths = np.full(n_intervals, length)
    else:
        upper = max(min_length, int(max_prop * length))
        lengths = rng.integers(min_length, upper + 1, size=n_intervals)
    starts = rng.integers(0, length - lengths + 1)
    channels = rng.integers(0, n_channels, size=n_intervals)
    return np.column_stack((channels, starts, starts + lengths)).astype(np.int64)


@njit(cache=True)
def _stats(x, out, offset):
    n = x.shape[0]
    mean = 0.0
    for v in x:
        mean += v
    mean /= n
    var = 0.0
    above = 0
    for v in x:
        var += (v - mean) ** 2
        if v > mean:
            above += 1
    std = np.sqrt(var / n)
    # least squares slope against 0..n-1
    tbar = (n - 1) / 2.0
    num = 0.0
    den = 0.0
    for t in range(n):
        num += (t - tbar) * (x[t] - mean)
        den += (t - tbar) ** 2
    slope = num / den if den > 0 else 0.0
    s = np.sort(x)
    crossings = 0
    for t in range(1, n):
        if (x[t - 1] - mean) * (x[t] - mean) < 0:
            crossings += 1
    out[offset] = mean
    out[offset + 1] = std
    out[offset + 2] = slope
    out[offset + 3] = np.percentile(s, 50)
    out[offset + 4] = np.percentile(s, 75) - np.percentile(s, 25)
    out[offset + 5] = s[0]
    out[offset + 6] = s[n - 1]
    out[offset + 7] = crossings
    out[offset + 8] = above / n


@njit(cache=True)
def interval_features(X, intervals):
    """Feature matrix (n_cases, n_intervals * 9) for 3D X and (channel, start, end) rows."""
    n = X.shape[0]
    k = intervals.shape[0]
    out = np.empty((n, k * N_FEATURES))
    for i in range(n):
        row = out[i]
        for j in range(k):
            ch, a, b = intervals[j, 0], intervals[j, 1], intervals[j, 2]
            _stats(X[i, ch, a:b], row, j * N_FEATURES)
    return out
