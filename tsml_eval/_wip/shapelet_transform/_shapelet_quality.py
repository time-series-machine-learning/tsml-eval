"""Compiled quality measures for candidate shapelet distance vectors."""

import numpy as np
from numba import njit

_INFORMATION_GAIN = 0
_F_STATISTIC = 1
_BINARY_F = 2
_AUC = 3

QUALITY_MEASURES = {
    "information_gain": _INFORMATION_GAIN,
    "f_statistic": _F_STATISTIC,
    "binary_f": _BINARY_F,
    "auc": _AUC,
}


@njit(cache=True)
def _shapelet_quality(values, y, source_class, counts, klog, measure, exclude=-1):
    """Score one feature without changing the case order of its cached values."""
    positives = counts[source_class]
    if exclude >= 0:
        if positives == 1:
            return 0.0
        positives -= 1
        keep = np.arange(len(y)) != exclude
        values = values[keep]
        y = y[keep]
    if measure == _F_STATISTIC or measure == _BINARY_F:
        return _f_statistic(values, y, source_class, len(counts), measure == _BINARY_F)
    return _binary_quality(values, y, source_class, positives, klog, measure == _AUC)


@njit(cache=True)
def _binary_quality(values, y, source_class, positives, klog, use_auc):
    """Scan equal-value groups for legal IG boundaries or midrank AUC."""
    n = len(y)
    negatives = n - positives
    if positives == 0 or negatives == 0:
        return 0.0

    order = np.argsort(values)
    initial = klog[n] - klog[positives] - klog[negatives]
    best = initial
    wins = 0.0
    pos = 0
    start = 0
    while start < n:
        stop = start + 1
        group_pos = int(y[order[start]] == source_class)
        while stop < n and values[order[stop]] == values[order[start]]:
            if y[order[stop]] == source_class:
                group_pos += 1
            stop += 1

        if use_auc:
            # Each positive beats preceding negatives and ties its group's negatives.
            wins += group_pos * (start - pos + 0.5 * (stop - start - group_pos))
        pos += group_pos
        # Equal class proportions give exactly zero gain. Check the integer
        # counts first so roundoff cannot make such a feature survive.
        if not use_auc and stop < n and pos * n != positives * stop:
            neg = stop - pos
            weighted = (
                klog[stop]
                + klog[n - stop]
                - klog[pos]
                - klog[neg]
                - klog[positives - pos]
                - klog[negatives - neg]
            )
            best = min(best, weighted)
        start = stop

    if use_auc:
        return abs(2.0 * wins / (positives * negatives) - 1.0)
    return (initial - best) / n


@njit(cache=True)
def _f_statistic(values, y, source_class, n_classes, binary):
    """One-way ANOVA using a running mean and within-group sum of squares."""
    groups = 2 if binary else n_classes
    n = len(values)
    if groups < 2 or n <= groups:
        return 0.0
    sizes = np.zeros(groups, dtype=np.int64)
    means = np.zeros(groups)
    within = 0.0
    for i in range(n):
        group = int(y[i] == source_class) if binary else y[i]
        sizes[group] += 1
        delta = values[i] - means[group]
        means[group] += delta / sizes[group]
        within += delta * (values[i] - means[group])

    mean = values.mean()
    between = 0.0
    for group in range(groups):
        if sizes[group] == 0:
            return 0.0
        between += sizes[group] * (means[group] - mean) ** 2
    if within == 0.0:
        # Identical group means carry no signal, even with zero residual variance.
        return 0.0 if means.min() == means.max() else np.inf
    return (between / (groups - 1)) / (within / (n - groups))
