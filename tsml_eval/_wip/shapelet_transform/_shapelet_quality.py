"""Compiled quality measures for candidate shapelet distance vectors."""

import numpy as np
from numba import njit

_INFORMATION_GAIN = 0
_F_STATISTIC = 1
_BINARY_F = 2
_AUC = 3
_GROUP_F = 4
_BEST_CLASS_F = 5
_MUTUAL_INFORMATION = 6
# Most equal-frequency bins in the mutual information measure.
MAX_BINS = 10

QUALITY_MEASURES = {
    "information_gain": _INFORMATION_GAIN,
    "f_statistic": _F_STATISTIC,
    "binary_f": _BINARY_F,
    "auc": _AUC,
    "group_f": _GROUP_F,
    "best_class_f": _BEST_CLASS_F,
    "mutual_information": _MUTUAL_INFORMATION,
}

# Measures for a continuous target, used by STRIDERRegressor. The first is the
# regression counterpart of Binary F: with a 0/1 target the two rank alike.
_SQUARED_CORRELATION = 7
_SPEARMAN = 8
_VARIANCE_SPLIT = 9
TARGET_MEASURES = {
    "squared_correlation": _SQUARED_CORRELATION,
    "spearman": _SPEARMAN,
    "variance_split": _VARIANCE_SPLIT,
}
# Fewest cases on each side of a variance split. A shapelet matches the case it came
# from best, so with fewer any shapelet from an outlying case would score well.
MIN_SIDE = 5

# Class masks are int64 bit sets. Wider problems keep the score but record -1.
MAX_MASK_CLASSES = 63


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
    if measure == _GROUP_F:
        return _group_f(values, y, source_class, len(counts))[0]
    if measure == _BEST_CLASS_F:
        return _best_class_f(values, y, len(counts))[0]
    if measure == _F_STATISTIC or measure == _BINARY_F:
        return _f_statistic(values, y, source_class, len(counts), measure == _BINARY_F)
    if measure == _MUTUAL_INFORMATION:
        return _mutual_information(values, y, source_class, positives, klog)
    return _binary_quality(values, y, source_class, positives, klog, measure == _AUC)


@njit(cache=True)
def _mutual_information(values, y, source_class, positives, klog):
    """Mutual information of source class versus rest with a binned feature.

    Up to min(MAX_BINS, floor(sqrt(n))) bins of about equal frequency, never
    splitting equal values. Information gain is the case of two bins at the best
    threshold; more bins also see a class in the middle of the range.
    """
    n = len(y)
    negatives = n - positives
    if positives == 0 or negatives == 0:
        return 0.0
    bins = max(2, min(MAX_BINS, int(np.sqrt(n))))
    order = np.argsort(values)
    within = 0.0
    informative = False
    target = 1
    first = pos = 0
    for i in range(n):
        pos += y[order[i]] == source_class
        stop = i + 1
        if stop < n:
            if values[order[stop]] == values[order[i]] or stop * bins < target * n:
                continue
        size = stop - first
        # Integer check, so roundoff cannot make a useless feature survive.
        informative = informative or pos * n != positives * size
        within += klog[size] - klog[pos] - klog[size - pos]
        target = stop * bins // n + 1
        first, pos = stop, 0
    if not informative:
        return 0.0
    return (klog[n] - klog[positives] - klog[negatives] - within) / n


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


@njit(cache=True)
def _group_f(values, y, source_class, n_classes):
    """Binary F for the best group of classes that shares the source's response.

    Values are oriented so that a strong match is small (the callers pass
    negated maxima and PPV). Sort classes by mean value. The group is the source
    class alone, or a prefix of the sorted classes that contains the source,
    i.e. the source plus every class that responds at least as strongly on
    average. For two groups the between-group sum of squares is maximised by a
    split that is contiguous in sorted class means (Fisher, 1958), so scanning
    prefixes covers the best partition with the source on the strong side.
    The result is never below the source-versus-rest Binary F.

    Returns the score and the group as a class bit mask, or -1 when there are
    more than MAX_MASK_CLASSES classes.
    """
    best = _f_statistic(values, y, source_class, n_classes, True)
    group = 1 << source_class if n_classes <= MAX_MASK_CLASSES else -1
    n = len(values)
    if n_classes < 3 or n <= 2:
        return best, group
    sizes = np.zeros(n_classes, dtype=np.int64)
    sums = np.zeros(n_classes)
    mean = values.mean()
    total = 0.0
    for i in range(n):
        v = values[i] - mean
        sizes[y[i]] += 1
        sums[y[i]] += v
        total += v * v
    for c in range(n_classes):
        if sizes[c] == 0:
            return best, group
    order = np.argsort(sums / sizes, kind="mergesort")
    rank = 0
    while order[rank] != source_class:
        rank += 1
    n1 = 0
    s1 = 0.0
    for j in range(n_classes - 1):
        n1 += sizes[order[j]]
        s1 += sums[order[j]]
        # Groups must contain the source and at least one other class.
        if j < rank or j == 0:
            continue
        n2 = n - n1
        between = s1 * s1 * n / (n1 * n2)
        within = total - between
        if within <= 1e-12 * total:
            score = np.inf if between > 0.0 else 0.0
        else:
            score = between / (within / (n - 2))
        if score > best:
            best = score
            if n_classes <= MAX_MASK_CLASSES:
                group = 0
                for k in range(j + 1):
                    group |= 1 << order[k]
    return best, group


@njit(cache=True)
def _best_class_f(values, y, n_classes):
    """Largest one-versus-rest Binary F over all classes, and that class.

    The candidate is credited to the class it separates best, whatever its
    source. Under the null the maximum of K one-versus-rest F statistics grows
    slowly with K (about 4 to 7 for 12 to 60 classes), unlike group F.
    Computed from class sums of centred values, O(n + K).
    """
    n = len(values)
    if n_classes < 2 or n <= 2:
        return 0.0, 0
    sizes = np.zeros(n_classes, dtype=np.int64)
    sums = np.zeros(n_classes)
    mean = values.mean()
    total = 0.0
    for i in range(n):
        v = values[i] - mean
        sizes[y[i]] += 1
        sums[y[i]] += v
        total += v * v
    best = 0.0
    label = 0
    # Binary problems give the same F for both classes. Keep the first.
    classes = 1 if n_classes == 2 else n_classes
    for c in range(classes):
        n1 = sizes[c]
        if n1 == 0 or n1 == n:
            continue
        between = sums[c] * sums[c] * n / (n1 * (n - n1))
        within = total - between
        if within <= 1e-12 * total:
            score = np.inf if between > 1e-12 * total else 0.0
        else:
            score = between / (within / (n - 2))
        if score > best:
            best = score
            label = c
    return best, label


def scoring_target(target, measure):
    """Centre a continuous target and scale it to unit norm, after ranking for Spearman.

    A constant target gives zeros, which score every feature zero.
    """
    target = np.asarray(target, dtype=np.float64)
    if measure == "spearman":
        target = _midranks(target)
    if len(target) == 0 or target.min() == target.max():
        return np.zeros_like(target)
    target = target - target.mean()
    return target / np.linalg.norm(target)


@njit(cache=True)
def _midranks(values):
    """Ranks from zero, with ties sharing their mean rank."""
    n = len(values)
    order = np.argsort(values)
    ranks = np.empty(n)
    start = 0
    while start < n:
        stop = start + 1
        while stop < n and values[order[stop]] == values[order[start]]:
            stop += 1
        for i in range(start, stop):
            ranks[order[i]] = 0.5 * (start + stop - 1)
        start = stop
    return ranks


@njit(cache=True)
def _target_quality(values, target, measure):
    """Score one feature against a target from scoring_target, from 0 to 1."""
    if measure == _VARIANCE_SPLIT:
        return _variance_split(values, target)
    if measure == _SPEARMAN:
        values = _midranks(values)
    return _squared_correlation(values, target)


@njit(cache=True)
def _squared_correlation(values, target):
    """Squared Pearson correlation, monotone in the F statistic of regression."""
    if values.min() == values.max():
        return 0.0
    mean = values.mean()
    cross, square = 0.0, 0.0
    for i in range(len(values)):
        v = values[i] - mean
        cross += v * target[i]
        square += v * v
    return min(1.0, cross * cross / square) if square > 0.0 else 0.0


@njit(cache=True)
def _variance_split(values, target):
    """Largest share of the target's variance removed by one threshold.

    The regression counterpart of information gain. Equal values are never split,
    and each side keeps at least MIN_SIDE cases.
    """
    n = len(values)
    order = np.argsort(values)
    best, left = 0.0, 0.0
    for i in range(n - MIN_SIDE):
        left += target[order[i]]
        size = i + 1
        if size < MIN_SIDE or values[order[i]] == values[order[i + 1]]:
            continue
        # The target sums to zero and its squares to one.
        best = max(best, left * left * n / (size * (n - size)))
    return min(1.0, best)
