"""SimpleRotationForest for a continuous target: the same rotations, variance trees."""

__all__ = ["SimpleRotationForestRegressor"]

from contextlib import nullcontext

import numpy as np
from aeon.utils.validation import check_n_jobs
from numba import njit
from sklearn.base import BaseEstimator, RegressorMixin
from threadpoolctl import threadpool_limits

from ._simple_rotation_forest import (
    BLOCK_CASES,
    FEATURE_THRESHOLD,
    RADIX_CASES,
    _as_float,
    _max_features,
    _radix_sort_pairs,
    _rotation,
    _seed,
    _sort_pairs,
    _sparse_rotation,
)
from ._threads import run, split

# A split must beat the best so far by more than rounding error. Two features often give
# a small node the same partition, and the first one tried then keeps it, whatever the
# scale of the target or the order its values were added in.
TIE = 1 + 1e-10


@njit(cache=True, nogil=True)
def _grow_rotated_mean(
    XT, inputs, weights, y, rows, max_features, min_samples_leaf, seed
):
    """_grow_rotated with squared error in place of Gini, and means in the leaves.

    Rotated feature f is the sum over a of weights[f, a] * XT[inputs[f, a]], computed
    only at the nodes that try it. The feature draws, ties and thresholds follow the
    classification tree.
    """
    np.random.seed(seed)
    n = rows.shape[0]
    p, width = inputs.shape
    max_nodes = 2 * n + 1
    feature = np.full(max_nodes, -1, np.int64)
    threshold = np.zeros(max_nodes)
    children = np.full((max_nodes, 2), -1, np.int64)
    means = np.zeros(max_nodes)
    idx = rows.copy()
    stack = np.empty((max_nodes, 3), np.int64)
    stack[0, 0], stack[0, 1], stack[0, 2] = 0, 0, n
    top, n_nodes = 1, 1
    feats = np.arange(p)
    vals = np.empty(n)
    targets = np.empty(n)
    size = n if n >= RADIX_CASES else 0
    scratch = (
        np.empty(size, np.uint64),
        np.empty(size, np.uint64),
        np.empty(size),
        np.empty(size),
    )
    while top > 0:
        top -= 1
        node, start, end = stack[top, 0], stack[top, 1], stack[top, 2]
        m = end - start
        smallest, largest = y[idx[start]], y[idx[start]]
        # Offsets from the first target keep a constant node's mean exact.
        first, total = y[idx[start]], 0.0
        for i in range(start, end):
            value = y[idx[i]]
            smallest = min(smallest, value)
            largest = max(largest, value)
            total += value - first
        mean = first + total / m
        means[node] = mean
        if m < 2 * min_samples_leaf or largest == smallest:
            continue
        best_score, best_f, best_t = -1.0, -1, 0.0
        visited, tried, i = 0, 0, 0
        while i < p and (visited < max_features or tried == 0):
            j = np.random.randint(i, p)
            f = feats[j]
            feats[j] = feats[i]
            feats[i] = f
            i += 1
            visited += 1
            for k in range(m):
                vals[k] = 0.0
            for a in range(width):
                w = weights[f, a]
                if w != 0.0:
                    x = XT[inputs[f, a]]
                    for k in range(m):
                        vals[k] += w * x[idx[start + k]]
            low, high = vals[0], vals[0]
            for k in range(m):
                low = min(low, vals[k])
                high = max(high, vals[k])
            if high <= low + FEATURE_THRESHOLD:
                continue
            tried += 1
            for k in range(m):
                targets[k] = y[idx[start + k]] - mean
            if m < RADIX_CASES:
                _sort_pairs(vals, targets, m)
            else:
                _radix_sort_pairs(vals, targets, m, low, high, *scratch)
            left = 0.0
            for k in range(m - 1):
                left += targets[k]
                v0, v1 = vals[k], vals[k + 1]
                n_left = k + 1
                if v1 <= v0 + FEATURE_THRESHOLD or n_left < min_samples_leaf:
                    continue
                if m - n_left < min_samples_leaf:
                    continue
                # The node's targets sum to zero, so maximising this minimises the
                # squared error left in the two children.
                score = left * left / (n_left * (m - n_left))
                if score > best_score * TIE:
                    best_score, best_f = score, f
                    best_t = 0.5 * (v0 + v1)
                    if best_t >= v1:
                        best_t = v0
        if best_f < 0:
            continue
        lo, hi = start, end - 1
        while lo <= hi:
            value = 0.0
            for a in range(width):
                value += weights[best_f, a] * XT[inputs[best_f, a], idx[lo]]
            if value <= best_t:
                lo += 1
            else:
                idx[lo], idx[hi] = idx[hi], idx[lo]
                hi -= 1
        if lo == start or lo == end:
            continue
        feature[node], threshold[node] = best_f, best_t
        children[node, 0], children[node, 1] = n_nodes, n_nodes + 1
        stack[top, 0], stack[top, 1], stack[top, 2] = n_nodes, start, lo
        stack[top + 1, 0], stack[top + 1, 1], stack[top + 1, 2] = n_nodes + 1, lo, end
        top += 2
        n_nodes += 2
    used = np.maximum(feature[:n_nodes], 0)
    return (
        feature[:n_nodes].copy(),
        inputs[used],
        weights[used],
        threshold[:n_nodes].copy(),
        children[:n_nodes].copy(),
        means[:n_nodes].copy(),
    )


@njit(cache=True, nogil=True)
def _add_rotated_mean(X, feature, inputs, weights, threshold, children, means, out):
    """Add each case's leaf mean to out."""
    for i in range(X.shape[0]):
        node = 0
        while feature[node] >= 0:
            value = 0.0
            for a in range(inputs.shape[1]):
                value += weights[node, a] * X[i, inputs[node, a]]
            node = children[node, 0 if value <= threshold[node] else 1]
        out[i] += means[node]


class SimpleRotationForestRegressor(RegressorMixin, BaseEstimator):
    """Rotation forest regressor with one case subsample per tree's rotation.

    The rotations are those of SimpleRotationForest with ``sampling="tree"``, which do
    not use the target. Float32 features are kept as float32.

    Parameters
    ----------
    n_estimators : int, default=200
        Number of trees.
    group_size : int, default=3
        Features per rotation group.
    sample_fraction : float, default=0.5
        Fraction of the cases used to estimate each rotation.
    max_features : "sqrt", int or float, default="sqrt"
        Features searched per node: sqrt of the count, a number, or a fraction.
    min_samples_leaf : int, default=1
        Minimum training cases in a leaf.
    random_state : int, RandomState instance or None, default=None
        Seed for rotations and trees.
    n_jobs : int, default=1
        Threads, or -1 for all. The forest and its predictions do not depend on it.
    """

    def __init__(
        self,
        n_estimators=200,
        group_size=3,
        sample_fraction=0.5,
        max_features="sqrt",
        min_samples_leaf=1,
        random_state=None,
        n_jobs=1,
    ):
        self.n_estimators = n_estimators
        self.group_size = group_size
        self.sample_fraction = sample_fraction
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        """Fit the forest on all training cases."""
        X = _as_float(X)
        y = np.asarray(y, dtype=np.float64)
        if X.ndim != 2 or not np.isfinite(X).all():
            raise ValueError("X must be a finite 2D array")
        if y.shape != (len(X),) or not np.isfinite(y).all():
            raise ValueError("Expected one finite target per case")
        if self.n_estimators < 1 or self.group_size < 1 or self.min_samples_leaf < 1:
            raise ValueError("Counts must be at least one")
        if not 0 < self.sample_fraction <= 1:
            raise ValueError("sample_fraction must be in (0, 1]")
        self.n_features_in_ = X.shape[1]
        low, high = X.min(axis=0), X.max(axis=0)
        self.keep_ = high > low
        self.min_ = low[self.keep_]
        self.range_ = (high - low)[self.keep_]
        self.mean_ = float(y[0] if y.min() == y.max() else y.mean())
        self.estimators_ = []
        if y.min() == y.max() or not self.keep_.any():
            return self
        rows = np.arange(len(y), dtype=np.int64)
        self.entropy_ = _seed(self.random_state)
        grow = self._grower(self._scale(X), y)

        def full(child):
            rotation_seq, tree_seq = child.spawn(2)
            return grow(rotation_seq, rows, int(tree_seq.generate_state(1)[0]))

        self.estimators_ = self._run(full, self.n_estimators)
        return self

    def _grower(self, XT, y):
        """Function to grow one tree from its rotation's seed, cases and own seed."""
        max_features = _max_features(self.max_features, len(XT))

        def grow(rotation_seq, rows, seed):
            rotation = _rotation(
                XT.T,
                np.random.default_rng(rotation_seq),
                self.group_size,
                self.sample_fraction,
            )
            inputs, weights = _sparse_rotation(rotation, len(XT), self.group_size)
            return _grow_rotated_mean(
                XT,
                inputs,
                weights,
                y,
                rows,
                max_features,
                self.min_samples_leaf,
                seed,
            )

        return grow

    def _run(self, function, stop, start=0):
        """Results of function for the seeds of trees start to stop."""
        children = np.random.SeedSequence(self.entropy_).spawn(self.n_estimators)
        jobs = check_n_jobs(self.n_jobs)
        with threadpool_limits(1, "blas") if jobs > 1 else nullcontext():
            return run(function, children[start:stop], jobs)

    def out_of_bag(self, X, y):
        """Predict the training cases from trees grown without them.

        As in SimpleRotationForest.fit_predict_proba, each tree's rotation gets a tree
        grown on a bootstrap sample, which predicts the cases left out. The rotation
        itself uses no targets. X and y must be those given to fit.
        """
        y = np.asarray(y, dtype=np.float64)
        n = len(y)
        if not self.estimators_:
            return np.full(n, self.mean_)
        XT = self._scale(_as_float(X))
        cases, grow = XT.T.copy(), self._grower(XT, y)
        total, count = np.zeros(n), np.zeros(n)

        def bag(child):
            rotation_seq, _, boot_seq = child.spawn(3)
            rng = np.random.default_rng(boot_seq)
            boot = rng.integers(0, n, n).astype(np.int64)
            left_out = np.setdiff1d(np.arange(n), boot)
            out = np.zeros(len(left_out))
            if len(left_out):
                seed = int(rng.integers(np.iinfo(np.uint32).max))
                _add_rotated_mean(cases[left_out], *grow(rotation_seq, boot, seed), out)
            return left_out, out

        # One wave of results at a time, added in tree order whatever n_jobs is.
        wave = 4 * check_n_jobs(self.n_jobs)
        for start in range(0, self.n_estimators, wave):
            for left_out, out in self._run(bag, start + wave, start):
                total[left_out] += out
                count[left_out] += 1
        # A case no bootstrap left out (vanishingly rare) gets the training mean.
        return np.where(count > 0, total / np.maximum(count, 1), self.mean_)

    def _scale(self, X):
        """Informative features on [0, 1], as (n_features, n_cases)."""
        XT = X.T[self.keep_]
        XT -= self.min_[:, None]
        XT /= self.range_[:, None]
        return XT

    def predict(self, X):
        """Mean of the trees' leaf means."""
        X = _as_float(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected 2D input with {self.n_features_in_} features")
        out = np.zeros(len(X))
        if not self.estimators_:
            return out + self.mean_
        jobs = check_n_jobs(self.n_jobs)

        def add(rows):
            part = slice(rows[0], rows[-1] + 1)
            cases = self._scale(X[part]).T.copy()
            for tree in self.estimators_:
                _add_rotated_mean(cases, *tree, out[part])

        everyone = np.arange(len(X))
        blocks = [
            rows
            for start in range(0, len(X), BLOCK_CASES)
            for rows in split(everyone[start : start + BLOCK_CASES], jobs)
        ]
        run(add, blocks, jobs)
        return out / len(self.estimators_)
