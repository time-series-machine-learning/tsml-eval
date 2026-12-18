"""A simplified rotation forest with a lightweight numba decision tree.

Each tree has one rotation: the features, min-max scaled as in aeon's
RotationForestClassifier, are split at random into groups of ``group_size``,
and each group is rotated onto its principal axes, estimated from a random
subsample of the cases. By default there are no class subsets, unlike
Rotation Forest, and every group in a tree uses the same subsample. Each tree
is then grown in full on all training cases, Gini on ``max_features`` features
per node, so the fitted forest does not depend on whether a train estimate is
asked for.

``fit_predict_proba`` also grows, for each tree's rotation, a tree on a
bootstrap sample, scores the cases it did not see and discards it. The
out-of-bag probabilities only estimate performance; the model used for
prediction is the full fit, as in aeon's RotationForestClassifier. As there,
the rotation is shared, so an out-of-bag case may have helped estimate it,
without its label.
"""

__all__ = ["GiniTree", "SimpleRotationForest"]

from numbers import Integral, Real

import numpy as np
from numba import njit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import check_random_state

# scikit-learn's tree treats feature values this close as equal.
FEATURE_THRESHOLD = 1e-7


@njit(cache=True, nogil=True)
def _grow(XT, y, rows, n_classes, max_features, min_samples_leaf, seed):
    """Grow one Gini tree; rows index the training cases and may repeat.

    XT holds the features as (n_features, n_cases). Returns per node the split
    feature (-1 for a leaf), threshold, child ids and class counts. As in
    scikit-learn, a node takes its best split even when the gain is zero; every
    feature drawn counts towards max_features, constant at the node or not,
    but drawing goes on until one is not constant; values within
    FEATURE_THRESHOLD count as equal; and the threshold is the midpoint of the
    two values it separates.
    """
    np.random.seed(seed)
    n = rows.shape[0]
    p = XT.shape[0]
    max_nodes = 2 * n + 1
    feature = np.full(max_nodes, -1, np.int64)
    threshold = np.zeros(max_nodes)
    children = np.full((max_nodes, 2), -1, np.int64)
    counts = np.zeros((max_nodes, n_classes))
    idx = rows.copy()
    stack = np.empty((max_nodes, 3), np.int64)
    stack[0, 0], stack[0, 1], stack[0, 2] = 0, 0, n
    top, n_nodes = 1, 1
    feats = np.arange(p)
    vals = np.empty(n)
    labels = np.empty(n, np.int64)
    left = np.empty(n_classes)
    right = np.empty(n_classes)
    while top > 0:
        top -= 1
        node, start, end = stack[top, 0], stack[top, 1], stack[top, 2]
        m = end - start
        for i in range(start, end):
            counts[node, y[idx[i]]] += 1
        total_sq = 0.0
        largest = 0.0
        for c in range(n_classes):
            total_sq += counts[node, c] * counts[node, c]
            largest = max(largest, counts[node, c])
        if m < 2 * min_samples_leaf or largest == m:
            continue
        for k in range(m):
            labels[k] = y[idx[start + k]]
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
                vals[k] = XT[f, idx[start + k]]
            order = np.argsort(vals[:m])
            if vals[order[m - 1]] <= vals[order[0]] + FEATURE_THRESHOLD:
                continue
            tried += 1
            for c in range(n_classes):
                left[c] = 0.0
                right[c] = counts[node, c]
            left_sq, right_sq = 0.0, total_sq
            for k in range(m - 1):
                c = labels[order[k]]
                left_sq += 2.0 * left[c] + 1.0
                left[c] += 1.0
                right_sq -= 2.0 * right[c] - 1.0
                right[c] -= 1.0
                v0, v1 = vals[order[k]], vals[order[k + 1]]
                n_left = k + 1
                if v1 <= v0 + FEATURE_THRESHOLD or n_left < min_samples_leaf:
                    continue
                if m - n_left < min_samples_leaf:
                    continue
                # Maximising this minimises the weighted Gini impurity.
                score = left_sq / n_left + right_sq / (m - n_left)
                if score > best_score:
                    best_score, best_f = score, f
                    best_t = 0.5 * (v0 + v1)
                    if best_t >= v1:
                        best_t = v0
        if best_f < 0:
            continue
        lo, hi = start, end - 1
        while lo <= hi:
            if XT[best_f, idx[lo]] <= best_t:
                lo += 1
            else:
                idx[lo], idx[hi] = idx[hi], idx[lo]
                hi -= 1
        feature[node], threshold[node] = best_f, best_t
        children[node, 0], children[node, 1] = n_nodes, n_nodes + 1
        stack[top, 0], stack[top, 1], stack[top, 2] = n_nodes, start, lo
        stack[top + 1, 0], stack[top + 1, 1], stack[top + 1, 2] = n_nodes + 1, lo, end
        top += 2
        n_nodes += 2
    return (
        feature[:n_nodes].copy(),
        threshold[:n_nodes].copy(),
        children[:n_nodes].copy(),
        counts[:n_nodes].copy(),
    )


@njit(cache=True, nogil=True)
def _add_proba(X, feature, threshold, children, counts, out):
    """Add each case's leaf class distribution to out."""
    for i in range(X.shape[0]):
        node = 0
        while feature[node] >= 0:
            if X[i, feature[node]] <= threshold[node]:
                node = children[node, 0]
            else:
                node = children[node, 1]
        total = 0.0
        for c in range(counts.shape[1]):
            total += counts[node, c]
        for c in range(counts.shape[1]):
            out[i, c] += counts[node, c] / total


def _rotation(X, rng, group_size, sample_fraction, sampling="tree", codes=None):
    """Random feature groups and their principal axes.

    sampling "tree" estimates every group's axes from one case subsample;
    "group" draws a subsample per group; "class" first keeps, per group, the
    cases of a random non-empty subset of the classes, as aeon's Rotation
    Forest does, then subsamples those. "tree-class" draws one subsample per
    tree, and each group keeps its cases from a random class subset.
    """
    if sampling in ("group", "class"):
        return _group_rotation(X, rng, group_size, sample_fraction, sampling, codes)
    n, p = X.shape
    size = min(n, max(2, int(sample_fraction * n)))
    chosen = rng.choice(n, size=size, replace=False)
    sample = X[chosen]
    perm = rng.permutation(p)
    n_groups = p // group_size
    groups = perm[: n_groups * group_size].reshape(n_groups, group_size)
    rest = perm[n_groups * group_size :]
    if sampling == "tree-class":
        axes, rest_axes = _class_subset_axes(sample, codes[chosen], rng, groups, rest)
        return groups, axes, rest, rest_axes
    axes = np.empty((n_groups, group_size, group_size))
    if n_groups:
        block = sample[:, groups].transpose(1, 0, 2)
        block = block - block.mean(axis=1, keepdims=True)
        axes = np.linalg.eigh(block.transpose(0, 2, 1) @ block)[1]
    rest_axes = np.empty((0, 0))
    if rest.size:
        block = sample[:, rest] - sample[:, rest].mean(axis=0)
        rest_axes = np.linalg.eigh(block.T @ block)[1]
    return groups, axes, rest, rest_axes


@njit(cache=True, nogil=True)
def _subset_cov(X, groups, codes, use):
    """Scatter matrix per group over the cases of the classes it uses.

    X is (n_cases, n_features), groups (n_groups, size) feature ids and use
    (n_groups, n_classes); every group must use at least one case.
    """
    g, s = groups.shape
    count = np.zeros(g)
    total = np.zeros((g, s))
    cross = np.zeros((g, s, s))
    for i in range(X.shape[0]):
        c = codes[i]
        for r in range(g):
            if use[r, c]:
                count[r] += 1.0
                for a in range(s):
                    xa = X[i, groups[r, a]]
                    total[r, a] += xa
                    for b in range(a, s):
                        cross[r, a, b] += xa * X[i, groups[r, b]]
    for r in range(g):
        for a in range(s):
            for b in range(a, s):
                v = cross[r, a, b] - total[r, a] * total[r, b] / count[r]
                cross[r, a, b] = v
                cross[r, b, a] = v
    return cross


def _class_subset_axes(sample, codes, rng, groups, rest):
    """Axes per group from the sample's cases of a random class subset.

    Each group, and then the leftover group, draws a random non-empty subset
    of the classes present in the sample, uniform in size as in aeon's
    Rotation Forest. One pass over the sample gives every group's covariance.
    Returns the axes and the leftover group's axes.
    """
    codes = np.unique(codes, return_inverse=True)[1].astype(np.int64)
    k = int(codes.max()) + 1
    rows = len(groups) + (1 if rest.size else 0)
    sizes = rng.integers(1, k + 1, rows)
    rank = rng.random((rows, k)).argsort(axis=1).argsort(axis=1)
    use = rank < sizes[:, None]
    # Covariance is shift invariant; centring keeps the sums accurate.
    sample = np.ascontiguousarray(sample - sample.mean(axis=0))
    group_axes = np.empty((0,) + groups.shape[1:] * 2)
    if len(groups):
        cov = _subset_cov(sample, groups, codes, use[: len(groups)])
        group_axes = np.linalg.eigh(cov)[1]
    rest_axes = np.empty((0, 0))
    if rest.size:
        rest = np.ascontiguousarray(rest[None, :])
        cov = _subset_cov(sample, rest, codes, use[-1:])
        rest_axes = np.linalg.eigh(cov)[1][0]
    return group_axes, rest_axes


def _weighted_axes(Xg, W):
    """Principal axes per group from the cases each row of W selects.

    Xg is (n_cases, n_groups, size), W is (n_groups, n_cases) boolean.
    """
    w = W.T[:, :, None].astype(np.float64)
    m = np.maximum(w.sum(axis=0), 1.0)
    Xc = Xg - (w * Xg).sum(axis=0) / m
    cov = np.einsum("ngs,ngt->gst", w * Xc, Xc)
    return np.linalg.eigh(cov)[1]


def _group_rotation(X, rng, group_size, sample_fraction, sampling, codes):
    """Feature groups as in _rotation, each with its own case subsample."""
    n, p = X.shape
    perm = rng.permutation(p)
    n_groups = p // group_size
    groups = perm[: n_groups * group_size].reshape(n_groups, group_size)
    rest = perm[n_groups * group_size :]
    rows = n_groups + (1 if rest.size else 0)
    if sampling == "class":
        k = int(codes.max()) + 1
        sizes = rng.integers(1, k + 1, rows)
        rank = rng.random((rows, k)).argsort(axis=1).argsort(axis=1)
        allowed = (rank < sizes[:, None])[:, codes]
    else:
        allowed = np.ones((rows, n), dtype=bool)
    keys = np.where(allowed, rng.random((rows, n)), 2.0)
    take = np.maximum(1, (sample_fraction * allowed.sum(axis=1)).astype(np.int64))
    kth = np.sort(keys, axis=1)[np.arange(rows), take - 1]
    W = (keys <= kth[:, None]) & allowed
    axes = np.empty((0, group_size, group_size))
    if n_groups:
        axes = _weighted_axes(X[:, groups], W[:n_groups])
    rest_axes = np.empty((0, 0))
    if rest.size:
        rest_axes = _weighted_axes(X[:, rest][:, None, :], W[-1:])[0]
    return groups, axes, rest, rest_axes


def _rotate(X, rotation):
    """Apply a block rotation; trees are shift invariant, so no centring."""
    groups, axes, rest, rest_axes = rotation
    parts = []
    if len(groups):
        rotated = X[:, groups].transpose(1, 0, 2) @ axes
        parts.append(rotated.transpose(1, 0, 2).reshape(X.shape[0], -1))
    if rest.size:
        parts.append(X[:, rest] @ rest_axes)
    return np.ascontiguousarray(np.hstack(parts))


def _max_features(mf, n_features):
    """Features searched per node."""
    if mf == "sqrt":
        return max(1, int(np.sqrt(n_features)))
    if isinstance(mf, Integral) and not isinstance(mf, bool) and mf >= 1:
        return min(int(mf), n_features)
    if isinstance(mf, Real) and not isinstance(mf, bool) and 0 < mf <= 1:
        return max(1, int(mf * n_features))
    raise ValueError("max_features must be 'sqrt', a positive int or fraction")


def _seed(random_state):
    """An int seed from an int, a RandomState or None."""
    if isinstance(random_state, Integral) and not isinstance(random_state, bool):
        return int(random_state)
    return int(check_random_state(random_state).randint(np.iinfo(np.int32).max))


class GiniTree(ClassifierMixin, BaseEstimator):
    """The numba Gini tree as a scikit-learn classifier.

    Lets aeon's RotationForestClassifier use it as base_estimator, to compare
    the tree with DecisionTreeClassifier under the same rotations.

    Parameters
    ----------
    max_features : "sqrt", int or float, default="sqrt"
        Features searched per node.
    min_samples_leaf : int, default=1
        Minimum training cases in a leaf.
    random_state : int, RandomState instance or None, default=None
        Seed for the feature draws.
    """

    def __init__(self, max_features="sqrt", min_samples_leaf=1, random_state=None):
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def fit(self, X, y):
        """Grow the tree on all cases."""
        X = np.asarray(X, dtype=np.float64)
        self.classes_, codes = np.unique(np.asarray(y), return_inverse=True)
        self.n_features_in_ = X.shape[1]
        self.tree_ = _grow(
            np.ascontiguousarray(X.T),
            codes.astype(np.int64),
            np.arange(len(codes), dtype=np.int64),
            len(self.classes_),
            _max_features(self.max_features, X.shape[1]),
            self.min_samples_leaf,
            _seed(self.random_state) % (2**32),
        )
        return self

    def predict_proba(self, X):
        """Leaf class distribution."""
        X = np.ascontiguousarray(X, dtype=np.float64)
        out = np.zeros((X.shape[0], len(self.classes_)))
        _add_proba(X, *self.tree_, out)
        return out

    def predict(self, X):
        """The most probable class."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class SimpleRotationForest(ClassifierMixin, BaseEstimator):
    """Rotation forest with simplified case sampling, on a numba Gini tree.

    Parameters
    ----------
    n_estimators : int, default=200
        Number of trees.
    group_size : int, default=3
        Features per rotation group. Leftover features form one smaller group.
    sample_fraction : float, default=0.5
        Fraction of the cases used to estimate each group's principal axes.
        aeon's Rotation Forest also keeps half.
    sampling : {"tree", "group", "class", "tree-class"}, default="tree"
        "tree" draws the case subsample once per tree for all groups. "group"
        draws one per group. "class" draws one per group from the cases of a
        random non-empty subset of the classes, as aeon's Rotation Forest.
        "tree-class" draws one per tree, and each group keeps its cases from
        a random class subset: aeon's class subsets at the cost of "tree".
    max_features : "sqrt", int or float, default="sqrt"
        Features searched per node: sqrt of the count, a number, or a fraction.
    min_samples_leaf : int, default=1
        Minimum training cases in a leaf. 1 grows trees in full.
    random_state : int, RandomState instance or None, default=None
        Seed for rotations, trees and bootstrap samples.

    Attributes
    ----------
    classes_ : np.ndarray
        Class labels.
    estimators_ : list
        (rotation, tree) per tree, both used for prediction.
    """

    def __init__(
        self,
        n_estimators=200,
        group_size=3,
        sample_fraction=0.5,
        sampling="tree",
        max_features="sqrt",
        min_samples_leaf=1,
        random_state=None,
    ):
        self.n_estimators = n_estimators
        self.group_size = group_size
        self.sample_fraction = sample_fraction
        self.sampling = sampling
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def fit(self, X, y):
        """Fit the forest on all training cases."""
        self._fit(X, y, oob=False)
        return self

    def fit_predict_proba(self, X, y):
        """Fit as fit does and return out-of-bag train probabilities.

        Each tree's rotation also gets a tree grown on a bootstrap sample. It
        scores the cases left out and is then discarded, so the fitted forest
        is the same as from fit.
        """
        return self._fit(X, y, oob=True)

    def predict_proba(self, X):
        """Mean of the trees' leaf class distributions."""
        X = self._prepare(X)
        out = np.zeros((X.shape[0], len(self.classes_)))
        if self._constant_ is not None:
            out[:] = self._constant_
            return out
        for rotation, tree in self.estimators_:
            _add_proba(_rotate(X, rotation), *tree, out)
        return out / len(self.estimators_)

    def predict(self, X):
        """The most probable class (the first, for ties)."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def _check_params(self, n_features):
        if not isinstance(self.n_estimators, Integral) or self.n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer")
        if not isinstance(self.group_size, Integral) or self.group_size < 1:
            raise ValueError("group_size must be a positive integer")
        fraction, leaf = self.sample_fraction, self.min_samples_leaf
        if not isinstance(fraction, Real) or not 0 < fraction <= 1:
            raise ValueError("sample_fraction must be in (0, 1]")
        if not isinstance(leaf, Integral) or leaf < 1:
            raise ValueError("min_samples_leaf must be a positive integer")
        if self.sampling not in ("tree", "group", "class", "tree-class"):
            raise ValueError(
                "sampling must be 'tree', 'group', 'class' or 'tree-class'"
            )
        return _max_features(self.max_features, n_features)

    def _prepare(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected 2D input with {self.n_features_in_} features")
        return (X[:, self.keep_] - self.min_) / self.range_

    def _fit(self, X, y, oob):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or not np.isfinite(X).all():
            raise ValueError("X must be a finite 2D array")
        encoder = LabelEncoder()
        codes = encoder.fit_transform(np.asarray(y)).astype(np.int64)
        if len(codes) != len(X):
            raise ValueError("X and y have different numbers of cases")
        self.classes_ = encoder.classes_
        self.n_features_in_ = X.shape[1]
        n, k = X.shape[0], len(self.classes_)
        low, high = X.min(axis=0), X.max(axis=0)
        self.keep_ = high > low
        self.min_ = low[self.keep_]
        self.range_ = (high - low)[self.keep_]
        X = (X[:, self.keep_] - self.min_) / self.range_
        max_features = self._check_params(max(1, X.shape[1]))
        self.estimators_ = []
        # One class, or no informative feature: predict the training prior.
        self._constant_ = None
        if k == 1 or X.shape[1] == 0:
            self._constant_ = np.bincount(codes, minlength=k) / n
            return np.tile(self._constant_, (n, 1)) if oob else None
        entropy = _seed(self.random_state)
        oob_sum = np.zeros((n, k))
        oob_count = np.zeros(n)
        everyone = np.arange(n, dtype=np.int64)
        for child in np.random.SeedSequence(entropy).spawn(self.n_estimators):
            rotation_seq, tree_seq, boot_seq = child.spawn(3)
            rotation = _rotation(
                X,
                np.random.default_rng(rotation_seq),
                self.group_size,
                self.sample_fraction,
                self.sampling,
                codes,
            )
            R = _rotate(X, rotation)
            RT = np.ascontiguousarray(R.T)
            tree = _grow(
                RT,
                codes,
                everyone,
                k,
                max_features,
                self.min_samples_leaf,
                int(tree_seq.generate_state(1)[0]),
            )
            self.estimators_.append((rotation, tree))
            if oob:
                rng = np.random.default_rng(boot_seq)
                boot = rng.integers(0, n, n).astype(np.int64)
                left_out = np.ones(n, dtype=bool)
                left_out[boot] = False
                if left_out.any():
                    bag = _grow(
                        RT,
                        codes,
                        boot,
                        k,
                        max_features,
                        self.min_samples_leaf,
                        int(rng.integers(np.iinfo(np.uint32).max)),
                    )
                    part = np.zeros((int(left_out.sum()), k))
                    _add_proba(R[left_out], *bag, part)
                    oob_sum[left_out] += part
                    oob_count[left_out] += 1
        if not oob:
            return None
        # A case no bootstrap left out (vanishingly rare) gets uniform probabilities.
        seen = oob_count > 0
        probs = np.full((n, k), 1.0 / k)
        probs[seen] = oob_sum[seen] / oob_count[seen, None]
        return probs
