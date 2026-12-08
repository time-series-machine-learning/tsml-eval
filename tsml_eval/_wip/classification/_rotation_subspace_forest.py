"""Rotation forest on random feature subsets, for very wide feature matrices.

Rotation forest (Rodriguez, Kuncheva and Alonso, 2006) rotates every tree's input by
PCA on random groups of features. Its cost is the PCA over all features for every
tree, which is intractable for FIRE's ~12,000 columns. Here each tree first samples a
random subset of ``n_features_per_tree`` columns (a random subspace), then applies the
rotation forest rule to that subset only, as aeon's RotationForestClassifier does on
all features: split the subset into groups of ``min_group`` to ``max_group`` columns,
and for each group fit PCA on the cases of a random non-empty subset of classes, with
``remove_proportion`` of those cases removed at random. The tree (entropy, as aeon's
rotation forest) is grown on the rotated subset. Probabilities are the mean over
trees.
"""

__maintainer__ = ["TonyBagnall"]
__all__ = ["RotationSubspaceForest"]

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import check_random_state


def _rotation(X, y_idx, n_classes, cols, rng, min_group, max_group, remove_prop):
    """Fit one tree's rotation: per group (columns, mean, PCA components)."""
    groups = []
    order = rng.permutation(cols)
    start = 0
    while start < len(order):
        size = rng.randint(min_group, max_group + 1)
        group = order[start : start + size]
        start += size
        # a random non-empty subset of classes, then drop remove_prop of its cases
        n_sub = rng.randint(1, n_classes + 1)
        classes = rng.choice(n_classes, n_sub, replace=False)
        rows = np.flatnonzero(np.isin(y_idx, classes))
        keep = max(2, int(round(len(rows) * (1 - remove_prop))))
        if len(rows) > keep:
            rows = rng.choice(rows, keep, replace=False)
        sub = X[np.ix_(rows, group)]
        mean = sub.mean(axis=0)
        if len(rows) >= 2 and np.any(sub.std(axis=0) > 0):
            pca = PCA(random_state=rng.randint(np.iinfo(np.int32).max))
            pca.fit(sub)
            comps = pca.components_
        else:
            comps = np.eye(len(group))
        groups.append((group, mean, comps))
    return groups


def _apply(X, groups):
    return np.hstack([(X[:, g] - mu) @ comps.T for g, mu, comps in groups])


def _fit_tree(X, y_idx, n_classes, params, seed):
    rng = np.random.RandomState(seed)
    p = X.shape[1]
    k = min(params["n_features_per_tree"], p)
    cols = rng.choice(p, k, replace=False)
    groups = _rotation(
        X,
        y_idx,
        n_classes,
        cols,
        rng,
        params["min_group"],
        params["max_group"],
        params["remove_proportion"],
    )
    tree = DecisionTreeClassifier(
        criterion="entropy", random_state=rng.randint(np.iinfo(np.int32).max)
    )
    tree.fit(_apply(X, groups), y_idx)
    return groups, tree


class RotationSubspaceForest(ClassifierMixin, BaseEstimator):
    """Rotation forest whose trees each rotate a random subset of the columns.

    Parameters
    ----------
    n_estimators : int, default=200
        Number of trees (aeon's rotation forest default).
    n_features_per_tree : int, default=256
        Columns sampled for each tree before the rotation.
    min_group, max_group : int, default=3, 10
        Group size range for the per-group PCA (aeon's rotation forest defaults).
    remove_proportion : float, default=0.5
        Proportion of the selected classes' cases removed before each PCA.
    random_state : int, RandomState instance or None, default=None
    n_jobs : int, default=1
    """

    def __init__(
        self,
        n_estimators=200,
        n_features_per_tree=256,
        min_group=3,
        max_group=10,
        remove_proportion=0.5,
        random_state=None,
        n_jobs=1,
    ):
        self.n_estimators = n_estimators
        self.n_features_per_tree = n_features_per_tree
        self.min_group = min_group
        self.max_group = max_group
        self.remove_proportion = remove_proportion
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        self.n_classes_ = len(self.classes_)
        # standardise, as aeon's rotation forest; constant columns stay at 0
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale_ = np.where(std > 0, std, 1.0)
        Xs = (X - self.mean_) / self.scale_
        rng = check_random_state(self.random_state)
        seeds = rng.randint(np.iinfo(np.int32).max, size=self.n_estimators)
        params = {
            "n_features_per_tree": self.n_features_per_tree,
            "min_group": self.min_group,
            "max_group": self.max_group,
            "remove_proportion": self.remove_proportion,
        }
        self.estimators_ = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(_fit_tree)(Xs, y_idx, self.n_classes_, params, s) for s in seeds
        )
        return self

    def predict_proba(self, X):
        Xs = (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_

        def one(groups, tree):
            out = np.zeros((Xs.shape[0], self.n_classes_))
            out[:, tree.classes_] = tree.predict_proba(_apply(Xs, groups))
            return out

        probas = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(one)(g, t) for g, t in self.estimators_
        )
        return np.mean(probas, axis=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
