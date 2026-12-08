"""FIRE covariance module on its own: interval tangent-space features only.

A standalone test of channel covariance as a FIRE feature block, before adding it to
the shared interval matrix. For each random interval and a random subset of at most
``max_channels`` channels, every case's window is summarised by its OAS shrinkage
covariance matrix C, and the features are the upper triangle of log C (k(k+1)/2 for
k channels, off-diagonal entries scaled by sqrt(2)); see
``tsml_eval._wip.fire._covariance.CovarianceModule``. Univariate series are first
delay embedded, so their covariance is the local autocovariance of the window.

Intervals: the whole series first, then equal non-overlapping segments as in TRACE
(the series split into 2, 3, ..., ``max_segments`` parts), then ``n_random`` random
intervals. Every interval, segment or random, is at least ``points_per_dim * k``
points long for k channels, since a k x k covariance has k(k+1)/2 parameters;
segment splits that would be shorter are skipped, so short series get only the
whole series and the coarser splits. Random lengths are uniform between that floor
(or ``min_interval_prop * m`` if larger) and m.

Heads are FIRE's: ExtraTrees (200 trees, entropy, max_features 0.1, no bootstrap) and
a standardised RidgeClassifierCV with a leave-one-out fitted softmax temperature,
averaged with equal weight; ``rotation=True`` adds a rotation forest head
(RotationSubspaceForest), suited to these dense real-valued features. No feature
selection.
"""

__maintainer__ = ["TonyBagnall"]
__all__ = ["FIRECovariance"]

import numpy as np
from aeon.classification.base import BaseClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tsml_eval._wip.classification._tempered_ridge import TemperedRidgeClassifierCV
from tsml_eval._wip.fire._covariance import CovarianceModule


class FIRECovariance(BaseClassifier):
    """Random wide-interval covariance (tangent-space) features with FIRE's heads.

    Parameters
    ----------
    max_segments : int, default=5
        Equal splits into 2..max_segments parts (TRACE's default is 5 parts).
    n_random : int, default=10
        Random intervals after the whole series and the segments.
    max_channels : int or None, default=8
        Channels per interval (a random subset when there are more); None uses all
        channels in every interval, so intervals shorter than ``points_per_dim``
        times the channel count are dropped (the whole series is always kept).
    embed_dim, embed_lag : int, default=8 and 1
        Delay embedding for univariate series.
    min_interval_prop : float, default=0.25
        Shortest random interval as a proportion of the (embedded) series length.
    points_per_dim : int, default=5
        Every interval has at least this many points per channel.
    n_estimators : int, default=200
        ExtraTrees trees (and rotation forest trees).
    rotation : bool, default=False
        Add a rotation forest head.
    random_state, n_jobs
        As usual.
    """

    _tags = {
        "capability:multivariate": True,
        "capability:multithreading": True,
        "algorithm_type": "interval",
    }

    def __init__(
        self,
        max_segments=5,
        n_random=10,
        max_channels=8,
        embed_dim=8,
        embed_lag=1,
        min_interval_prop=0.25,
        points_per_dim=5,
        n_estimators=200,
        rotation=False,
        random_state=None,
        n_jobs=1,
    ):
        self.max_segments = max_segments
        self.n_random = n_random
        self.max_channels = max_channels
        self.embed_dim = embed_dim
        self.embed_lag = embed_lag
        self.min_interval_prop = min_interval_prop
        self.points_per_dim = points_per_dim
        self.n_estimators = n_estimators
        self.rotation = rotation
        self.random_state = random_state
        self.n_jobs = n_jobs
        super().__init__()

    def _fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        mod = CovarianceModule(
            0,
            max_channels=self.max_channels or 8,
            embed_dim=self.embed_dim,
            embed_lag=self.embed_lag,
        )
        X = np.asarray(X, dtype=np.float64)
        mod._rep.fit(X, rng)
        Z = mod._lift(X)
        _, c, m = Z.shape
        k = c if self.max_channels is None else min(c, self.max_channels)
        floor = min(m, self.points_per_dim * k)
        mod.min_interval_length = floor

        def chans():
            return np.arange(c) if c <= k else np.sort(rng.choice(c, k, replace=False))

        intervals = [(0, m, chans())]
        for parts in range(2, self.max_segments + 1):
            if m // parts < floor:
                break
            edges = np.linspace(0, m, parts + 1).astype(int)
            intervals += [(a, b, chans()) for a, b in zip(edges[:-1], edges[1:])]
        lo = int(min(m, max(floor, self.min_interval_prop * m)))
        for _ in range(self.n_random):
            length = int(rng.integers(lo, m + 1))
            start = int(rng.integers(0, m - length + 1))
            intervals.append((start, start + length, chans()))
        # drop repeats (short series with all channels give whole-series copies)
        seen, unique = set(), []
        for a, b, ch in intervals:
            key = (a, b, tuple(ch))
            if key not in seen:
                seen.add(key)
                unique.append((a, b, ch))
        intervals = unique
        mod.intervals_ = intervals
        logs = [mod._logs(Z, iv) for iv in intervals]
        mod.references_ = [L.mean(axis=0) for L in logs]
        Xt = mod._vectorise(logs)
        self._module = mod
        self.n_features_ = Xt.shape[1]

        seed = int(rng.integers(np.iinfo(np.int32).max))
        self._heads = [
            ExtraTreesClassifier(
                n_estimators=self.n_estimators,
                criterion="entropy",
                max_features=0.1,
                random_state=seed,
                n_jobs=self.n_jobs,
            ).fit(Xt, y),
            make_pipeline(StandardScaler(), TemperedRidgeClassifierCV()).fit(Xt, y),
        ]
        if self.rotation:
            from tsml_eval._wip.classification._rotation_subspace_forest import (
                RotationSubspaceForest,
            )

            self._heads.append(
                RotationSubspaceForest(
                    n_estimators=self.n_estimators,
                    random_state=int(rng.integers(np.iinfo(np.int32).max)),
                    n_jobs=self.n_jobs,
                ).fit(Xt, y)
            )
        return self

    def _predict_proba(self, X):
        Xt = self._module.features(X)
        probs = np.zeros((X.shape[0], self.n_classes_))
        for head in self._heads:
            p = head.predict_proba(Xt)
            idx = np.searchsorted(self.classes_, head.classes_)
            probs[:, idx] += p
        return probs / len(self._heads)

    def _predict(self, X):
        return self.classes_[np.argmax(self._predict_proba(X), axis=1)]
