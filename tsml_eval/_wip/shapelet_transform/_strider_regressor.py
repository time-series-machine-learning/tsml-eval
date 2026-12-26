"""STRIDER for a continuous target."""

__all__ = ["ARMS", "STRIDERRegressor"]

import numpy as np
from aeon.regression.base import BaseRegressor
from aeon.utils.validation import check_n_jobs
from threadpoolctl import threadpool_limits

from ._class_floor import ClassFloorTransform
from ._ridge_regressor import BlockRidge
from ._rotation_forest_regressor import SimpleRotationForestRegressor
from ._shapelet_quality import TARGET_MEASURES
from .dilation import point_counts

# Result names of STRIDER and of the arms that change only how candidates are ranked.
ARMS = {
    "STRIDER": "squared_correlation",
    "STRIDER-RankSpearman": "spearman",
    "STRIDER-RankSplit": "variance_split",
    "STRIDER-RankRandom": "random",
}


class _RegressionTransform(ClassFloorTransform):
    """STRIDER's transform with one quota, and candidates scored on the target.

    All the cases are one group, so the PPV reference is any other case, and the
    scoring sample is a random one. No shapelets are reserved for any part of the
    target's range, the job the class floor does in classification.
    """

    def __init__(
        self,
        quality="squared_correlation",
        n_shapelet_samples=10000,
        max_shapelets=2000,
        score_cases=1000,
        shapelet_channels=3,
        points=11,
        lengths=None,
        random_state=0,
        n_jobs=1,
    ):
        self.quality = quality
        super().__init__(
            points=points,
            n_shapelet_samples=n_shapelet_samples,
            random_state=random_state,
            min_per_class=0,
            hilbert=True,
            diff=True,
            shapelet_channels=shapelet_channels,
            proba_multichannel=1.0,
            channel_count="uniform",
            max_shapelets=max_shapelets,
            lean=True,
            score_cases=score_cases,
            lengths=lengths,
            n_jobs=n_jobs,
        )

    def _reserve(self, design, draws, seed):
        bank = super()._reserve(design, draws, seed)
        bank.measure = self.quality
        bank.target = self._target
        return bank

    def _fit_shapelets(self, X, y, cache_distance_vectors):
        self._target = np.asarray(y, dtype=np.float64)
        groups = np.zeros(len(y), dtype=np.int64)
        try:
            return super()._fit_shapelets(X, groups, cache_distance_vectors)
        finally:
            del self._target


class STRIDERRegressor(BaseRegressor):
    """Random dilated shapelets, then the mean of a rotation forest and a ridge.

    The classifier's settings, except for the ranking of candidates, the class floor
    and the heads' losses: raw series, first differences and Hilbert transform; 10,000
    draws of 11-point dilated shapelets on 1 to 3 channels; at most min(10 n, 2,000)
    kept, scored on at most 1,000 cases; MAX and PPV. Series shorter than 22 use half
    their length as points.

    Parameters
    ----------
    quality : str, default="squared_correlation"
        How candidates are ranked, by the better of MAX and PPV.
        "squared_correlation" is Binary F for a continuous target. "spearman" does the
        same on ranks. "variance_split" is the variance removed by the best threshold.
        "random" keeps candidates in random order.
    draws : int, default=10000
        Candidate shapelets.
    max_shapelets : int, default=2000
        Most shapelets kept, further limited to ten per training case.
    trees : int, default=200
        Trees in the rotation forest.
    random_state : int, default=0
        Seed.
    lengths : None or "set", default=None
        None gives every shapelet 11 points. "set" draws 5, 11, 23 or 47 for each, as
        STRIDERClassifier does. Untested for regression, so not the default.
    n_jobs : int, default=1
        Threads. The transform and the forest do not depend on it. The ridge uses it
        for BLAS, which can change its predictions slightly.
    """

    # Without the base class and these tags, the experiment code would join the
    # channels into one long series.
    _tags = {
        "capability:multivariate": True,
        "capability:unequal_length": True,
        "X_inner_type": ["numpy3D", "np-list"],
    }

    def __init__(
        self,
        quality="squared_correlation",
        draws=10000,
        max_shapelets=2000,
        trees=200,
        random_state=0,
        lengths=None,
        n_jobs=1,
    ):
        self.quality = quality
        self.draws = draws
        self.max_shapelets = max_shapelets
        self.trees = trees
        self.random_state = random_state
        self.lengths = lengths
        self.n_jobs = n_jobs
        super().__init__()

    def _fit(self, X, y):
        """Select shapelets and fit both heads on the same features."""
        if self.quality not in (*TARGET_MEASURES, "random"):
            raise ValueError(f"quality must be one of {(*TARGET_MEASURES, 'random')}")
        if min(self.trees, self.draws, self.max_shapelets) < 1:
            raise ValueError("trees, draws and max_shapelets must be positive")
        constant = y.min() == y.max()
        self.mean_ = float(y[0] if constant else y.mean())
        self.forest_ = None
        if constant:
            return self
        jobs = check_n_jobs(self.n_jobs)
        self.transform_ = _RegressionTransform(
            quality=self.quality,
            n_shapelet_samples=self.draws,
            max_shapelets=min(10 * len(y), self.max_shapelets),
            points=int(point_counts(min(x.shape[1] for x in X), False)[0]),
            lengths=self.lengths,
            random_state=self.random_state,
            n_jobs=jobs,
        )
        with threadpool_limits(1):
            features = self.transform_.fit_transform(X, y)
        # Nothing varied with the target: predict its mean.
        if not features.shape[1]:
            return self
        with threadpool_limits(jobs):
            self.ridge_ = BlockRidge().fit(features, y)
        with threadpool_limits(1):
            self.forest_ = SimpleRotationForestRegressor(
                self.trees, random_state=self.random_state, n_jobs=jobs
            ).fit(features, y)
        return self

    def _predict(self, X):
        """Mean of the forest's and the ridge's predictions."""
        if self.forest_ is None:
            return np.full(len(X), self.mean_)
        features = self.transform_.transform(X)
        return (self.forest_.predict(features) + self.ridge_.predict(features)) / 2
