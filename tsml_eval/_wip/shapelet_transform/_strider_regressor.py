"""STRIDER for a continuous target."""

__all__ = ["ARMS", "STRIDERRegressor"]

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from ._class_floor import ClassFloorTransform
from ._rotation_forest_regressor import SimpleRotationForestRegressor
from ._shapelet_quality import TARGET_MEASURES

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
        random_state=0,
    ):
        self.quality = quality
        super().__init__(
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


class STRIDERRegressor(RegressorMixin, BaseEstimator):
    """Random dilated shapelets, then the mean of a rotation forest and a ridge.

    The classifier's settings, except for the ranking of candidates, the class floor
    and the heads' losses: raw series, first differences and Hilbert transform; 10,000
    draws of 11-point dilated shapelets on 1 to 3 channels; at most min(10 n, 2,000)
    kept, scored on at most 1,000 cases; MAX and PPV.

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
    """

    def __init__(
        self,
        quality="squared_correlation",
        draws=10000,
        max_shapelets=2000,
        trees=200,
        random_state=0,
    ):
        self.quality = quality
        self.draws = draws
        self.max_shapelets = max_shapelets
        self.trees = trees
        self.random_state = random_state

    def fit(self, X, y):
        """Select shapelets and fit both heads on the same features."""
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or len(y) != len(X) or not len(y) or not np.isfinite(y).all():
            raise ValueError("Expected one finite target per training case")
        if self.quality not in (*TARGET_MEASURES, "random"):
            raise ValueError(f"quality must be one of {(*TARGET_MEASURES, 'random')}")
        if min(self.trees, self.draws, self.max_shapelets) < 1:
            raise ValueError("trees, draws and max_shapelets must be positive")
        constant = y.min() == y.max()
        self.mean_ = float(y[0] if constant else y.mean())
        self.forest_ = None
        if constant:
            return self
        self.transform_ = _RegressionTransform(
            quality=self.quality,
            n_shapelet_samples=self.draws,
            max_shapelets=min(10 * len(y), self.max_shapelets),
            random_state=self.random_state,
        )
        features = self.transform_.fit_transform(X, y)
        # Nothing varied with the target: predict its mean.
        if not features.shape[1]:
            return self
        self.ridge_ = make_pipeline(
            StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 10))
        ).fit(features.astype(np.float64), y)
        self.forest_ = SimpleRotationForestRegressor(
            self.trees, random_state=self.random_state
        ).fit(features, y)
        return self

    def predict(self, X):
        """Mean of the forest's and the ridge's predictions."""
        check_is_fitted(self, "mean_")
        if self.forest_ is None:
            return np.full(len(X), self.mean_)
        features = self.transform_.transform(X)
        ridge = self.ridge_.predict(features.astype(np.float64))
        return (self.forest_.predict(features) + ridge) / 2
