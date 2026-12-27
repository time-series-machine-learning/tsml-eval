"""STRIDER for a continuous target."""

__all__ = ["ARMS", "NEXT_ARMS", "SETTINGS", "TARGET_ARMS", "STRIDERRegressor"]

import numpy as np
from aeon.regression.base import BaseRegressor
from aeon.utils.validation import check_n_jobs
from scipy.optimize import minimize_scalar
from scipy.stats import yeojohnson, yeojohnson_llf
from threadpoolctl import threadpool_limits

from ._class_floor import ClassFloorTransform
from ._ridge_regressor import BlockRidge
from ._rotation_forest_regressor import SimpleRotationForestRegressor
from ._series import fill_missing, pad_short
from ._shapelet_quality import TARGET_MEASURES
from .dilation import point_counts

# Studies up to 27 Dec 2026, by result name. The first changed only how candidates are
# ranked, with 11 points and no limit on the ridge.
ARMS = {
    "STRIDER": "squared_correlation",
    "STRIDER-RankSpearman": "spearman",
    "STRIDER-RankSplit": "variance_split",
    "STRIDER-RankRandom": "random",
}
# Arms that change only how the target is treated, with the default ranking.
TARGET_ARMS = {"STRIDER-Clip": "clip", "STRIDER-YeoJohnson": "yeo-johnson"}
# Arms on top of clipping. The last is the default since 27 Dec 2026.
NEXT_ARMS = {
    "STRIDER-LenSet": {"lengths": "set", "quality": "squared_correlation"},
    "STRIDER-Split": {"lengths": None, "quality": "variance_split"},
    "STRIDER-LenSet-Split": {"lengths": "set", "quality": "variance_split"},
}
# Every setting that differs between the studies, by result name, so that a name keeps
# the settings its results were run with when a default changes. "STRIDER" is the
# exception: it is always the default, and results stored under it are STRIDER-NoClip.
_FIRST = {"quality": "squared_correlation", "lengths": None, "target_rule": None}
SETTINGS = {
    **{name: {**_FIRST, "quality": q} for name, q in ARMS.items()},
    "STRIDER-NoClip": _FIRST,
    **{name: {**_FIRST, "target_rule": t} for name, t in TARGET_ARMS.items()},
    **{name: {"target_rule": "clip", **arm} for name, arm in NEXT_ARMS.items()},
    "STRIDER": {},
    "STRIDERRegressor": {},
}


class _YeoJohnson:
    """Yeo-Johnson transform of a target scaled by its median and quartile range.

    The power has the greatest likelihood in [-3, 3], the range searched by Bagnall
    et al. (IJCNN 2006). Without the scaling it would depend on the target's units.
    """

    def fit(self, y):
        """Find the scale and the power."""
        low, self.centre_, high = np.percentile(y, [25, 50, 75])
        self.scale_ = high - low if high > low else y.std()
        z = (y - self.centre_) / self.scale_
        self.power_ = float(
            minimize_scalar(
                lambda power: -yeojohnson_llf(power, z), bounds=(-3, 3), method="bounded"
            ).x
        )
        return self

    def transform(self, y):
        """Scale, then transform."""
        return yeojohnson((y - self.centre_) / self.scale_, self.power_)

    def inverse(self, t):
        """Undo the transform; values beyond its reach become infinite."""
        # The negative side is the positive side of -t with power 2 - p.
        power = np.where(t < 0, 2 - self.power_, self.power_)
        size = np.abs(t)
        flat = np.abs(power) < 1e-8
        safe = np.where(flat, 1, power)
        with np.errstate(divide="ignore", over="ignore"):
            log = np.where(flat, size, np.log(np.maximum(safe * size + 1, 0)) / safe)
            z = np.copysign(np.expm1(log), t)
        return z * self.scale_ + self.centre_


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
    draws of dilated shapelets of 5, 11, 23 or 47 points on 1 to 3 channels; at most
    min(10 n, 2,000) kept, scored on at most 1,000 cases; MAX and PPV.

    Missing values are interpolated within their channel, and cases to predict that are
    shorter than every training case are extended with their last value.

    Parameters
    ----------
    quality : str, default="variance_split"
        How candidates are ranked, by the better of MAX and PPV.
        "variance_split" is the variance removed by the best threshold.
        "squared_correlation" is Binary F for a continuous target. "spearman" does the
        same on ranks.
        "random" keeps candidates in random order.
    draws : int, default=10000
        Candidate shapelets.
    max_shapelets : int, default=2000
        Most shapelets kept, further limited to ten per training case.
    trees : int, default=200
        Trees in the rotation forest.
    random_state : int, default=0
        Seed.
    lengths : None or "set", default="set"
        "set" draws 5, 11, 23 or 47 points for each shapelet, as STRIDERClassifier
        does. None gives every shapelet 11 points, or half the length of series
        shorter than 22.
    n_jobs : int, default=1
        Threads. The transform and the forest do not depend on it. The ridge uses it
        for BLAS, which can change its predictions slightly.
    target_rule : "clip", "yeo-johnson" or None, default="clip"
        "clip" limits the ridge's predictions to the range of the training targets,
        which the forest cannot leave. "yeo-johnson" ranks shapelets and fits both
        heads on the transformed target with the same limit, then converts the mean
        of their predictions back. Use None for a target that can leave its range,
        such as the level of a trending series.

    Attributes
    ----------
    heads_ : dict
        The forest's and the ridge's predictions for the last cases predicted, after
        any limit and before averaging.
    """

    # Without the base class and these tags, the experiment code would join the
    # channels into one long series.
    _tags = {
        "capability:multivariate": True,
        "capability:unequal_length": True,
        "capability:missing_values": True,
        "X_inner_type": ["numpy3D", "np-list"],
    }

    def __init__(
        self,
        quality="variance_split",
        draws=10000,
        max_shapelets=2000,
        trees=200,
        random_state=0,
        lengths="set",
        n_jobs=1,
        target_rule="clip",
    ):
        self.quality = quality
        self.target_rule = target_rule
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
        if self.target_rule not in (None, *TARGET_ARMS.values()):
            raise ValueError(f"target_rule must be None or in {TARGET_ARMS.values()}")
        if min(self.trees, self.draws, self.max_shapelets) < 1:
            raise ValueError("trees, draws and max_shapelets must be positive")
        constant = y.min() == y.max()
        self.mean_ = float(y[0] if constant else y.mean())
        self.forest_ = None
        if constant:
            return self
        jobs = check_n_jobs(self.n_jobs)
        X = fill_missing(X)
        self._shortest = min(x.shape[1] for x in X)
        self.range_ = float(y.min()), float(y.max())
        if self.target_rule == "yeo-johnson":
            self.target_ = _YeoJohnson().fit(y)
            y = self.target_.transform(y)
        self.fitted_range_ = float(y.min()), float(y.max())
        self.transform_ = _RegressionTransform(
            quality=self.quality,
            n_shapelet_samples=self.draws,
            max_shapelets=min(10 * len(y), self.max_shapelets),
            points=int(point_counts(self._shortest, False)[0]),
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
            constant = np.full(len(X), self.mean_)
            self.heads_ = {"forest": constant, "ridge": constant}
            return constant
        X = pad_short(fill_missing(X), self._shortest)
        features = self.transform_.transform(X)
        self.heads_ = {
            "forest": self.forest_.predict(features),
            "ridge": self._limit(self.ridge_.predict(features)),
        }
        prediction = (self.heads_["forest"] + self.heads_["ridge"]) / 2
        if self.target_rule == "yeo-johnson":
            prediction = np.clip(self.target_.inverse(prediction), *self.range_)
        return prediction

    def _limit(self, ridge):
        return ridge if self.target_rule is None else np.clip(ridge, *self.fitted_range_)

    def train_predictions(self, X, y):
        """Each head's predictions for the training cases, from fits without them.

        Out-of-bag for the forest, which grows it again on bootstrap samples, and
        leave-one-out for the ridge. The shapelets were chosen on all the cases, so
        both are optimistic. X and y must be those given to fit, which is unchanged.
        """
        if self.target_rule == "yeo-johnson":
            raise ValueError("Not available on a transformed target")
        if self.forest_ is None:
            constant = np.full(len(X), self.mean_)
            return {"forest": constant, "ridge": constant}
        features = self.transform_.transform(
            fill_missing(self._preprocess_collection(X, False))
        )
        return {
            "forest": self.forest_.out_of_bag(features, y),
            "ridge": self._limit(self.ridge_.loo_predictions_),
        }
