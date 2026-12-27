"""STRIDER, with its adopted settings."""

__all__ = ["STRIDERClassifier"]

from numbers import Integral
from time import perf_counter

import numpy as np
from aeon.classification.base import BaseClassifier
from aeon.utils.validation import check_n_jobs
from sklearn.utils import check_random_state
from threadpoolctl import threadpool_limits

from ._class_floor import ClassFloorTransform
from ._probability_heads import VoteHead
from ._series import fill_missing, pad_short
from .dilation import point_counts
from .heads import make_head


class STRIDERClassifier(BaseClassifier):
    """Random dilated shapelets, then the mean of a rotation forest and a ridge.

    Shapelets of 5, 11, 23 or 47 points, equally likely, are drawn from the raw series,
    their first differences and their Hilbert transform, on 1 to 3 channels. The best
    min(10 n, 2,000) of 10,000 are kept, with at least 100 for each class, ranked by
    one-vs-rest Binary F on at most 1,000 cases. Each gives a MAX and a PPV feature.

    The same model as the experiment names STC-C3-Lean-S1000-K2000-LenSet (one channel)
    and STC-C3-Lean-S1000-K2000-MCR3-LenSet (several).

    Missing values are interpolated within their channel, and cases to predict that are
    shorter than every training case are extended with their last value.

    Parameters
    ----------
    draws : int, default=10000
        Candidate shapelets.
    max_shapelets : int, default=2000
        Most shapelets kept before the floor of 100 for each class, further limited to
        ten per training case.
    trees : int, default=200
        Trees in the rotation forest.
    random_state : int, RandomState instance or None, default=0
        Seed.
    n_jobs : int, default=1
        Threads. The transform and the forest do not depend on it. The ridge uses it
        for BLAS, which can change its predictions slightly.
    device : str or None, default=None
        PyTorch device for the transform and the forest, for example "cuda". The
        transform is the CPU's up to rounding. The forest differs as with another seed.
        The ridge stays on the CPU.

    Attributes
    ----------
    fit_seconds_ : dict
        Time to fit the transform, the forest and the ridge.
    fit_time_millis_ : int
        Their sum, in milliseconds. With train estimates it includes their time.
    """

    _tags = {
        "capability:multivariate": True,
        "capability:unequal_length": True,
        "capability:missing_values": True,
        "capability:multithreading": True,
        "capability:train_estimate": True,
        "X_inner_type": ["numpy3D", "np-list"],
    }

    def __init__(
        self,
        draws=10000,
        max_shapelets=2000,
        trees=200,
        random_state=0,
        n_jobs=1,
        device=None,
    ):
        self.draws = draws
        self.max_shapelets = max_shapelets
        self.trees = trees
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.device = device
        super().__init__()

    def _fit(self, X, y):
        """Select shapelets and fit both heads on the same features."""
        self._fit_heads(X, y, "fit")
        return self

    def _fit_predict_proba(self, X, y):
        """Fit, and return the mean of the out-of-bag and leave-one-out estimates."""
        return self._fit_heads(X, y, "fit_predict_proba")

    def _heads(self, seed):
        forest = make_head("STC-C1-SimpleRotF", seed)[0]
        forest.set_params(n_estimators=self.trees, n_jobs=self._n_jobs)
        if self.device is not None:
            from ._torch_forest import TorchRotationForest

            forest = TorchRotationForest(**forest.get_params(), device=self.device)
        return {"forest": forest, "ridge": make_head("STC-C1-Ridge-PreVal", seed)[0]}

    def _fit_heads(self, X, y, method):
        if min(self.trees, self.draws, self.max_shapelets) < 1:
            raise ValueError("trees, draws and max_shapelets must be positive")
        self._n_jobs = check_n_jobs(self.n_jobs)
        X = fill_missing(X)
        self._shortest = min(x.shape[1] for x in X)
        seed = self.random_state
        if not isinstance(seed, Integral):
            seed = int(check_random_state(seed).randint(np.iinfo(np.int32).max))
        self.transform_ = ClassFloorTransform(
            points=int(point_counts(self._shortest, False)[0]),
            n_shapelet_samples=self.draws,
            max_shapelets=min(10 * len(y), self.max_shapelets),
            random_state=seed,
            hilbert=True,
            diff=True,
            shapelet_channels=3,
            proba_multichannel=1.0,
            channel_count="uniform",
            lean=True,
            score_cases=max(1000, 2 * self.n_classes_),
            lengths="set",
            device=self.device,
            n_jobs=self._n_jobs,
        )
        self.fit_seconds_ = {}
        start = perf_counter()
        with threadpool_limits(1):
            features = self._finite(self.transform_.fit_transform(X, y))
        self.fit_seconds_["transform"] = perf_counter() - start
        if not features.shape[1]:
            raise ValueError("STRIDER kept no shapelets")
        self.heads_ = self._heads(seed)
        out = []
        for name, head in self.heads_.items():
            start = perf_counter()
            with threadpool_limits(self._n_jobs if name == "ridge" else 1):
                out.append(getattr(head, method)(features, y))
            self.fit_seconds_[name] = perf_counter() - start
        # Read by the experiment code, which cannot time a fit with a train estimate.
        self.fit_time_millis_ = round(1000 * sum(self.fit_seconds_.values()))
        return VoteHead()._mean(out) if method == "fit_predict_proba" else None

    @staticmethod
    def _finite(features):
        return np.nan_to_num(features, copy=False, nan=-1, posinf=-1, neginf=-1)

    def _predict_proba(self, X):
        """Mean of the forest's and the ridge's probabilities."""
        X = pad_short(fill_missing(X), self._shortest)
        with threadpool_limits(1):
            features = self._finite(self.transform_.transform(X))
            forest = self.heads_["forest"].predict_proba(features)
        with threadpool_limits(self._n_jobs):
            ridge = self.heads_["ridge"].predict_proba(features)
        return VoteHead()._mean([forest, ridge])

    def _predict(self, X):
        """The most probable class."""
        return self.classes_[self._predict_proba(X).argmax(axis=1)]
