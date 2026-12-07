"""FIRE rebuilt: an ensemble of representation modules weighted by CAWPE.

Each representation is a module that owns its random intervals, its interval
features and a bagged ExtraTrees estimator. Bagging gives every module an out-of-bag
estimate of its accuracy (classification) or mean squared error (regression), from
which CAWPE weights are computed; predictions are the weighted average of the
modules' probabilities or values. The same out-of-bag predictions, combined with the
same weights, are FIRE's own train estimate.

This is step 1 of the redesign (see DESIGN.md): the module ensemble, with the
Hilbert and AR-residual representations available alongside DrCIF's three. Feature
pools and estimators are the same for every module for now.
"""

__maintainer__ = ["TonyBagnall"]
__all__ = ["FIRE2Classifier", "FIRE2Regressor"]

import time

import numpy as np
from aeon.classification.base import BaseClassifier
from aeon.regression.base import BaseRegressor
from aeon.utils.validation import check_n_jobs
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

from tsml_eval._wip.fire._features import interval_features, random_intervals
from tsml_eval._wip.fire._representations import make_representation

DEFAULT_REPRESENTATIONS = ("base", "diff1", "pgram", "henv", "hfreq", "resid")


class _Module:
    """One representation, its intervals and its fitted estimator."""

    def __init__(self, name, representation, intervals, estimator):
        self.name = name
        self.representation = representation
        self.intervals = intervals
        self.estimator = estimator

    def features(self, X):
        return interval_features(self.representation.transform(X), self.intervals)


class _FIRE2Mixin:
    """Fitting and weighting shared by the classifier and the regressor."""

    def _check_params(self):
        if len(self.representations) == 0:
            raise ValueError("representations must not be empty")
        for name in self.representations:
            make_representation(name)  # raises on unknown names

    def _fit_modules(self, X, y):
        start = time.time()
        self._check_params()
        self._n_jobs = check_n_jobs(self.n_jobs)
        rng = np.random.default_rng(self.random_state)
        self.modules_ = []
        oob = []
        for name in self.representations:
            rep = make_representation(name)
            X_r = rep.fit_transform(X, rng)
            intervals = random_intervals(
                self.n_intervals,
                X_r.shape[1],
                X_r.shape[2],
                rng,
                min_length=self.min_interval_length,
                max_prop=self.max_interval_prop,
            )
            features = interval_features(X_r, intervals)
            est = self._make_estimator(int(rng.integers(np.iinfo(np.int32).max)))
            est.fit(features, y)
            self.modules_.append(_Module(name, rep, intervals, est))
            oob.append(self._oob(est))
        self.module_scores_ = np.array([self._score(o, y) for o in oob])
        self.module_weights_ = self._weights(self.module_scores_)
        self._train_oob = oob
        self.fit_time_millis_ = int(round((time.time() - start) * 1000))

    def module_summary(self):
        """(representation, OOB score, weight) for each module."""
        return [
            (m.name, float(s), float(w))
            for m, s, w in zip(self.modules_, self.module_scores_, self.module_weights_)
        ]


class FIRE2Classifier(_FIRE2Mixin, BaseClassifier):
    """FIRE classifier: representation modules combined with CAWPE weights.

    Parameters
    ----------
    representations : tuple of str, default=("base", "diff1", "pgram", "henv",
        "hfreq", "resid")
        One module per representation; see ``_representations`` for the names.
    n_intervals : int, default=256
        Random intervals per module.
    min_interval_length : int, default=3
    max_interval_prop : float, default=0.5
        Largest interval as a proportion of the representation's length.
    n_estimators : int, default=200
        Trees per module.
    max_features : float, default=0.1
        Per-split feature fraction of each module's ExtraTrees.
    alpha : float, default=4
        CAWPE exponent: module weight is its OOB accuracy to this power.
    random_state : int or None, default=None
    n_jobs : int, default=1
        Threads for each module's forest.
    """

    _tags = {
        "capability:multivariate": True,
        "capability:train_estimate": True,
        "capability:multithreading": True,
        "algorithm_type": "interval",
    }

    def __init__(
        self,
        representations=DEFAULT_REPRESENTATIONS,
        n_intervals=256,
        min_interval_length=3,
        max_interval_prop=0.5,
        n_estimators=200,
        max_features=0.1,
        alpha=4,
        random_state=None,
        n_jobs=1,
    ):
        self.representations = representations
        self.n_intervals = n_intervals
        self.min_interval_length = min_interval_length
        self.max_interval_prop = max_interval_prop
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.alpha = alpha
        self.random_state = random_state
        self.n_jobs = n_jobs
        super().__init__()

    def _make_estimator(self, seed):
        return ExtraTreesClassifier(
            n_estimators=self.n_estimators,
            max_features=self.max_features,
            criterion="entropy",
            bootstrap=True,
            oob_score=True,
            n_jobs=self._n_jobs,
            random_state=seed,
        )

    def _oob(self, est):
        # columns follow est.classes_, which match self.classes_ (both sorted)
        return np.array(est.oob_decision_function_, copy=True)

    def _score(self, oob, y):
        seen = np.isfinite(oob).all(axis=1)
        if not seen.any():
            return 0.0
        pred = self.classes_[np.argmax(oob[seen], axis=1)]
        return float(np.mean(pred == np.asarray(y)[seen]))

    def _weights(self, scores):
        return scores**self.alpha

    def _combine(self, probas):
        w = self.module_weights_
        if w.sum() <= 0:
            w = np.ones_like(w)
        result = np.tensordot(w, np.stack(probas), axes=1) / w.sum()
        row_sums = result.sum(axis=1, keepdims=True)
        return np.divide(
            result,
            row_sums,
            out=np.full_like(result, 1 / self.n_classes_),
            where=row_sums > 0,
        )

    def _fit(self, X, y):
        self._fit_modules(X, y)
        return self

    def _predict_proba(self, X):
        return self._combine([m.estimator.predict_proba(m.features(X)) for m in self.modules_])

    def _predict(self, X):
        return self.classes_[np.argmax(self._predict_proba(X), axis=1)]

    def _fit_predict_proba(self, X, y):
        self._fit(X, y)
        # a case never out of bag in a module contributes nothing from that module
        probas = [np.nan_to_num(o, nan=0.0) for o in self._train_oob]
        return self._combine(probas)

    def _fit_predict(self, X, y):
        return self.classes_[np.argmax(self._fit_predict_proba(X, y), axis=1)]

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        return {"n_intervals": 4, "n_estimators": 5}


class FIRE2Regressor(_FIRE2Mixin, BaseRegressor):
    """FIRE regressor: representation modules combined with CAWPE-style weights.

    As FIRE2Classifier, with ExtraTreesRegressor modules. A module's weight is
    ``(1 / OOB MSE) ** alpha``, so lower error gets more weight.
    """

    _tags = {
        "capability:multivariate": True,
        "capability:train_estimate": True,
        "capability:multithreading": True,
        "algorithm_type": "interval",
    }

    def __init__(
        self,
        representations=DEFAULT_REPRESENTATIONS,
        n_intervals=256,
        min_interval_length=3,
        max_interval_prop=0.5,
        n_estimators=200,
        max_features=0.1,
        alpha=4,
        random_state=None,
        n_jobs=1,
    ):
        self.representations = representations
        self.n_intervals = n_intervals
        self.min_interval_length = min_interval_length
        self.max_interval_prop = max_interval_prop
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.alpha = alpha
        self.random_state = random_state
        self.n_jobs = n_jobs
        super().__init__()

    def _make_estimator(self, seed):
        return ExtraTreesRegressor(
            n_estimators=self.n_estimators,
            max_features=self.max_features,
            bootstrap=True,
            oob_score=True,
            n_jobs=self._n_jobs,
            random_state=seed,
        )

    def _oob(self, est):
        return np.array(est.oob_prediction_, dtype=float, copy=True)

    def _score(self, oob, y):
        seen = np.isfinite(oob)
        if not seen.any():
            return np.inf
        return float(np.mean((oob[seen] - np.asarray(y, dtype=float)[seen]) ** 2))

    def _weights(self, mse):
        # weights relative to the best module, so the power cannot overflow
        best = np.min(mse)
        if not np.isfinite(best):
            return np.ones_like(mse)
        if best <= 0:
            return (mse <= 0).astype(float)
        return (best / mse) ** self.alpha

    def _combine(self, preds, y_fallback=None):
        w = self.module_weights_
        P = np.stack(preds)
        if y_fallback is None:
            return np.tensordot(w, P, axes=1) / w.sum()
        # train estimate: per case, average only the modules where it was OOB
        seen = np.isfinite(P)
        Wm = w[:, None] * seen
        total = Wm.sum(axis=0)
        out = np.full(P.shape[1], y_fallback)
        ok = total > 0
        out[ok] = (Wm * np.nan_to_num(P))[:, ok].sum(axis=0) / total[ok]
        return out

    def _fit(self, X, y):
        self._fit_modules(X, y)
        return self

    def _predict(self, X):
        return self._combine([m.estimator.predict(m.features(X)) for m in self.modules_])

    def _fit_predict(self, X, y):
        self._fit(X, y)
        return self._combine(self._train_oob, y_fallback=float(np.mean(y)))

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        return {"n_intervals": 4, "n_estimators": 5}
