"""RidgeClassifierCV with a softmax temperature fitted on leave-one-out decisions.

FIRE's Ridge head turns RidgeClassifierCV decision values into probabilities with a
plain softmax. The decision values are small, so the probabilities are close to
uniform and averaging them with ExtraTrees flattens the ensemble's probabilities (the
base FIRE has a log loss of 0.62 against ExtraTrees alone at 0.51). This keeps
RidgeClassifierCV's fit and its choice of alpha unchanged, so the predicted labels
are identical, and fits one temperature ``c`` so that ``softmax(c * decision)``
minimises the log loss of the leave-one-out decisions, which ridge gives for free
(a second, single-alpha RidgeClassifierCV at the chosen alpha stores them).
"""

__maintainer__ = ["TonyBagnall"]
__all__ = ["TemperedRidgeClassifierCV"]

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import RidgeClassifierCV


def _as_scores(decision):
    decision = np.asarray(decision, dtype=np.float64)
    if decision.ndim == 1:
        decision = decision[:, None]
    if decision.shape[1] == 1:  # binary: the decision is for the second class
        decision = np.hstack((-decision, decision))
    return decision


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class TemperedRidgeClassifierCV(ClassifierMixin, BaseEstimator):
    """RidgeClassifierCV whose softmax temperature is fitted by leave-one-out.

    Parameters
    ----------
    alphas : array-like, default=np.logspace(-3, 3, 10)
        Passed to RidgeClassifierCV (PULSAR's and FIRE's grid).

    Attributes
    ----------
    ridge_ : RidgeClassifierCV
        The fitted ridge (its alpha and predictions are unchanged).
    temperature_ : float
        The fitted scale ``c`` applied to decision values before the softmax.
    loo_log_loss_ : float
        Leave-one-out log loss at ``temperature_``.
    """

    def __init__(self, alphas=None):
        self.alphas = alphas

    def fit(self, X, y):
        alphas = np.logspace(-3, 3, 10) if self.alphas is None else self.alphas
        self.ridge_ = RidgeClassifierCV(alphas=alphas).fit(X, y)
        self.classes_ = self.ridge_.classes_
        loo = RidgeClassifierCV(
            alphas=[self.ridge_.alpha_],
            scoring="neg_mean_squared_error",
            store_cv_results=True,
        ).fit(X, y)
        scores = _as_scores(loo.cv_results_[:, :, 0])
        rows = np.arange(len(y))
        target = np.searchsorted(self.classes_, np.asarray(y))

        def nll(log_c):
            p = _softmax(np.exp(log_c) * scores)[rows, target]
            return -np.mean(np.log(np.clip(p, 1e-15, 1.0)))

        res = minimize_scalar(nll, bounds=(np.log(1e-3), np.log(1e4)), method="bounded")
        self.temperature_ = float(np.exp(res.x))
        self.loo_log_loss_ = float(res.fun)
        return self

    def decision_function(self, X):
        return self.ridge_.decision_function(X)

    def predict_proba(self, X):
        return _softmax(self.temperature_ * _as_scores(self.decision_function(X)))

    def predict(self, X):
        return self.ridge_.predict(X)
