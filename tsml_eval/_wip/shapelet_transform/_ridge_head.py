"""Scaled RidgeClassifierCV head for STC features, with softmax probabilities."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import RidgeClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class RidgeHead(ClassifierMixin, BaseEstimator):
    """StandardScaler then RidgeClassifierCV(alphas=logspace(-4, 4, 20)).

    The same head as the local Ridge comparisons (swap.py) and RDST. Ridge has
    no probabilities. predict_proba is a softmax of the decision values, so
    its argmax is the Ridge prediction. Binary problems use [-d, d].
    """

    def __init__(self, random_state=None):
        self.random_state = random_state

    def fit(self, X, y):
        self.model_ = make_pipeline(
            StandardScaler(), RidgeClassifierCV(alphas=np.logspace(-4, 4, 20))
        ).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        d = self.model_.decision_function(X)
        if d.ndim == 1:
            d = np.column_stack((-d, d))
        d = d - d.max(axis=1, keepdims=True)
        e = np.exp(d)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.model_.predict(X)
