"""Ridge regression on standardised features, fitted in blocks to save memory."""

__all__ = ["BlockRidge"]

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

# Cases, or features, standardised at a time.
BLOCK = 1024


class BlockRidge(RegressorMixin, BaseEstimator):
    """StandardScaler then RidgeCV(alphas=logspace(-3, 3, 10)), up to rounding.

    The penalty has the least leave-one-out squared error, in closed form. Beyond X,
    which can be float32, a fit holds square float64 matrices of the smaller side of X.

    Attributes
    ----------
    alpha_ : float
        The penalty chosen.
    loo_error_ : float
        Its mean squared leave-one-out error on the training cases.
    loo_predictions_ : np.ndarray
        Its leave-one-out predictions of them.
    """

    def fit(self, X, y):
        """Fit, choosing the penalty by leave-one-out squared error."""
        X, y = np.asarray(X), np.asarray(y, dtype=np.float64)
        n, p = X.shape
        alphas = np.logspace(-3, 3, 10)
        cases = [slice(i, i + BLOCK) for i in range(0, n, BLOCK)]
        self.mean_ = sum(X[b].sum(axis=0, dtype=np.float64) for b in cases) / n
        square = sum(((X[b] - self.mean_) ** 2).sum(axis=0) for b in cases) / n
        scale = np.sqrt(square)
        # A constant column can miss zero by rounding.
        flat = scale <= 1e-10 * np.maximum(np.abs(self.mean_), 1)
        self.scale_ = np.where(flat, np.inf, scale)
        self.intercept_ = y.mean()
        target = y - self.intercept_

        def rows(block):
            return (X[block] - self.mean_) / self.scale_

        def columns(block):
            return (X[:, block] - self.mean_[block]) / self.scale_[block]

        # Predictions and leverages are the same from either side of X.
        fitted, leverage = np.empty((n, len(alphas))), np.empty((n, len(alphas)))
        if n >= p:
            gram, cross = np.zeros((p, p)), np.zeros(p)
            for b in cases:
                Z = rows(b)
                gram += Z.T @ Z
                cross += Z.T @ target[b]
            values, vectors = np.linalg.eigh(gram)
            del gram
            inverse = 1 / (values.clip(0)[:, None] + alphas)
            weights = (vectors.T @ cross)[:, None] * inverse
            for b in cases:
                R = rows(b) @ vectors
                fitted[b], leverage[b] = R @ weights, R**2 @ inverse
        else:
            kernel = np.zeros((n, n))
            features = [slice(i, i + BLOCK) for i in range(0, p, BLOCK)]
            for b in features:
                Z = columns(b)
                kernel += Z @ Z.T
            values, vectors = np.linalg.eigh(kernel)
            del kernel
            values = values.clip(0)
            inverse = 1 / (values[:, None] + alphas)
            shrink = values[:, None] * inverse
            weights = (vectors.T @ target)[:, None] * inverse
            fitted = vectors @ (values[:, None] * weights)
            leverage = vectors**2 @ shrink
        # The unpenalised intercept adds 1 / n to every leverage.
        left = np.maximum(1 - 1 / n - leverage, 1e-12)
        residuals = (target[:, None] - fitted) / left
        errors = (residuals**2).mean(axis=0)
        best = int(errors.argmin())
        self.loo_predictions_ = y - residuals[:, best]
        self.alpha_, self.loo_error_ = float(alphas[best]), float(errors[best])
        if n >= p:
            self.coef_ = vectors @ weights[:, best]
        else:
            dual = vectors @ weights[:, best]
            self.coef_ = np.concatenate([columns(b).T @ dual for b in features])
        return self

    def predict(self, X):
        """Predict in blocks of cases."""
        X, out = np.asarray(X), np.empty(len(X))
        for i in range(0, len(X), BLOCK):
            block = slice(i, i + BLOCK)
            out[block] = (X[block] - self.mean_) / self.scale_ @ self.coef_
        return out + self.intercept_
