"""aeon's PrevalidatedRidgeClassifier, also keeping its leave-one-out predictions.

The fit is aeon 1.6's PrevalidatedRidgeClassifier._fit (Dempster, Webb and Schmidt,
"Prevalidated Ridge Regression is a Highly-Efficient Drop-In Replacement for Logistic
Regression for High-Dimensional Data", 2024), copied with one addition: the
calibrated leave-one-out class probabilities of the selected ridge parameter are kept
as ``loo_proba_``, and their accuracy as ``loo_accuracy_``, which FIRE's CAWPE head
weighting needs as an honest train estimate. They cost nothing extra: the fit already
computes them while choosing the ridge parameter.
"""

__maintainer__ = ["TonyBagnall"]
__all__ = ["PrevalidatedRidgeLOO"]

import numpy as np
from aeon.classification.sklearn import PrevalidatedRidgeClassifier
from aeon.classification.sklearn._prevalidated_ridge_classifier import (
    EPS,
    _log_loss,
    _softmax,
)
from scipy.optimize import minimize
from sklearn.preprocessing import LabelBinarizer


class PrevalidatedRidgeLOO(PrevalidatedRidgeClassifier):
    """PrevalidatedRidgeClassifier that keeps its leave-one-out probabilities.

    Attributes
    ----------
    loo_proba_ : np.ndarray of shape (n_cases, n_classes)
        Calibrated leave-one-out class probabilities at the selected ridge
        parameter, columns in ``classes_`` order.
    loo_accuracy_ : float
        Accuracy of ``loo_proba_`` on the training labels.
    """

    def _fit(self, X, y):
        X = X.astype(np.float32, copy=False)
        if self.lambdas is None:
            self.lambdas_ = np.logspace(-3, 3, 10).astype(np.float32)
        else:
            self.lambdas_ = np.asarray(self.lambdas, dtype=np.float32).reshape(-1)

        if self.lambdas_.size == 0:
            raise ValueError("lambdas must contain at least one positive value.")
        if not np.all(np.isfinite(self.lambdas_)):
            raise ValueError("lambdas must contain only finite values.")
        if np.any(self.lambdas_ <= 0):
            raise ValueError("lambdas must contain only positive values.")

        self.n_cases_, self.n_atts_ = X.shape

        # drop low-variance columns
        self.mask_ = X.std(0) < 1e-6
        X = X[:, ~self.mask_]

        X = np.hstack((np.ones((X.shape[0], 1), dtype=np.float32), X))

        n, p = X.shape

        # encode class as regression target, Y in {-1, +1}
        self.label_binarizer_ = LabelBinarizer(neg_label=-1)
        Y = self.label_binarizer_.fit_transform(y).astype(np.float32)

        # fix for binary classes
        if Y.shape[-1] == 1:
            Y = np.hstack((-Y, Y))

        # centre Y
        target_mean = Y.mean(0)
        Y = Y - target_mean

        # svd via eigendecomposition
        # on X^T X (for n >= p)
        # on X X^T (for n < p)
        if n >= p:
            batch_size = 4_096

            G = np.zeros((p, p), dtype=np.float32)
            for i in range(0, X.shape[0], batch_size):
                G = G + (X[i : i + batch_size].T @ X[i : i + batch_size])
            S2, V = np.linalg.eigh(G)
            S2 = S2.clip(EPS)
            S = np.sqrt(S2)
            U = (X @ V) * (1 / S)

        else:
            G = X @ X.T
            S2, U = np.linalg.eigh(G)
            S2 = S2.clip(EPS)
            S = np.sqrt(S2)
            V = (X.T @ U) * (1 / S)

        R = U * S
        R2 = R**2
        RTY = R.T @ Y

        best_loss = np.inf
        calibration_scale = np.float32(1.0)
        self.lambda_ = None

        for lambda_ in self.lambdas_:
            alpha_hat = (1 / (S2[:, None] + lambda_)) * RTY

            Y_hat = R @ alpha_hat

            # "full fit" residuals for given alpha
            E = Y - Y_hat

            # diagonal of hat matrix
            diag_H = (R2 / (S2 + lambda_)).sum(1)

            # loocv residuals
            E_loocv = E / (1 - diag_H[:, None]).clip(EPS)

            # difference between overall residuals and loocv residuals
            delta = E_loocv - E

            # loocv predictions
            Y_loocv = Y_hat - delta

            result = minimize(
                fun=_log_loss,
                x0=1.0,
                args=(Y, Y_loocv, target_mean),
                method="BFGS",
                jac="2-point",
            )
            # use of Y_hat in place of Y_loocv in minimize gives "naive scaling"

            nll = result.fun

            if nll < best_loss:
                best_loss = nll
                calibration_scale = np.float32(result.x.item())
                self.lambda_ = lambda_
                alpha_hat_best = alpha_hat
                y_loocv_best = Y_loocv

        self.scale_ = calibration_scale
        self.lambda_ = np.float32(self.lambda_)
        reference_coef = self.scale_ * (V @ alpha_hat_best)
        self.intercept_ = target_mean + reference_coef[0]
        self.coef_ = np.zeros(
            (len(self.classes_), self.n_atts_), dtype=reference_coef.dtype
        )
        self.coef_[:, ~self.mask_] = reference_coef[1:].T
        self.best_loss_ = best_loss
        # calibrated leave-one-out probabilities at the selected ridge parameter
        P = _softmax(calibration_scale * y_loocv_best + target_mean)
        self.loo_proba_ = P
        self.loo_accuracy_ = float(
            np.mean(self.label_binarizer_.classes_[P.argmax(1)] == np.asarray(y))
        )
        return self
