"""Linear, kernel and neural network heads with probabilities.

These are candidate members of a head ensemble with Rotation Forest on the
saved C1 features. Every head standardises the features on its training cases
and predicts class probabilities. fit_predict_proba also returns train
probabilities for CAWPE weighting, after fitting on all cases, so the fitted
head does not depend on whether a train estimate is asked for. The estimate is
leave-one-out for the prevalidated ridge, free from its fit, and stratified
k-fold cross-validation for the others. The tuned RBF SVM chooses C and gamma
once on all training cases and keeps them in the folds, so its estimate is a
little optimistic.

PrevalidatedRidge is adapted from aeon's PrevalidatedRidgeClassifier (BSD-3,
see LICENSE.aeon) as of aeon 5ee233370, which fixes the calibration loss to use
the uncentred targets. The aeon commit pinned on Hali (276368489) predates that
fix.
"""

__all__ = ["ColumnSliceHead", "PrevalidatedRidge", "ProbabilityHead", "VoteHead"]

import warnings
from numbers import Integral

import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import RidgeClassifierCV
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelBinarizer, StandardScaler
from sklearn.svm import SVC

EPS = np.finfo(np.float32).eps
LOG_EPS = np.log(EPS)
KINDS = ("ridge-preval", "ridge-platt", "linear-svm", "rbf-svm", "mlp")
# RBF SVM grid: C, and gamma as multiples of scikit-learn's "scale" value.
RBF_C = (0.1, 1.0, 10.0, 100.0)
RBF_GAMMA = (0.1, 1.0, 10.0)


def _softmax(X):
    exp_X = np.exp(X.clip(LOG_EPS, -LOG_EPS))
    return exp_X / np.sum(exp_X, axis=-1, keepdims=True)


def _log_loss(c, Y, Y_loocv, B0):
    P = _softmax(c * Y_loocv + B0)
    return -np.log((Y * P).max(1)).sum()


class PrevalidatedRidge(ClassifierMixin, BaseEstimator):
    """Ridge regression on +/-1 class targets with a calibrated softmax.

    The ridge parameter and the softmax scale are chosen by the leave-one-out
    log loss, computed in closed form (Dempster, Webb and Schmidt, 2024,
    arXiv:2401.15610). Expects standardised features; features with standard
    deviation below 1e-6 are dropped.

    Attributes
    ----------
    loo_proba_ : np.ndarray
        Leave-one-out probabilities of the training cases for the chosen ridge
        parameter and scale.
    """

    def __init__(self, lambdas=None):
        self.lambdas = lambdas

    def fit(self, X, y):
        """Fit, choosing the ridge parameter and scale by leave-one-out loss."""
        X = np.asarray(X, dtype=np.float32)
        lambdas = (
            np.logspace(-3, 3, 10)
            if self.lambdas is None
            else np.asarray(self.lambdas, dtype=float).reshape(-1)
        ).astype(np.float32)
        if lambdas.size == 0 or not np.all(np.isfinite(lambdas) & (lambdas > 0)):
            raise ValueError("lambdas must be positive and finite")
        self.n_atts_ = X.shape[1]
        self.mask_ = X.std(0) < 1e-6
        X = np.hstack((np.ones((X.shape[0], 1), dtype=np.float32), X[:, ~self.mask_]))
        n, p = X.shape
        self.label_binarizer_ = LabelBinarizer(neg_label=-1)
        Y = self.label_binarizer_.fit_transform(y).astype(np.float32)
        self.classes_ = self.label_binarizer_.classes_
        if Y.shape[-1] == 1:
            Y = np.hstack((-Y, Y))
        Y_signed = Y
        target_mean = Y.mean(0)
        Y = Y - target_mean
        if n >= p:
            S2, V = np.linalg.eigh(X.T @ X)
            S2 = S2.clip(EPS)
            S = np.sqrt(S2)
            U = (X @ V) * (1 / S)
        else:
            S2, U = np.linalg.eigh(X @ X.T)
            S2 = S2.clip(EPS)
            S = np.sqrt(S2)
            V = (X.T @ U) * (1 / S)
        R = U * S
        R2 = R**2
        RTY = R.T @ Y
        best_loss = np.inf
        for lambda_ in lambdas:
            alpha_hat = (1 / (S2[:, None] + lambda_)) * RTY
            Y_hat = R @ alpha_hat
            E = Y - Y_hat
            diag_H = (R2 / (S2 + lambda_)).sum(1)
            Y_loocv = Y_hat - (E / (1 - diag_H[:, None]).clip(EPS) - E)
            result = minimize(
                fun=_log_loss,
                x0=1.0,
                args=(Y_signed, Y_loocv, target_mean),
                method="BFGS",
                jac="2-point",
            )
            if result.fun < best_loss:
                best_loss = result.fun
                self.scale_ = np.float32(result.x.item())
                self.lambda_ = np.float32(lambda_)
                best_alpha, best_loocv = alpha_hat, Y_loocv
        coef = self.scale_ * (V @ best_alpha)
        self.intercept_ = target_mean + coef[0]
        self.coef_ = np.zeros((len(self.classes_), self.n_atts_), dtype=coef.dtype)
        self.coef_[:, ~self.mask_] = coef[1:].T
        # Softmax in float64 so the rows sum to one at results-file precision.
        self.loo_proba_ = _softmax(
            (self.scale_ * best_loocv + target_mean).astype(np.float64)
        )
        self.best_loss_ = float(best_loss)
        return self

    def predict_proba(self, X):
        """Softmax of the scaled ridge outputs."""
        X = np.asarray(X, dtype=np.float32)
        return _softmax((X @ self.coef_.T + self.intercept_).astype(np.float64))

    def predict(self, X):
        """The most probable class."""
        return self.classes_[self.predict_proba(X).argmax(1)]


def _folds(codes, n_folds, seed):
    """Stratified folds, fewer when a class has fewer cases than n_folds."""
    counts = np.bincount(codes)
    k = int(min(n_folds, max(2, counts[counts > 0].min()), len(codes)))
    splitter = StratifiedKFold(k, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        # A class with one case cannot be in every fold.
        warnings.simplefilter("ignore", UserWarning)
        return list(splitter.split(np.zeros((len(codes), 1)), codes))


class ProbabilityHead(ClassifierMixin, BaseEstimator):
    """Standardised features, then one probabilistic classifier.

    Parameters
    ----------
    kind : {"ridge-preval", "ridge-platt", "linear-svm", "rbf-svm", "mlp"}
        "ridge-preval" is PrevalidatedRidge. "ridge-platt" is scikit-learn's
        RidgeClassifierCV with Platt (sigmoid) calibration by
        CalibratedClassifierCV. "linear-svm" is SVC with a linear kernel and
        C=1; "rbf-svm" chooses C from RBF_C and gamma from RBF_GAMMA times
        "scale" by cross-validated accuracy. Both SVMs use libsvm's Platt
        probabilities. "mlp" is MLPClassifier with one hidden layer of 128.
    n_folds : int, default=5
        Folds for the train estimate, the RBF search and Platt calibration of
        the ridge, reduced when the smallest class is smaller.
    random_state : int or None, default=None
        Seed for folds, libsvm's probability folds and the MLP.
    rbf_params : dict or None, default=None
        Fixed C and gamma for "rbf-svm", skipping the search. The train
        estimate's fold heads use the full fit's choice.
    """

    def __init__(
        self, kind="ridge-preval", n_folds=5, random_state=None, rbf_params=None
    ):
        self.kind = kind
        self.n_folds = n_folds
        self.random_state = random_state
        self.rbf_params = rbf_params

    @property
    def train_estimate_kind(self):
        """How fit_predict_proba estimates train probabilities."""
        return "LOO" if self.kind == "ridge-preval" else f"{self.n_folds}-fold-CV"

    def _seed(self):
        rs = self.random_state
        if rs is None or isinstance(rs, Integral):
            return rs
        return int(rs.randint(np.iinfo(np.int32).max))

    def fit(self, X, y):
        """Standardise and fit."""
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if not isinstance(self.n_folds, Integral) or self.n_folds < 2:
            raise ValueError("n_folds must be an integer of at least 2")
        X = np.asarray(X, dtype=np.float64)
        self.classes_, codes = np.unique(np.asarray(y), return_inverse=True)
        self.seed_ = self._seed()
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.model_ = self._fit_model(Z, codes)
        return self

    def _fit_model(self, Z, codes):
        seed = self.seed_
        if len(self.classes_) == 1:
            self.prior_ = np.ones(1)
            return None
        if self.kind == "ridge-preval":
            return PrevalidatedRidge().fit(Z, codes)
        if self.kind == "ridge-platt":
            ridge = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
            return CalibratedClassifierCV(
                ridge, method="sigmoid", cv=_folds(codes, self.n_folds, seed)
            ).fit(Z, codes)
        if self.kind == "linear-svm":
            return SVC(kernel="linear", C=1.0, probability=True, random_state=seed).fit(
                Z, codes
            )
        if self.kind == "rbf-svm":
            params = self.rbf_params
            if params is None:
                scale = 1.0 / (Z.shape[1] * max(Z.var(), EPS))
                search = GridSearchCV(
                    SVC(kernel="rbf"),
                    {"C": list(RBF_C), "gamma": [g * scale for g in RBF_GAMMA]},
                    scoring="accuracy",
                    cv=_folds(codes, self.n_folds, seed),
                    refit=False,
                    n_jobs=1,
                ).fit(Z, codes)
                params = search.best_params_
                self.search_score_ = float(search.best_score_)
            self.best_params_ = dict(params)
            return SVC(kernel="rbf", probability=True, random_state=seed, **params).fit(
                Z, codes
            )
        return MLPClassifier(
            hidden_layer_sizes=(128,), max_iter=500, random_state=seed
        ).fit(Z, codes)

    def predict_proba(self, X):
        """Class probabilities, one column per training class."""
        Z = self.scaler_.transform(np.asarray(X, dtype=np.float64))
        out = np.zeros((Z.shape[0], len(self.classes_)))
        if self.model_ is None:
            out[:] = self.prior_
            return out
        # Columns follow the codes seen in training, which are all classes.
        out[:, self.model_.classes_] = self.model_.predict_proba(Z)
        return out

    def predict(self, X):
        """The most probable class."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def fit_predict_proba(self, X, y):
        """Fit on all cases and return train probabilities for weighting."""
        X = np.asarray(X, dtype=np.float64)
        self.fit(X, y)
        codes = np.searchsorted(self.classes_, np.asarray(y))
        k = len(self.classes_)
        if self.model_ is None:
            return np.ones((len(codes), 1))
        if self.kind == "ridge-preval":
            out = np.zeros((len(codes), k))
            out[:, self.model_.classes_] = self.model_.loo_proba_
            return out
        params = self.get_params()
        if self.kind == "rbf-svm":
            params["rbf_params"] = self.best_params_
        out = np.zeros((len(codes), k))
        for train, test in _folds(codes, self.n_folds, self.seed_):
            head = ProbabilityHead(**params).fit(X[train], codes[train])
            out[np.ix_(test, head.classes_)] = head.predict_proba(X[test])
        return out


class VoteHead(ClassifierMixin, BaseEstimator):
    """Straight vote: the mean of the members' class probabilities.

    Parameters
    ----------
    estimators : list of estimators
        Members with fit, predict_proba and fit_predict_proba, each seeded
        already. Each is cloned before fitting, keeping its seed.
    """

    def __init__(self, estimators=None):
        self.estimators = estimators

    @property
    def train_estimate_kind(self):
        """fit_predict_proba averages the members' own train estimates."""
        return "MemberMean"

    def _members(self, y):
        if not self.estimators:
            raise ValueError("estimators must hold at least one member")
        self.classes_ = np.unique(np.asarray(y))
        self.estimators_ = [clone(e) for e in self.estimators]
        return self.estimators_

    def _mean(self, probabilities):
        out = np.zeros_like(probabilities[0], dtype=np.float64)
        for p in probabilities:
            out += p / p.sum(axis=1, keepdims=True)
        return out / len(probabilities)

    def fit(self, X, y):
        """Fit every member on all cases."""
        for member in self._members(y):
            member.fit(X, y)
        self._check_classes()
        return self

    def fit_predict_proba(self, X, y):
        """Fit every member and return the mean of their train estimates."""
        train = [m.fit_predict_proba(X, y) for m in self._members(y)]
        self._check_classes()
        return self._mean(train)

    def _check_classes(self):
        for member in self.estimators_:
            if not np.array_equal(member.classes_, self.classes_):
                raise ValueError("members disagree on the classes")

    def predict_proba(self, X):
        """Mean of the members' probabilities, each row normalised first."""
        return self._mean([m.predict_proba(X) for m in self.estimators_])

    def predict(self, X):
        """The most probable class."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class ColumnSliceHead(ClassifierMixin, BaseEstimator):
    """Wrap a head so it sees only the leading `stop` feature columns."""

    def __init__(self, estimator=None, stop=None):
        self.estimator = estimator
        self.stop = stop

    @property
    def train_estimate_kind(self):
        return getattr(self.estimator, "train_estimate_kind", "OOB")

    def _slice(self, X):
        return X if self.stop is None else X[:, : self.stop]

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(self._slice(X), y)
        self.classes_ = self.estimator_.classes_
        return self

    def fit_predict_proba(self, X, y):
        self.estimator_ = clone(self.estimator)
        proba = self.estimator_.fit_predict_proba(self._slice(X), y)
        self.classes_ = self.estimator_.classes_
        return proba

    def predict_proba(self, X):
        return self.estimator_.predict_proba(self._slice(X))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
