"""The target transform of STRIDER-YeoJohnson, for any other regressor."""

__all__ = ["YeoJohnsonTargetRegressor"]

import numpy as np
from aeon.regression.base import BaseRegressor
from sklearn.base import clone

from tsml_eval.estimators.regression._sklearn import SklearnToAeonRegressor

from ._strider_regressor import _YeoJohnson


class YeoJohnsonTargetRegressor(BaseRegressor):
    """Fit a regressor to the Yeo-Johnson transform of the target.

    Predictions are limited to the range of the transformed training targets, then
    converted back. STRIDER limits only its ridge, as its forest cannot leave the
    range; here the regressor's own prediction is all there is to limit.

    Parameters
    ----------
    regressor : BaseRegressor or scikit-learn regressor
        The regressor to fit, on a clone. A scikit-learn one gets the channels joined
        into one series, as in run_regression_experiment.
    """

    _tags = {"X_inner_type": ["numpy3D", "np-list"]}

    def __init__(self, regressor):
        self.regressor = regressor
        super().__init__()
        inner = self._aeon_regressor()
        names = ("multivariate", "unequal_length", "missing_values", "multithreading")
        tags = [f"capability:{name}" for name in names]
        self.set_tags(**{tag: inner.get_tag(tag, False, False) for tag in tags})

    def _aeon_regressor(self):
        """Return an unfitted regressor that takes collections of series."""
        if isinstance(self.regressor, BaseRegressor):
            return clone(self.regressor)
        return SklearnToAeonRegressor(
            regressor=self.regressor,
            pad_unequal=True,
            concatenate_channels=True,
            random_state=getattr(self.regressor, "random_state", None),
        )

    def _fit(self, X, y):
        """Transform the target and fit."""
        self.regressor_ = self._aeon_regressor()
        self.range_ = float(y.min()), float(y.max())
        self.target_ = None
        if self.range_[0] < self.range_[1]:
            self.target_ = _YeoJohnson().fit(y)
            y = self.target_.transform(y)
        self.fitted_range_ = float(y.min()), float(y.max())
        self.regressor_.fit(X, y)
        return self

    def _predict(self, X):
        """Predict on the transformed scale and convert back."""
        prediction = np.clip(self.regressor_.predict(X), *self.fitted_range_)
        if self.target_ is not None:
            prediction = np.clip(self.target_.inverse(prediction), *self.range_)
        return prediction
