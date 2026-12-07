"""FIRE with sigmoid-calibrated heads, as PULSAR calibrates its heads.

The July FIRE averages an ExtraTrees head with a Ridge head whose decision
function is converted to probabilities by a softmax. On 111 UCR problems the
Ridge head added nothing (FIRE vs FIRE-et, p=0.66), whereas in PULSAR the same
pair of heads is worth about 0.8 percentage points. PULSAR wraps each head in a
sigmoid (Platt) CalibratedClassifierCV before averaging. This class changes only
that: the transform, feature pool and head definitions are FIRE's, unchanged.
"""

__maintainer__ = ["TonyBagnall"]
__all__ = ["FIRECalibrated"]

import numpy as np
from aeon.base._base import _clone_estimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import RidgeClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tsml_eval._wip.classification._fire import FIRE


class FIRECalibrated(FIRE):
    """FIRE whose heads are Platt-calibrated before their probabilities are averaged.

    Calibration follows PULSAR. When every class has at least ``calibration_cv``
    training cases, each head is wrapped in a sigmoid ``CalibratedClassifierCV``
    with that many folds, which fits one copy of the head per fold and averages
    their calibrated probabilities. With fewer cases in the smallest class but at
    least two, the head is fitted on all the data and a sigmoid is fitted on top of
    it with as many folds as the smallest class has cases. With a singleton class
    the head is left uncalibrated.

    Parameters
    ----------
    calibration_cv : int, default=5
        Number of calibration folds when every class has at least this many cases.
    **kwargs
        Passed to FIRE; see FIRE for the transform and head parameters.

    Notes
    -----
    The out-of-bag train estimate inherited from FIRE needs the bagged ExtraTrees
    head itself, so ``train_estimate=True`` is not supported here.
    """

    def __init__(
        self,
        calibration_cv=5,
        features="minimal",
        heads=("extratrees", "ridge"),
        min_interval_length=3,
        max_interval_depth=6,
        max_interval_prop=0.5,
        representations=("base", "diff1", "periodogram"),
        drop_constant=True,
        n_estimators=200,
        max_features=0.1,
        class_weight=None,
        random_state=None,
        n_jobs=1,
    ):
        self.calibration_cv = calibration_cv
        super().__init__(
            features=features,
            heads=heads,
            min_interval_length=min_interval_length,
            max_interval_depth=max_interval_depth,
            max_interval_prop=max_interval_prop,
            representations=representations,
            drop_constant=drop_constant,
            n_estimators=n_estimators,
            max_features=max_features,
            train_estimate=False,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def _unfitted_head(self, name):
        """Build one of FIRE's heads, unfitted, exactly as FIRE defines it."""
        if name == "extratrees":
            return _clone_estimator(self._default_estimator(), self.random_state)
        if name == "ridge":
            return make_pipeline(
                StandardScaler(), RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
            )
        raise ValueError(f"Unknown head '{name}'")

    def _fit_head(self, name, Xk, y):
        """Fit one FIRE head with sigmoid calibration, as PULSAR does.

        The calibrator reads the Ridge head's raw decision function and the
        ExtraTrees head's probabilities, as in PULSAR.
        """
        min_count = int(np.min(np.unique(y, return_counts=True)[1]))
        if min_count >= self.calibration_cv:
            calibrated = CalibratedClassifierCV(
                estimator=self._unfitted_head(name),
                method="sigmoid",
                cv=self.calibration_cv,
            )
            calibrated.fit(Xk, y)
            return calibrated

        fitted = self._unfitted_head(name).fit(Xk, y)
        if min_count >= 2:
            calibrated = CalibratedClassifierCV(
                estimator=FrozenEstimator(fitted), method="sigmoid", cv=min_count
            )
            calibrated.fit(Xk, y)
            return calibrated
        return fitted

    def _fit(self, X, y):
        super()._fit(X, y)
        # the calibrated heads have no oob_decision_function_, so FIRE's
        # _estimator alias would mislead the inherited train-estimate code
        self._estimator = None
        return self
