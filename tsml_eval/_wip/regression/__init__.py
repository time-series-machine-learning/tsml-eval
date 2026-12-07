"""Work-in-progress regression estimators."""

__all__ = ["SharedDrCIFRegressor", "FIRERegressor", "FIRERegressorClipped"]

from tsml_eval._wip.regression._fire_regressor import FIRERegressor
from tsml_eval._wip.regression._fire_regressor_clipped import FIRERegressorClipped
from tsml_eval._wip.regression._shared_drcif_regressor import SharedDrCIFRegressor
