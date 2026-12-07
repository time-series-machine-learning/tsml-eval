"""Work-in-progress classification estimators.

The July FIRE family (FIRE, SharedDrCIF and the shared interval transform) is
copied unchanged from ajb/drcif as the baseline for the FIRE redesign.
"""

__all__ = ["SharedDrCIF", "FIRE", "FIRECalibrated"]

from tsml_eval._wip.classification._fire import FIRE
from tsml_eval._wip.classification._fire_calibrated import FIRECalibrated
from tsml_eval._wip.classification._shared_drcif import SharedDrCIF
