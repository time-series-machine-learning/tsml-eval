"""Channel and series-length reduction in front of HC2 components."""

__all__ = ["GEARComponentClassifier", "GuardedMultiAxisReducer", "make_gear_reducer"]

from tsml_eval.estimators.classification.channel_reduction._gear_component import (
    GEARComponentClassifier,
    make_gear_reducer,
)
from tsml_eval.estimators.classification.channel_reduction._guarded_multiaxis import (
    GuardedMultiAxisReducer,
)
