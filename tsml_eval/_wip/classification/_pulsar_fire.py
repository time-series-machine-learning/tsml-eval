"""PULSAR with FIRE's interval features added to its Fisher candidate pool.

A diagnostic for whether FIRE's features add anything PULSAR's do not already
capture. PULSAR is unchanged; FIRE's shared interval block (random contiguous
intervals, one whole-series interval and a set of dilated intervals per
representation, the 14-feature minimal pool with banded catch22, as in the best FIRE
so far) is computed per series and appended to PULSAR's candidate columns. Fisher
selection then keeps ``feature_selection_percentage`` of the joint pool, and PULSAR's
calibrated ExtraTrees and Ridge heads are fitted on the result.
"""

__maintainer__ = ["TonyBagnall"]
__all__ = ["PULSARFIRE"]

import numpy as np

from tsml_eval._wip.classification._pulsar import PULSARClassifier
from tsml_eval._wip.classification._shared_interval_transform import (
    SharedIntervalTransform,
)


class PULSARFIRE(PULSARClassifier):
    """PULSAR whose Fisher candidates also include FIRE's interval features.

    Parameters
    ----------
    fire_representations : tuple of str, default=("base", "hlocal", "periodogram")
        Representations for the FIRE block.
    fire_whole_series : bool, default=True
        Add one whole-series interval per representation to the FIRE block.
    fire_dilated_intervals : bool, default=True
        Add a set of dilated intervals per representation to the FIRE block.
    fire_max_interval_depth : int, default=6
        Sets the FIRE interval count per representation (QUANT's dyadic grid size).
    **kwargs
        Passed to PULSARClassifier.
    """

    def __init__(
        self,
        fire_representations=("base", "hlocal", "periodogram"),
        fire_whole_series=True,
        fire_dilated_intervals=True,
        fire_max_interval_depth=6,
        representations=None,
        interval_lengths=(7, 9, 11),
        max_dilation=16,
        local_statistics=None,
        pooling_operators=None,
        hierarchical_depth=4,
        n_random_pooling_operators=6,
        feature_selection_percentage=40,
        classifiers=("ridge", "extra_trees"),
        n_estimators=50,
        n_jobs=1,
        random_state=None,
    ):
        self.fire_representations = fire_representations
        self.fire_whole_series = fire_whole_series
        self.fire_dilated_intervals = fire_dilated_intervals
        self.fire_max_interval_depth = fire_max_interval_depth
        super().__init__(
            representations=representations,
            interval_lengths=interval_lengths,
            max_dilation=max_dilation,
            local_statistics=local_statistics,
            pooling_operators=pooling_operators,
            hierarchical_depth=hierarchical_depth,
            n_random_pooling_operators=n_random_pooling_operators,
            feature_selection_percentage=feature_selection_percentage,
            classifiers=classifiers,
            n_estimators=n_estimators,
            n_jobs=n_jobs,
            random_state=random_state,
        )

    def _feature_transform(self, X, fitting):
        """PULSAR's global and candidate features, FIRE's block appended."""
        global_features, candidates, stage_times = super()._feature_transform(
            X, fitting
        )
        if fitting:
            self._fire_transform = SharedIntervalTransform(
                features="minimal",
                interval_scheme="random",
                max_depth=self.fire_max_interval_depth,
                banded=True,
                representations=tuple(self.fire_representations),
                whole_series=self.fire_whole_series,
                dilated_intervals=self.fire_dilated_intervals,
                random_state=self.random_state,
            )
            fire = self._fire_transform.fit_transform(X)
            self.n_fire_features_ = fire.shape[1]
            self.candidate_feature_metadata_ = self.candidate_feature_metadata_ + tuple(
                ("fire",) + tuple(meta) for meta in self._fire_transform.column_meta_
            )
        else:
            fire = self._fire_transform.transform(X)
        fire = np.nan_to_num(fire, nan=0.0, posinf=0.0, neginf=0.0)
        candidates = np.hstack((candidates, fire.astype(candidates.dtype, copy=False)))
        return global_features, candidates, stage_times

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        """Return a small parameter set for estimator checks."""
        params = super()._get_test_params(parameter_set)
        return {**params, "fire_max_interval_depth": 2}
