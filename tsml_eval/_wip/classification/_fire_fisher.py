"""July FIRE with PULSAR's supervised Fisher feature selection.

After the constant-feature filter, every column of the shared interval matrix is
scored by the Fisher ratio PULSAR uses (between-class over within-class dispersion,
class sizes as weights, sample variance within classes) and only the top
``feature_selection_percentage`` per cent are passed to the heads. In the July
PULSAR ablation, removing this step cost 0.5 points on UCR 112.

PULSAR always keeps its coarsest pooled features and selects among the rest; FIRE
has no pooling hierarchy, so every column is a candidate.
"""

__maintainer__ = ["TonyBagnall"]
__all__ = ["FIREFisher", "fisher_scores"]

import numpy as np

from tsml_eval._wip.classification._fire import FIRE


def fisher_scores(X, y):
    """Fisher class-separation score of each column, as in PULSAR."""
    X = np.asarray(X, dtype=np.float64)
    overall_mean = X.mean(axis=0)
    between = np.zeros(X.shape[1])
    within = np.zeros(X.shape[1])
    for label in np.unique(y):
        values = X[y == label]
        n = values.shape[0]
        std = values.std(axis=0, ddof=1) if n > 1 else np.full(X.shape[1], 1e-5)
        std = np.maximum(std, 1e-4)
        between += n * np.square(values.mean(axis=0) - overall_mean)
        within += n * np.square(std)
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = between / within
    scores[~np.isfinite(scores)] = 0.0
    return scores


class FIREFisher(FIRE):
    """FIRE with Fisher feature selection before the heads.

    Parameters
    ----------
    feature_selection_percentage : float, default=40
        Percentage of the non-constant columns kept, ranked by Fisher score
        (PULSAR's default is 40).
    **kwargs
        Passed to FIRE.
    """

    def __init__(
        self,
        feature_selection_percentage=40,
        features="minimal",
        heads=("extratrees", "ridge"),
        min_interval_length=3,
        max_interval_depth=6,
        max_interval_prop=0.5,
        representations=("base", "diff1", "periodogram"),
        drop_constant=True,
        n_estimators=200,
        max_features=0.1,
        train_estimate=False,
        class_weight=None,
        whole_series=False,
        dilated_intervals=False,
        wide_dilated_intervals=False,
        dyadic_partitions=False,
        pulsar_head=False,
        local_series=0,
        length_floor=None,
        uniform_positions=False,
        dilation_scheme="pulsar",
        exclude_features=(),
        random_state=None,
        n_jobs=1,
    ):
        self.feature_selection_percentage = feature_selection_percentage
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
            train_estimate=train_estimate,
            class_weight=class_weight,
            whole_series=whole_series,
            dilated_intervals=dilated_intervals,
            wide_dilated_intervals=wide_dilated_intervals,
            dyadic_partitions=dyadic_partitions,
            pulsar_head=pulsar_head,
            local_series=local_series,
            length_floor=length_floor,
            uniform_positions=uniform_positions,
            dilation_scheme=dilation_scheme,
            exclude_features=exclude_features,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def _fit_head(self, name, Xk, y):
        # the first head triggers the selection; the mask is narrowed in place so
        # _transform_kept (used at predict time) applies it too
        if not getattr(self, "_selected_", False):
            self._select(Xk, y)
        return super()._fit_head(name, Xk[:, self._sel_in_kept_], y)

    def _select(self, Xk, y):
        if not 0 < self.feature_selection_percentage <= 100:
            raise ValueError("feature_selection_percentage must be in (0, 100]")
        scores = fisher_scores(Xk, np.asarray(y))
        n_keep = max(1, int(Xk.shape[1] * self.feature_selection_percentage / 100))
        top = np.sort(np.argsort(scores, kind="stable")[-n_keep:])
        self._sel_in_kept_ = top
        self.feature_selection_scores_ = scores
        kept = np.flatnonzero(self._keep_cols_)
        mask = np.zeros_like(self._keep_cols_)
        mask[kept[top]] = True
        self._final_keep_ = mask
        self._selected_ = True

    def _fit(self, X, y):
        self._selected_ = False
        super()._fit(X, y)
        self._keep_cols_ = self._final_keep_
        self.n_features_used_ = int(self._keep_cols_.sum())
        return self

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        return {"max_interval_depth": 2, "n_estimators": 5}
