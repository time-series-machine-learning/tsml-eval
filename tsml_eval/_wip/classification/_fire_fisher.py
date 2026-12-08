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
__all__ = ["FIREFisher", "fisher_scores", "explained_variance_scores"]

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


def explained_variance_scores(X, y, rank=False, regression=None):
    """Share of each column's variance explained by the target, in [0, 1].

    For class labels this is the correlation ratio eta^2 = SSB / SST, a monotone
    function of the one-way ANOVA F statistic, so it ranks columns as PULSAR's
    Fisher score does apart from Fisher's 1e-4 within-class floor. For a numeric
    target (``regression=True``) it is r^2, the squared Pearson correlation, a
    monotone function of the regression F statistic, so the same rule selects
    features for regression. With ``rank=True`` the columns (and a numeric target)
    are rank transformed first: eta^2 on ranks is monotone in the Kruskal-Wallis
    H statistic, r^2 on ranks is the squared Spearman correlation. Constant
    columns score 0. Costs O(n p), plus O(n log n) per column for ranks.

    ``regression=None`` treats a float target with more than 20 distinct values
    as numeric.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if regression is None:
        regression = (
            np.issubdtype(y.dtype, np.floating) and np.unique(y).shape[0] > 20
        )
    if rank:
        from scipy.stats import rankdata

        X = rankdata(X, axis=0)
        if regression:
            y = rankdata(y)
    centred = X - X.mean(axis=0)
    sst = np.square(centred).sum(axis=0)
    if regression:
        t = np.asarray(y, dtype=np.float64)
        t = t - t.mean()
        cov = t @ centred
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = np.square(cov) / (sst * np.square(t).sum())
    else:
        ssb = np.zeros(X.shape[1])
        for label in np.unique(y):
            rows = centred[y == label]
            ssb += rows.shape[0] * np.square(rows.mean(axis=0))
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = ssb / sst
    scores[~np.isfinite(scores)] = 0.0
    return np.clip(scores, 0.0, 1.0)


class FIREFisher(FIRE):
    """FIRE with Fisher feature selection before the heads.

    Parameters
    ----------
    feature_selection_percentage : float, default=40
        Percentage of the non-constant columns kept, ranked by Fisher score
        (PULSAR's default is 40).
    selection_score : {"fisher", "eta2", "eta2rank"}, default="fisher"
        Column score: PULSAR's Fisher ratio, the share of variance explained by
        the target (eta^2, which generalises to r^2 for regression), or the same on
        ranks (Kruskal-Wallis / Spearman). See explained_variance_scores.
    interval_selection_percentage : float or None, default=None
        If set, prune intervals instead of features: score each interval by its
        best column's ``selection_score``, keep this percentage of intervals with
        all their columns (``feature_selection_percentage`` is then unused), and
        shrink the transform so prediction computes only the kept intervals.
    **kwargs
        Passed to FIRE.
    """

    def __init__(
        self,
        feature_selection_percentage=40,
        selection_score="fisher",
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
        head_weighting="equal",
        interval_multiplier=1,
        interval_selection_percentage=None,
        covariance_block=False,
        random_state=None,
        n_jobs=1,
    ):
        self.feature_selection_percentage = feature_selection_percentage
        self.selection_score = selection_score
        self.interval_selection_percentage = interval_selection_percentage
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
            head_weighting=head_weighting,
            interval_multiplier=interval_multiplier,
            covariance_block=covariance_block,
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
        if self.selection_score == "fisher":
            scores = fisher_scores(Xk, np.asarray(y))
        elif self.selection_score in ("eta2", "eta2rank"):
            scores = explained_variance_scores(
                Xk,
                np.asarray(y),
                rank=self.selection_score == "eta2rank",
                regression=False,
            )
        else:
            raise ValueError(
                f"Unknown selection_score {self.selection_score!r}, valid: "
                "'fisher', 'eta2', 'eta2rank'"
            )
        if self.interval_selection_percentage is not None:
            self._select_intervals(scores)
            return
        n_keep = max(1, int(Xk.shape[1] * self.feature_selection_percentage / 100))
        top = np.sort(np.argsort(scores, kind="stable")[-n_keep:])
        self._sel_in_kept_ = top
        self.feature_selection_scores_ = scores
        kept = np.flatnonzero(self._keep_cols_)
        mask = np.zeros_like(self._keep_cols_)
        mask[kept[top]] = True
        self._final_keep_ = mask
        self._selected_ = True

    def _select_intervals(self, scores):
        """Keep the best intervals (by their best column's score), all columns."""
        if not 0 < self.interval_selection_percentage <= 100:
            raise ValueError("interval_selection_percentage must be in (0, 100]")
        kept = np.flatnonzero(self._keep_cols_)
        meta = self._transformer.column_meta_
        best = {}
        for col, score in zip(kept, scores):
            key = (meta[col][0], meta[col][1])
            if score > best.get(key, -np.inf):
                best[key] = score
        keys = sorted(best, key=best.get, reverse=True)
        n_keep = max(1, int(len(keys) * self.interval_selection_percentage / 100))
        self._kept_intervals_ = set(keys[:n_keep])
        in_kept = np.array(
            [(meta[c][0], meta[c][1]) in self._kept_intervals_ for c in kept]
        )
        self._sel_in_kept_ = np.flatnonzero(in_kept)
        self.feature_selection_scores_ = scores
        self.n_intervals_scored_ = len(keys)
        mask = np.zeros_like(self._keep_cols_)
        mask[kept[in_kept]] = True
        self._final_keep_ = mask
        self._selected_ = True

    def _fit(self, X, y):
        self._selected_ = False
        super()._fit(X, y)
        self._keep_cols_ = self._final_keep_
        if self.interval_selection_percentage is not None:
            # shrink the transform to the kept intervals so prediction computes
            # only those; the kept columns keep their order
            old_cols = self._transformer.restrict_intervals(self._kept_intervals_)
            self._keep_cols_ = self._final_keep_[old_cols]
        self.n_features_used_ = int(self._keep_cols_.sum())
        return self

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        return {"max_interval_depth": 2, "n_estimators": 5}
