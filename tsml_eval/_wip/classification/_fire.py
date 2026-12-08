"""FIRE: Fast Interval Representation Ensemble.

The consolidated successor to DrCIF. It keeps DrCIF's three representations
(base series, first differences, periodogram) and its random interval-length
model, but replaces the per-tree interval forest with a shared-transform
architecture and an extensible ensemble of classifier heads.

Transform (computed ONCE, not per tree):
  * random-length CONTIGUOUS intervals drawn once (no dilation — dilation is a
    receptive-field/convolutional idea off-paradigm for interval classifiers,
    and it was accuracy-neutral in testing);
  * length-gating: short intervals skip catch22 features degenerate at that
    length;
  * a lean 14-feature pool (7 summary stats + 2 order-aware PULSAR stats + the 5
    cheap high-importance catch22 features);
  * a constant-feature filter before the heads.

Heads (averaged): an ExtraTreesClassifier and a scaled Ridge
(StandardScaler + RidgeClassifierCV, decision function softmax-converted to
probabilities). The PULSAR ablation showed the Ridge/ExtraTrees pair adds ~0.8%
over ExtraTrees alone. The ``heads`` list is the extension point: further heads
can be appended and are averaged with equal weight.
"""

__maintainer__ = ["TonyBagnall"]
__all__ = ["FIRE"]

import time

import numpy as np
from sklearn.linear_model import RidgeClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aeon.base._base import _clone_estimator
from aeon.utils.validation import check_n_jobs

from tsml_eval._wip.classification._shared_drcif import SharedDrCIF
from tsml_eval._wip.classification._shared_interval_transform import (
    SharedIntervalTransform,
)

_VALID_HEADS = ("extratrees", "ridge", "pridge", "rotf", "tridge")


class FIRE(SharedDrCIF):
    """Fast Interval Representation Ensemble.

    Random dilated shared intervals on three representations, a lean feature
    pool, length gating and a constant-feature filter, classified by an
    averaged ensemble of heads (ExtraTrees + scaled Ridge by default). The
    settled architecture is fixed; the parameters below remain tunable. See
    SharedDrCIF for the transform parameter and attribute documentation.

    Parameters
    ----------
    features : "minimal", "drcif29" or "union35", default="minimal"
        Per-interval attribute pool. "minimal" is FIRE's lean 14-feature pool.
    heads : tuple of str, default=("extratrees", "ridge")
        Classifier heads to average, from {"extratrees", "ridge"}. Extension
        point for growing the ensemble.
    min_interval_length : int, default=3
        Minimum interval point count.
    max_interval_depth : int, default=6
        Maximum dyadic depth setting the shared interval count.
    max_interval_prop : float, default=0.5
        Maximum interval length as a proportion of series length.
    representations : tuple of str, default=("base", "diff1", "periodogram")
        Series representations to extract intervals from.
    drop_constant : bool, default=True
        Drop zero-variance columns before the heads.
    n_estimators : int, default=200
        Number of trees in the ExtraTrees head.
    max_features : float, default=0.1
        Per-split feature sampling fraction for the ExtraTrees head.
    train_estimate : bool, default=False
        If True, bag the ExtraTrees head for an out-of-bag train estimate (the
        train estimate uses the ExtraTrees head only, not the full ensemble).
    class_weight : dict, "balanced", "balanced_subsample" or None, default=None
        Class weights for the heads.
    whole_series : bool, default=False
        Add one interval covering the whole of each representation to the random
        ones, which never exceed ``max_interval_prop`` of the length.
    dilated_intervals : bool, default=False
        Add as many dilated intervals as contiguous ones to each representation,
        with PULSAR's power-of-two dilations from 2 to 16; the contiguous intervals
        are unchanged, so this roughly doubles the features.
    wide_dilated_intervals : bool, default=False
        Add a further set of dilated intervals with dilations 32 to 128 (those that
        leave room for ``min_interval_length`` points), from its own generator.
    dyadic_partitions : bool, default=False
        Add PULSAR's fixed dyadic partitions, depths 1 to 4 (30 intervals), to each
        representation, so features are also pooled over aligned regions.
    pulsar_head : bool, default=False
        Fit each head exactly as PULSAR does: wrapped in 5-fold sigmoid
        calibration when every class has at least 5 cases (a single fit with
        prefit calibration otherwise), Ridge on standardised features. Use with
        ``n_estimators=50`` for PULSAR's forest.
    local_series : int, default=0
        Receptive fields: per representation, sample this many PULSAR local
        statistic series (window 7, 9 or 11, dilation 1 to 16, one of PULSAR's 7
        statistics) and add each as a representation with 32 random intervals
        plus the whole series.
    length_floor : int or None, default=None
        If set, random and dilated intervals have at least this many points
        (capped at ``max_interval_prop`` of the representation length), so they
        clear the catch22 length gates; the interval count is unchanged.
    uniform_positions : bool, default=False
        Keep each random and dilated interval's length and dilation but redraw
        its position so every time point is equally likely to be covered (the
        DrCIF rule covers the middle about three times as often as the ends).
    dilation_scheme : {"pulsar", "located"}, default="pulsar"
        How the dilated set is drawn. "pulsar": a power-of-two dilation 2 to 16
        first, then length and start. "located": start and length by the DrCIF
        rule first, then an integer dilation uniform from 2 to the largest that
        fits from that start, uncapped.
    exclude_features : tuple of str, default=()
        Feature ablation: summary statistic function names or catch22 feature
        names to leave out of the pool.
    head_weighting : {"equal", "cawpe"}, default="equal"
        How head probabilities are combined. "equal" averages them. "cawpe"
        weights each head by its train accuracy to the fourth power (CAWPE):
        ExtraTrees' out-of-bag accuracy from a bootstrapped forest, which is then
        refitted on all cases without bootstrap for prediction, and the "pridge"
        head's leave-one-out accuracy. Not available with the "ridge" head.
    interval_multiplier : int, default=1
        Generate this many times the usual number of random and dilated
        intervals (for oversampling before supervised interval pruning).
    covariance_block : bool, default=False
        For multivariate input, append cross-channel coupling features (the
        off-diagonal of log OAS covariance on fixed intervals; CovarianceBlock in
        _fire_covariance.py) to the shared matrix before selection. Ignored for
        univariate input.

    Heads: "extratrees", "ridge" (standardised RidgeClassifierCV, softmax of the
    decision function), "pridge" (standardised prevalidated ridge, Dempster et
    al. 2024, with leave-one-out calibrated probabilities), "tridge" (the "ridge"
    head with a softmax temperature fitted on leave-one-out decisions) and "rotf" (rotation
    forest on a random 256-column subset per tree, RotationSubspaceForest).
    random_state : int, RandomState instance or None, default=None
        Seed for the intervals and heads.
    n_jobs : int, default=1
        Number of jobs for the ExtraTrees head.
    """

    def __init__(
        self,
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
        covariance_block=False,
        random_state=None,
        n_jobs=1,
    ):
        self.heads = heads
        self.whole_series = whole_series
        self.dilated_intervals = dilated_intervals
        self.wide_dilated_intervals = wide_dilated_intervals
        self.dyadic_partitions = dyadic_partitions
        self.pulsar_head = pulsar_head
        self.local_series = local_series
        self.length_floor = length_floor
        self.uniform_positions = uniform_positions
        self.dilation_scheme = dilation_scheme
        self.exclude_features = exclude_features
        self.head_weighting = head_weighting
        self.interval_multiplier = interval_multiplier
        self.covariance_block = covariance_block
        super().__init__(
            features=features,
            interval_scheme="random",
            min_interval_length=min_interval_length,
            max_interval_depth=max_interval_depth,
            max_interval_prop=max_interval_prop,
            banded=True,
            dilation=False,
            representations=representations,
            drop_constant=drop_constant,
            tree_type="extra",
            n_estimators=n_estimators,
            max_features=max_features,
            train_estimate=train_estimate,
            estimator=None,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def _fit_head(self, name, Xk, y):
        """Fit one classifier head on the (kept) feature matrix."""
        if self.pulsar_head:
            # PULSAR's own head code, so the heads match it exactly
            from tsml_eval._wip.classification._pulsar import PULSARClassifier

            if name not in _VALID_HEADS:
                raise ValueError(f"Unknown head '{name}', valid: {_VALID_HEADS}")
            if name == "ridge":
                scaler = StandardScaler().fit(Xk)
                est = PULSARClassifier._fit_classifier(self, name, scaler.transform(Xk), y)
                return make_pipeline(scaler, est)
            return PULSARClassifier._fit_classifier(self, name, Xk, y)
        if name == "extratrees":
            if self.head_weighting == "cawpe":
                # out-of-bag accuracy from a bootstrapped forest as the CAWPE
                # train estimate, then refit without bootstrap for prediction
                oob = _clone_estimator(self._default_estimator(), self.random_state)
                oob.set_params(bootstrap=True, oob_score=True)
                oob.fit(Xk, y)
                dec = np.nan_to_num(oob.oob_decision_function_)
                self._head_train_acc_[name] = float(
                    np.mean(oob.classes_[dec.argmax(axis=1)] == np.asarray(y))
                )
                seed = (
                    self.random_state + 1
                    if isinstance(self.random_state, (int, np.integer))
                    else self.random_state
                )
                est = _clone_estimator(self._default_estimator(), seed)
                est.set_params(bootstrap=False, oob_score=False)
                est.fit(Xk, y)
                return est
            est = _clone_estimator(self._default_estimator(), self.random_state)
            est.fit(Xk, y)
            return est
        if name == "rotf":
            # rotation forest on a random 256-column subset per tree
            from tsml_eval._wip.classification._rotation_subspace_forest import (
                RotationSubspaceForest,
            )

            if self.head_weighting == "cawpe":
                raise ValueError("cawpe weighting has no train estimate for 'rotf'")
            est = RotationSubspaceForest(
                n_estimators=self.n_estimators,
                random_state=self.random_state,
                n_jobs=self._n_jobs,
            )
            est.fit(Xk, y)
            return est
        if name == "pridge":
            # prevalidated ridge: ridge parameter by leave-one-out log loss and a
            # calibrated softmax, so it gives real probabilities
            from tsml_eval._wip.classification._prevalidated_ridge_loo import (
                PrevalidatedRidgeLOO,
            )

            scaler = StandardScaler().fit(Xk)
            est = PrevalidatedRidgeLOO().fit(scaler.transform(Xk), y)
            self._head_train_acc_[name] = est.loo_accuracy_
            return make_pipeline(scaler, est)
        if name == "tridge":
            # the same scaled RidgeClassifierCV, with a softmax temperature fitted
            # on its leave-one-out decisions (same labels, calibrated probabilities)
            from tsml_eval._wip.classification._tempered_ridge import (
                TemperedRidgeClassifierCV,
            )

            pipe = make_pipeline(StandardScaler(), TemperedRidgeClassifierCV())
            pipe.fit(Xk, y)
            return pipe
        if name == "ridge":
            # scaled Ridge; PULSAR's alpha grid
            pipe = make_pipeline(
                StandardScaler(),
                RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)),
            )
            pipe.fit(Xk, y)
            return pipe
        raise ValueError(f"Unknown head '{name}', valid: {_VALID_HEADS}")

    @staticmethod
    def _head_proba(head, Xk):
        """Probabilities from a head (softmax of decision if no predict_proba)."""
        if hasattr(head, "predict_proba"):
            return head.predict_proba(Xk)
        decision = np.asarray(head.decision_function(Xk))
        if decision.ndim == 1:  # binary
            decision = np.column_stack((-decision, decision))
        decision = decision - decision.max(axis=1, keepdims=True)
        exp = np.exp(decision)
        return exp / exp.sum(axis=1, keepdims=True)

    def _fit(self, X, y):
        start = time.time()
        self._n_jobs = check_n_jobs(self.n_jobs)

        for name in self.heads:
            if name not in _VALID_HEADS:
                raise ValueError(f"Unknown head '{name}', valid: {_VALID_HEADS}")

        self._transformer = SharedIntervalTransform(
            features=self.features,
            interval_scheme="random",
            min_interval_length=self.min_interval_length,
            max_depth=self.max_interval_depth,
            max_interval_prop=self.max_interval_prop,
            banded=True,
            dilation=False,
            representations=self.representations,
            whole_series=self.whole_series,
            dilated_intervals=self.dilated_intervals,
            wide_dilated_intervals=self.wide_dilated_intervals,
            dyadic_partitions=self.dyadic_partitions,
            local_series=self.local_series,
            length_floor=self.length_floor,
            uniform_positions=self.uniform_positions,
            dilation_scheme=self.dilation_scheme,
            exclude_features=self.exclude_features,
            interval_multiplier=self.interval_multiplier,
            random_state=self.random_state,
        )
        if self.covariance_block and X.shape[1] > 1:
            from tsml_eval._wip.classification._fire_covariance import (
                CovarianceAugmentedTransform,
                CovarianceBlock,
            )

            seed = None if self.random_state is None else self.random_state + 271828
            self._transformer = CovarianceAugmentedTransform(
                self._transformer, CovarianceBlock(random_state=seed)
            )
        X_t = self._transformer.fit_transform(X)

        if self.drop_constant:
            self._keep_cols_ = X_t.std(axis=0) > 0
            if not self._keep_cols_.any():
                self._keep_cols_ = np.ones(X_t.shape[1], dtype=bool)
        else:
            self._keep_cols_ = np.ones(X_t.shape[1], dtype=bool)
        self.n_features_used_ = int(self._keep_cols_.sum())
        Xk = X_t[:, self._keep_cols_]

        if self.head_weighting not in ("equal", "cawpe"):
            raise ValueError(
                f"Unknown head_weighting {self.head_weighting!r}, valid: "
                "'equal', 'cawpe'"
            )
        if self.head_weighting == "cawpe" and "ridge" in self.heads:
            raise ValueError("cawpe weighting needs 'pridge', not 'ridge'")
        self._head_train_acc_ = {}
        self._heads_ = {name: self._fit_head(name, Xk, y) for name in self.heads}
        if self.head_weighting == "cawpe":
            # CAWPE: weight each head by its train accuracy to the fourth power
            self.head_weights_ = {
                name: self._head_train_acc_[name] ** 4 for name in self._heads_
            }
        else:
            self.head_weights_ = {name: 1.0 for name in self._heads_}
        # expose the ExtraTrees head as _estimator for the inherited OOB train
        # estimate and compatibility
        self._estimator = self._heads_.get("extratrees")

        self.fit_time_millis_ = int(round((time.time() - start) * 1000))
        return self

    def _predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self._predict_proba(X), axis=1)]

    def _predict_proba(self, X) -> np.ndarray:
        Xk = self._transform_kept(X)
        weights = getattr(self, "head_weights_", None) or {
            name: 1.0 for name in self._heads_
        }
        total = sum(weights.values())
        if total <= 0:  # every head at zero train accuracy: average instead
            weights = {name: 1.0 for name in self._heads_}
            total = float(len(weights))
        result = sum(
            weights[name] * self._head_proba(h, Xk) for name, h in self._heads_.items()
        ) / total
        result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        row_sums = result.sum(axis=1, keepdims=True)
        return np.divide(
            result,
            row_sums,
            out=np.full_like(result, 1 / self.n_classes_),
            where=row_sums != 0,
        )
