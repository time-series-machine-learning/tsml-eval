"""FIRERegressor with its Ridge head clipped to the training target range.

The July FIRERegressor averages an ExtraTrees head with an unbounded RidgeCV head.
That is the head pairing that made the PULSAR regressor fail on TSER, where
the linear head extrapolated far beyond the observed targets (R^2 of -1.8e12 on
BarCrawl6min). The ExtraTrees head cannot leave the range of the training
targets; this class holds the Ridge head to the same range before averaging.
Everything else is FIRERegressor, unchanged.
"""

__maintainer__ = ["TonyBagnall"]
__all__ = ["FIRERegressorClipped"]

import numpy as np

from tsml_eval._wip.regression._fire_regressor import FIRERegressor


class FIRERegressorClipped(FIRERegressor):
    """FIRERegressor whose Ridge predictions are clipped to the training targets.

    Parameters
    ----------
    clip_margin : float, default=0.0
        Widen the clipping range by this fraction of the training target range on
        each side. 0 clips to [min(y), max(y)], the range the ExtraTrees head can
        reach.
    **kwargs
        Passed to FIRERegressor.
    """

    def __init__(
        self,
        clip_margin=0.0,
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
        random_state=None,
        n_jobs=1,
    ):
        self.clip_margin = clip_margin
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
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def _fit(self, X, y):
        y = np.asarray(y, dtype=float)
        spread = float(y.max() - y.min())
        self.target_low_ = float(y.min()) - self.clip_margin * spread
        self.target_high_ = float(y.max()) + self.clip_margin * spread
        return super()._fit(X, y)

    def _predict(self, X) -> np.ndarray:
        Xk = self._transform_kept(X)
        preds = []
        for name, head in self._heads_.items():
            pred = np.asarray(head.predict(Xk), dtype=float)
            if name == "ridge":
                pred = np.clip(pred, self.target_low_, self.target_high_)
            preds.append(pred)
        return np.mean(preds, axis=0)
