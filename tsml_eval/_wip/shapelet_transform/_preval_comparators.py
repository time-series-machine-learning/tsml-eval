"""RDST and Shapeleter with the prevalidated ridge that STRIDE's head uses.

Only the head changes. For one seed the shapelets and features are those of aeon's
classifiers, so a paired comparison measures the head. The features are standardised and
passed on as float32, which PrevalidatedRidge works through in blocks.
"""

__all__ = ["PreValHead", "make_rdst_preval", "make_shapeleter_preval"]

import numpy as np

from ._probability_heads import ProbabilityHead


class PreValHead(ProbabilityHead):
    """Standardised features and PrevalidatedRidge, in float32 to save memory."""

    def __init__(self, random_state=None):
        super().__init__(kind="ridge-preval", random_state=random_state)

    def fit(self, X, y):
        """Fit on X as float32."""
        return super().fit(np.asarray(X, dtype=np.float32), y)

    def predict_proba(self, X):
        """Class probabilities, in the order of classes_."""
        return super().predict_proba(np.asarray(X, dtype=np.float32))


def make_rdst_preval(random_state=None, n_jobs=1, **kwargs):
    """aeon's RDSTClassifier with PreValHead in place of RidgeClassifierCV."""
    from aeon.classification.shapelet_based import RDSTClassifier

    return RDSTClassifier(
        estimator=PreValHead(), random_state=random_state, n_jobs=n_jobs, **kwargs
    )


def _shapeleter_views(groups):
    """The four views of ShapeleterClassifier, one at a time, as float32.

    ``groups`` has the eight feature groups of each series representation. Every view
    has the first two groups, and views 1 to 3 add one of the other pairs.
    """
    base = [g[i] for g in groups for i in (0, 1)]
    for pair in (None, (2, 3), (4, 5), (6, 7)):
        extra = [] if pair is None else [g[i] for g in groups for i in pair]
        yield np.hstack([x.astype(np.float32) for x in base + extra])


def make_shapeleter_preval(random_state=None, **kwargs):
    """ShapeleterClassifier with a PreValHead per view, and their mean probability.

    aeon's class votes with four hard RidgeClassifierCV predictions. Needs an aeon with
    ShapeleterClassifier (after 1.7.0).
    """
    from aeon.classification.shapelet_based import _shapeleter

    class ShapeleterPreVal(_shapeleter.ShapeleterClassifier):
        def _fit(self, X, y):
            self.classes_ = np.unique(y)
            names = _shapeleter.ShapeleterTransform().get_params()
            params = {k: v for k, v in self.get_params().items() if k in names}
            self.transformers_, groups = [], []
            for series in _shapeleter._generate_series_representations(X):
                transformer = _shapeleter.ShapeleterTransform(**params)
                groups.append(transformer._fit_transform_groups(series, y))
                self.transformers_.append(transformer)
            self.heads_ = [PreValHead().fit(v, y) for v in _shapeleter_views(groups)]
            return self

        def _predict_proba(self, X):
            series = _shapeleter._generate_series_representations(X)
            groups = [t._transform_groups(s) for t, s in zip(self.transformers_, series)]
            views = _shapeleter_views(groups)
            probs = [h.predict_proba(v) for h, v in zip(self.heads_, views)]
            return np.mean(probs, axis=0)

    return ShapeleterPreVal(random_state=random_state, **kwargs)
