"""Rotation Forest ablation for the pinned STC experiments."""

import numpy as np
from aeon.base._estimators.sklearn._rotation_forest import _GroupPCA
from aeon.classification.sklearn import RotationForestClassifier


def _half_sample(n, fraction, rng):
    return rng.choice(n, size=max(1, int(n * fraction)), replace=False)


class CaseRotationForestClassifier(RotationForestClassifier):
    """Draw each PCA group's cases from the full training set without labels."""

    def _sample_group_cases(self, X, X_cls_split, group, rng):
        # Match aeon's direct case sampler. Slice just the group's columns.
        rows = _half_sample(len(X), self.remove_proportion, rng)
        return X[np.ix_(rows, group)]


def _pad_degenerate(block, rng):
    """Reproduce aeon's fallback draws only for potentially degenerate PCAs."""
    if len(block) == 1 or np.all(block == block[0]):
        while _GroupPCA().fit(block).components_ is None:
            block = np.concatenate((block, rng.random_sample((10, block.shape[1]))))
    return block


def _alternative_rng(rng):
    """Seed a separate stream without advancing the per-tree RNG."""
    seed = int(rng.get_state()[1][0])
    return np.random.RandomState([seed, 19])


class MatchedRotationForestClassifier(RotationForestClassifier):
    """B. Match aeon's per-group row counts, groups and tree seeds exactly."""

    def _fit_estimator(self, X, X_cls_split, y, rng, save_transformed_data):
        # The pinned parent forwards its second argument to the sampler only.
        context = (X_cls_split, _alternative_rng(rng))
        return super()._fit_estimator(X, context, y, rng, save_transformed_data)

    def _sample_group_cases(self, X, context, group, rng):
        split, alternate = context
        reference = super()._sample_group_cases(X, split, group, rng)
        _pad_degenerate(reference, rng)
        rows = alternate.choice(len(X), size=len(reference), replace=False)
        return _pad_degenerate(X[np.ix_(rows, group)], alternate)


def _include_sources(rows, y, required, members, rng):
    """Replace as few rows as possible while covering each required class."""
    protected = []
    missing = []
    labels = y[rows]
    for label in np.unique(required):
        hits = np.flatnonzero(labels == label)
        if len(hits):
            protected.append(hits[rng.randint(len(hits))])
        else:
            missing.append(label)
    if not missing:
        return rows
    available = np.delete(np.arange(len(rows)), protected)
    # Very small training sets may need more rows than the default half sample.
    slots = rng.permutation(available)[: len(missing)]
    extra = [rng.choice(members[label]) for label in missing]
    result = rows.copy()
    result[slots] = extra[: len(slots)]
    return np.concatenate((result, np.asarray(extra[len(slots) :], dtype=rows.dtype)))


class SourceRotationForestClassifier(RotationForestClassifier):
    """D. Cover the source labels of each group's MAX and PPV features."""

    def fit(self, X, y, *, feature_classes):
        """Supply one training source label per original feature."""
        self.feature_classes_ = np.asarray(feature_classes)
        if (
            self.feature_classes_.shape != (X.shape[1],)
            or not np.isin(self.feature_classes_, y).all()
        ):
            raise ValueError("Expected one valid source class per feature")
        self.members_ = {label: np.flatnonzero(y == label) for label in np.unique(y)}
        return super().fit(X, y)

    def _fit_estimator(self, X, X_cls_split, y, rng, save_transformed_data):
        # Group indices refer to columns left after the constant-feature filter.
        sources = self.feature_classes_[self._useful_atts]
        context = (y, sources, _alternative_rng(rng))
        return super()._fit_estimator(X, context, y, rng, save_transformed_data)

    def _sample_group_cases(self, X, context, group, rng):
        y, sources, alternate = context
        rows = _half_sample(len(X), self.remove_proportion, rng)
        reference = X[np.ix_(rows, group)]
        _pad_degenerate(reference, rng)
        fixed = _include_sources(rows, y, sources[group], self.members_, alternate)
        return _pad_degenerate(X[np.ix_(fixed, group)], alternate)
