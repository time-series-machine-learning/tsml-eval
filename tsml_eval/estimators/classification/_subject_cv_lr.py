"""NeuralBench LR baselines with subject-grouped inner cross-validation.

The NeuralBench LR pipelines (TS-LR, xDAWN-TS-LR, CoSpectra-LR) choose the LR
regularisation ``C`` by ``LogisticRegressionCV`` with five stratified folds over
training cases, so cases from one subject fall in both the inner training and
validation folds. These variants pass a ``SubjectFolds`` splitter as ``cv``, which
builds the folds with ``StratifiedGroupKFold`` on the training subject IDs. Nothing
else changes: same preprocessing, features, ``C`` grid and scoring.

The parent ``_fit`` drops training cases whose preprocessed variance is at most
``min_trial_variance`` before fitting, so the mixin recomputes that mask (same
preprocessor, same threshold) and the splitter applies it to the subject IDs.
"""

__all__ = [
    "SubjectFolds",
    "SubjectCVTSLRClassifier",
    "SubjectCVXdawnTSLRClassifier",
    "SubjectCVCoSpectraLRClassifier",
]

import numpy as np
from aeon_neuro.classification.experimental import (
    NeuralBenchCoSpectraLRClassifier,
    NeuralBenchTSLRClassifier,
    NeuralBenchXdawnTSLRClassifier,
)
from aeon_neuro.classification.experimental._neuralbench import (
    NeuralBenchPreprocessor,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


class SubjectFolds:
    """Stratified folds that keep each subject's cases in one fold.

    Parameters
    ----------
    groups : array-like of shape (n_train_cases,)
        Subject ID of each training case, in training order.
    n_splits : int, default=5
        Number of folds, reduced to the number of subjects if there are fewer.
    random_state : int, default=0
        Seed for shuffling subjects between folds.
    """

    def __init__(self, groups, n_splits=5, random_state=0):
        self.groups = groups
        self.n_splits = n_splits
        self.random_state = random_state
        self.keep = None

    def _groups(self, n_cases):
        groups = np.asarray(self.groups)
        if self.keep is not None:
            groups = groups[self.keep]
        if len(groups) != n_cases:
            raise ValueError(
                f"{len(groups)} subject IDs for {n_cases} cases in the inner CV."
            )
        return groups

    def get_n_splits(self, X=None, y=None, groups=None):
        """Return the number of folds."""
        if X is None:
            return self.n_splits
        n_subjects = len(np.unique(self._groups(len(X))))
        return self.n_splits if n_subjects < 2 else min(self.n_splits, n_subjects)

    def split(self, X, y=None, groups=None):
        """Yield train and validation indices, grouped by subject."""
        subject = self._groups(len(X))
        k = self.get_n_splits(X)
        if len(np.unique(subject)) < 2:  # one subject: nothing to group
            cv = StratifiedKFold(k, shuffle=True, random_state=self.random_state)
            yield from cv.split(X, y)
            return
        cv = StratifiedGroupKFold(k, shuffle=True, random_state=self.random_state)
        yield from cv.split(X, y, subject)


class _SubjectCVMixin:
    """Tell a SubjectFolds cv which training cases the parent fit keeps."""

    def _fit(self, X, y):
        if isinstance(self.cv, SubjectFolds):
            Xp = (
                NeuralBenchPreprocessor(sfreq=self.sfreq, clamp=None).fit_transform(X)
                if self.preprocess
                else X
            )
            self.cv.keep = Xp.reshape(len(Xp), -1).var(axis=1) > self.min_trial_variance
            del Xp
        super()._fit(X, y)
        self.C_ = self.pipeline_.steps[-1][1].C_
        return self


class SubjectCVTSLRClassifier(_SubjectCVMixin, NeuralBenchTSLRClassifier):
    """NeuralBench TS-LR with subject-grouped inner CV (pass cv=SubjectFolds)."""


class SubjectCVXdawnTSLRClassifier(_SubjectCVMixin, NeuralBenchXdawnTSLRClassifier):
    """NeuralBench xDAWN-TS-LR with subject-grouped inner CV."""


class SubjectCVCoSpectraLRClassifier(
    _SubjectCVMixin, NeuralBenchCoSpectraLRClassifier
):
    """NeuralBench CoSpectra-LR with subject-grouped inner CV."""
