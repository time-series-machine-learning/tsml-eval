"""Tests for the subject-grouped cross-validated train estimate."""

import os

import numpy as np
from aeon.classification import BaseClassifier
from aeon.datasets import load_unit_test

from tsml_eval.experiments import run_classification_experiment
from tsml_eval.experiments.experiments import _grouped_cv_predict_proba
from tsml_eval.experiments.tests import _CLASSIFIER_RESULTS_PATH
from tsml_eval.utils.tests.test_results_writing import (
    _check_classification_file_format,
)


class _GroupRecorder(BaseClassifier):
    """Predicts the training class frequencies; records the train_groups it gets."""

    _tags = {"capability:multivariate": True}
    seen = []

    def __init__(self, train_groups=None):
        self.train_groups = train_groups
        super().__init__()

    def _fit(self, X, y):
        if self.train_groups is not None:
            assert len(self.train_groups) == len(y)
            _GroupRecorder.seen.append(set(self.train_groups))
        self.freq_ = np.array([np.mean(y == c) for c in self.classes_])
        return self

    def _predict_proba(self, X):
        return np.tile(self.freq_, (len(X), 1))

    def _predict(self, X):
        return self.classes_[np.argmax(self._predict_proba(X), axis=1)]


def test_grouped_cv_keeps_subjects_apart():
    """Each subject's cases are predicted by a model that never saw that subject."""
    X, y = load_unit_test(split="train")
    y = np.unique(y, return_inverse=True)[1]
    groups = np.array([f"s{i % 5}" for i in range(len(y))])
    _GroupRecorder.seen = []
    probs, n_folds = _grouped_cv_predict_proba(
        _GroupRecorder(train_groups=list(groups)), X, y, groups, 10, 2
    )
    assert n_folds == 5  # at most one fold per subject
    assert probs.shape == (len(y), 2)
    assert np.allclose(probs.sum(1), 1)
    assert len(_GroupRecorder.seen) == 5
    for seen in _GroupRecorder.seen:
        assert len(seen) == 4  # each fold trains on the other four subjects


def test_run_classification_experiment_grouped_train_file():
    """The train file is written and labelled as a grouped CV estimate."""
    X_train, y_train = load_unit_test(split="train")
    X_test, y_test = load_unit_test(split="test")
    groups = [f"s{i % 4}" for i in range(len(y_train))]
    run_classification_experiment(
        X_train,
        y_train,
        X_test,
        y_test,
        _GroupRecorder(),
        _CLASSIFIER_RESULTS_PATH,
        classifier_name="GroupedTrainEstimate",
        dataset_name="UnitTest",
        resample_id=0,
        build_train_file=True,
        train_estimate_groups=groups,
        train_estimate_folds=3,
    )
    path = (
        f"{_CLASSIFIER_RESULTS_PATH}/GroupedTrainEstimate/Predictions/UnitTest/"
        "trainResample0.csv"
    )
    assert os.path.exists(path)
    _check_classification_file_format(path)
    with open(path) as f:
        assert "3F-GroupCV" in f.readlines()[2]
