"""Functions to perform machine learning/data mining experiments.

Results are saved a standardised format used by tsml.
"""

__maintainer__ = ["TonyBagnall", "MatthewMiddlehurst"]
__all__ = [
    "run_classification_experiment",
    "load_and_run_classification_experiment",
    "run_regression_experiment",
    "load_and_run_regression_experiment",
    "run_classification_experiment",
    "load_and_run_clustering_experiment",
    "run_forecasting_experiment",
    "load_and_run_forecasting_experiment",
]

import os
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from aeon.benchmarking.metrics.clustering import clustering_accuracy_score
from aeon.classification import BaseClassifier
from aeon.clustering import BaseClusterer
from aeon.forecasting import BaseForecaster
from aeon.regression.base import BaseRegressor
from aeon.utils.validation._dependencies import _check_soft_dependencies
from aeon.utils.validation.collection import get_n_cases
from sklearn import preprocessing
from sklearn.base import BaseEstimator, is_classifier, is_clusterer, is_regressor
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_percentage_error,
    mean_squared_error,
)
from sklearn.model_selection import cross_val_predict

from tsml_eval.estimators.classification._sklearn import SklearnToAeonClassifier
from tsml_eval.estimators.clustering._sklearn import SklearnToAeonClusterer
from tsml_eval.estimators.regression._sklearn import SklearnToAeonRegressor
from tsml_eval.utils.datasets import load_experiment_data, load_subject_ids
from tsml_eval.utils.experiments import (
    _check_existing_results,
    estimator_attributes_to_file,
    timing_benchmark,
)
from tsml_eval.utils.memory_recorder import record_max_memory
from tsml_eval.utils.resampling import (
    cv_fold_data,
    cv_fold_indices,
    resample_data,
    stratified_resample_data,
    subject_resample_data,
    subject_resample_indices,
)
from tsml_eval.utils.results_writing import (
    write_classification_results,
    write_clustering_results,
    write_forecasting_results,
    write_regression_results,
)

MEMRECORD_ENV = os.getenv("MEMRECORD_INTERVAL")
if isinstance(MEMRECORD_ENV, str):  # pragma: no cover
    MEMRECORD_INTERVAL = float(MEMRECORD_ENV)
else:
    MEMRECORD_INTERVAL = 5.0


def _grouped_cv_predict_proba(classifier, X, y, groups, n_folds, n_classes):
    """Out-of-fold class probabilities from a group-wise stratified cross-validation.

    Each group's cases are all in one fold, so no case is predicted by a model trained
    on cases of the same group. A classifier with a ``train_groups`` parameter is given
    the groups of each fold's training cases. ``y`` is label encoded (0 to
    ``n_classes - 1``); a fold whose training cases lack a class gets probability 0 for
    it. Returns the probabilities and the number of folds used.
    """
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedGroupKFold

    n_folds = max(2, min(n_folds, len(np.unique(groups))))
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=0)
    probs = np.zeros((len(y), n_classes))
    for train_idx, test_idx in cv.split(np.zeros(len(y)), y, groups):
        est = clone(classifier)
        if "train_groups" in est.get_params(deep=False):
            est.set_params(train_groups=list(groups[train_idx]))
        X_fold = (
            [X[i] for i in train_idx] if isinstance(X, list) else X[train_idx]
        )
        X_out = [X[i] for i in test_idx] if isinstance(X, list) else X[test_idx]
        est.fit(X_fold, y[train_idx])
        p = est.predict_proba(X_out)
        cols = np.asarray(est.classes_).astype(int)
        probs[np.ix_(test_idx, cols)] = p
    return probs, n_folds


def run_classification_experiment(
    X_train: np.ndarray | list,
    y_train: np.ndarray,
    X_test: np.ndarray | list,
    y_test: np.ndarray,
    classifier,
    results_path,
    classifier_name=None,
    dataset_name="N/A",
    resample_id=None,
    data_transforms=None,
    transform_train_only=False,
    build_test_file=True,
    build_train_file=False,
    ignore_custom_train_estimate=False,
    attribute_file_path=None,
    att_max_shape=0,
    benchmark_time=True,
    checkpoint_path=None,
    checkpoint_interval=None,
    train_estimate_groups=None,
    train_estimate_folds=10,
):
    """Run a classification experiment and save the results to file.

    Function to run a basic classification experiment for a
    <dataset>/<classifier>/<resample> combination and write the results to csv file(s)
    at a given location.

    Parameters
    ----------
    X_train : np.ndarray or list of np.ndarray
        The data to train the classifier. Numpy array or list of numpy arrays in the
        ``aeon`` data format.
    y_train : np.array
        Training data class labels. One label per case in the training data using the
        same ordering.
    X_test : np.ndarray or list of np.ndarray
        The data used to test the trained classifier. Numpy array or list of numpy
        arrays in the ``aeon`` data format.
    y_test : np.array
        Testing data class labels. One label per case in the testing data using the
        same ordering.
    classifier : BaseClassifier
        Classifier to be used in the experiment.
    results_path : str
        Location of where to write results. Any required directories will be created.
    classifier_name : str or None, default=None
        Name of classifier used in writing results. If None, the name is taken from
        the classifier.
    dataset_name : str, default="N/A"
        Name of dataset.
    resample_id : int or None, default=None
        Seed for resampling. If set to 0, the default train/test split from file is
        used. Also used in output file name.
    data_transforms : transformer, list of transformers or None, default=None
        Transformer(s) to apply to the data before running the experiment.
        If a list, the transformers are applied in order.
        If None, no transformation is applied.
        Calls fit_transform on the training data and transform on the test data.
    transform_train_only : bool, default=False
        if True, the data_transforms are limited to the training data only.
    build_test_file : bool, default=True:
        Whether to generate test files or not. If the classifier can generate its own
        train probabilities, the classifier will be built but no file will be output.
    build_train_file : bool, default=False
        Whether to generate train files or not. If true, it performs a 10-fold
        cross-validation on the train data and saves. If the classifier can produce its
        own estimates, those are used instead.
    ignore_custom_train_estimate : bool, default=False
        todo
    attribute_file_path : str or None, default=None
        todo (only test)
    att_max_shape : int, default=0
        todo
    benchmark_time : bool, default=True
        Whether to benchmark the hardware used with a simple function and write the
        results. This will typically take ~2 seconds, but is hardware dependent.
    train_estimate_groups : array-like or None, default=None
        Group (subject) of each training case. If given and the train estimate comes
        from cross-validation (the classifier has no estimate of its own), the folds
        are grouped: each group's cases are all in one fold (StratifiedGroupKFold), so
        a classifier is never estimated on subjects it was trained on. A classifier
        with a ``train_groups`` parameter gets the groups of each fold's training cases.
    train_estimate_folds : int, default=10
        Number of folds for a grouped train estimate (at most the number of groups).
    """
    if not build_test_file and not build_train_file:
        raise ValueError(
            "Both test_file and train_file are set to False. "
            "At least one must be written."
        )

    if classifier_name is None:
        classifier_name = type(classifier).__name__
    if train_estimate_groups is not None:
        train_estimate_groups = np.asarray(train_estimate_groups)
        if len(train_estimate_groups) != get_n_cases(X_train):
            raise ValueError(
                f"train_estimate_groups has {len(train_estimate_groups)} entries for "
                f"{get_n_cases(X_train)} training cases"
            )

    resuming = False
    if checkpoint_path is not None:
        classifier, resuming = _setup_checkpoint(
            classifier, checkpoint_path, checkpoint_interval
        )

    use_fit_predict = False
    # aeon classifier
    if isinstance(classifier, BaseClassifier):
        if not ignore_custom_train_estimate and classifier.get_tag(
            "capability:train_estimate", False, False
        ):
            use_fit_predict = True
    elif isinstance(classifier, BaseEstimator) and is_classifier(classifier):
        is_sklearn = True
        if _check_soft_dependencies("tsml", severity="none"):
            from tsml.base import BaseTimeSeriesEstimator

            # tsml classifier
            if isinstance(classifier, BaseTimeSeriesEstimator):
                is_sklearn = False

        # assumed sklearn classifier
        if is_sklearn:
            classifier = SklearnToAeonClassifier(
                classifier=classifier,
                pad_unequal=True,
                concatenate_channels=True,
                random_state=(
                    classifier.random_state
                    if hasattr(classifier, "random_state")
                    else None
                ),
            )
    else:
        raise TypeError("classifier must be an aeon, tsml or sklearn classifier.")

    n_cases_test = get_n_cases(X_test)
    if data_transforms is not None:
        if not isinstance(data_transforms, list):
            data_transforms = [data_transforms]

        for transform in data_transforms:
            transform_results = transform.fit_transform(X_train, y_train)
            if isinstance(transform_results, tuple) and len(transform_results) == 2:
                # If the transformer returns a tuple of length 2, assume it is (X, y)
                X_train, y_train = transform_results
            else:
                X_train = transform_results

            if not transform_train_only:
                transform_results = transform.transform(X_test, y_test)
                if isinstance(transform_results, tuple) and len(transform_results) == 2:
                    X_test, y_test = transform_results
                else:
                    X_test = transform_results

                # If we have edited the number of cases in test something has gone
                # wrong i.e. we have applied SMOTE to the test set
                new_n_cases_test = get_n_cases(X_test)
                assert new_n_cases_test == n_cases_test, (
                    f"Error: X_test sample size changed from {n_cases_test} to "
                    f"{new_n_cases_test} after transformation "
                    f"{transform.__class__.__name__}"
                )

    le = preprocessing.LabelEncoder()
    y_train = le.fit_transform(y_train)
    y_test = le.transform(y_test)

    encoder_dict = {label: i for i, label in enumerate(le.classes_)}
    n_classes = len(np.unique(y_train))

    needs_fit = True
    fit_time = -1
    mem_usage = -1
    benchmark = -1
    train_time = -1
    fit_and_train_time = -1

    if benchmark_time:
        benchmark = timing_benchmark(random_state=resample_id)

    first_comment = (
        "Generated by run_classification_experiment on "
        f"{datetime.now().strftime('%m/%d/%Y, %H:%M:%S')}. "
        f"Encoder dictionary: {str(encoder_dict)}. "
        f"Data transformers: {str(data_transforms)}. "
    )

    second = str(classifier.get_params()).replace("\n", " ").replace("\r", " ")

    if build_train_file:
        cv_size = 10
        start = int(round(time.time() * 1000))
        if use_fit_predict:
            train_probs = None
            if resuming:
                try:
                    train_probs = classifier.resume_fit_predict_proba(X_train, y_train)
                    print(f"Resumed from checkpoint {checkpoint_path}")  # noqa: T201
                except ValueError as error:
                    # the checkpoint came from a fit without train estimates
                    print(  # noqa: T201
                        f"Cannot resume train estimates ({error}); fitting afresh"
                    )
            if train_probs is None:
                train_probs = classifier.fit_predict_proba(X_train, y_train)
            needs_fit = False
            if hasattr(classifier, "fit_time_millis_"):
                fit_time = classifier.fit_time_millis_
            fit_and_train_time = int(round(time.time() * 1000)) - start
        elif train_estimate_groups is not None:
            train_probs, cv_size = _grouped_cv_predict_proba(
                classifier,
                X_train,
                y_train,
                train_estimate_groups,
                train_estimate_folds,
                n_classes,
            )
            train_time = int(round(time.time() * 1000)) - start
        else:
            _, counts = np.unique(y_train, return_counts=True)
            cv_size = min(cv_size, max(2, int(np.min(counts))))

            train_probs = cross_val_predict(
                classifier, X_train, y=y_train, cv=cv_size, method="predict_proba"
            )
            train_time = int(round(time.time() * 1000)) - start

        train_preds = np.unique(y_train)[np.argmax(train_probs, axis=1)]
        train_acc = accuracy_score(y_train, train_preds)

        write_classification_results(
            train_preds,
            train_probs,
            y_train,
            classifier_name,
            dataset_name,
            results_path,
            full_path=False,
            first_line_classifier_name=(
                f"{classifier_name} ({type(classifier).__name__})"
            ),
            split="TRAIN",
            resample_id=resample_id,
            time_unit="MILLISECONDS",
            first_line_comment=first_comment,
            parameter_info=second,
            accuracy=train_acc,
            fit_time=fit_time,
            predict_time=-1,
            benchmark_time=benchmark,
            memory_usage=mem_usage,
            n_classes=n_classes,
            train_estimate_method=(
                "Custom"
                if use_fit_predict
                else (
                    f"{cv_size}F-GroupCV"
                    if train_estimate_groups is not None
                    else f"{cv_size}F-CV"
                )
            ),
            train_estimate_time=train_time,
            fit_and_estimate_time=fit_and_train_time,
        )

    if build_test_file:
        if needs_fit:
            if resuming:
                print(f"Resuming from checkpoint {checkpoint_path}")  # noqa: T201
            mem_usage, fit_time = record_max_memory(
                classifier.resume_fit if resuming else classifier.fit,
                args=(X_train, y_train),
                interval=MEMRECORD_INTERVAL,
                return_func_time=True,
            )
            if hasattr(classifier, "fit_time_millis_"):
                fit_time = classifier.fit_time_millis_

        if attribute_file_path is not None:
            estimator_attributes_to_file(
                classifier, attribute_file_path, max_list_shape=att_max_shape
            )

        start = int(round(time.time() * 1000))
        test_probs = classifier.predict_proba(X_test)
        test_time = (
            int(round(time.time() * 1000))
            - start
            + int(round(getattr(classifier, "_predict_time_milli", 0)))
        )

        test_preds = classifier.classes_[np.argmax(test_probs, axis=1)]
        test_acc = accuracy_score(y_test, test_preds)

        write_classification_results(
            test_preds,
            test_probs,
            y_test,
            classifier_name,
            dataset_name,
            results_path,
            full_path=False,
            first_line_classifier_name=(
                f"{classifier_name} ({type(classifier).__name__})"
            ),
            split="TEST",
            resample_id=resample_id,
            time_unit="MILLISECONDS",
            first_line_comment=first_comment,
            parameter_info=second,
            accuracy=test_acc,
            fit_time=fit_time,
            predict_time=test_time,
            benchmark_time=benchmark,
            memory_usage=mem_usage,
            n_classes=n_classes,
            train_estimate_method="N/A",
            train_estimate_time=-1,
            fit_and_estimate_time=fit_and_train_time,
        )

    # the results are written, so the fit no longer needs to be resumable
    if checkpoint_path is not None and os.path.isfile(checkpoint_path):
        os.remove(checkpoint_path)


def _setup_checkpoint(classifier, checkpoint_path, checkpoint_interval):
    """Point a checkpointable classifier at its checkpoint, loading it if present.

    Returns the classifier to use and whether it continues a saved fit. A
    classifier that cannot checkpoint is returned unchanged. A loaded checkpoint
    keeps its saved model, but takes the runtime settings (checkpoint path and
    interval, n_jobs, verbose) of the classifier this run constructed.
    """
    if not (
        isinstance(classifier, BaseClassifier)
        and classifier.get_tag("capability:checkpointing", False, False)
    ):
        return classifier, False

    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
    runtime = {"checkpoint_path": checkpoint_path}
    if checkpoint_interval is not None:
        runtime["checkpoint_interval"] = checkpoint_interval
    params = classifier.get_params(deep=False)
    for name in ("n_jobs", "verbose"):
        if name in params:
            runtime[name] = params[name]

    if os.path.isfile(checkpoint_path):
        loaded = type(classifier).load_checkpoint(checkpoint_path)
        loaded.set_params(**runtime)
        return loaded, True
    classifier.set_params(**runtime)
    return classifier, False


def load_and_run_classification_experiment(
    problem_path,
    results_path,
    dataset,
    classifier,
    classifier_name=None,
    resample_id=0,
    data_transforms=None,
    transform_train_only=False,
    build_train_file=False,
    write_attributes=False,
    att_max_shape=0,
    benchmark_time=True,
    overwrite=False,
    predefined_resample=False,
    cv_folds=None,
    checkpoint=False,
    checkpoint_interval=None,
    train_cv_groups=None,
    subject_resample=False,
):
    """Load a dataset and run a classification experiment.

    Function to load a dataset, run a basic classification experiment for a
    <dataset>/<classifier>/<resample> combination, and write the results to csv file(s)
    at a given location.

    Parameters
    ----------
    problem_path : str
        Location of problem files, full path.
    results_path : str
        Location of where to write results. Any required directories will be created.
    dataset : str
        Name of problem. Files must be <problem_path>/<dataset>/<dataset>+"_TRAIN.ts",
        same for "_TEST.ts".
    classifier : BaseClassifier
        Classifier to be used in the experiment.
    classifier_name : str or None, default=None
        Name of classifier used in writing results. If None, the name is taken from
        the classifier.
    resample_id : int, default=0
        Seed for resampling. If set to 0, the default train/test split from file is
        used. Also used in output file name.
    data_transforms : transformer, list of transformers or None, default=None
        Transformer(s) to apply to the data before running the experiment.
        If a list, the transformers are applied in order.
        If None, no transformation is applied.
        Calls fit_transform on the training data and transform on the test data.
    transform_train_only : bool, default=False
        if the data_transforms are limited to the training data only.
    build_train_file : bool, default=False
        Whether to generate train files or not. If true, it performs a 10-fold
        cross-validation on the train data and saves. If the classifier can produce its
        own estimates, those are used instead.
    benchmark_time : bool, default=True
        Whether to benchmark the hardware used with a simple function and write the
        results. This will typically take ~2 seconds, but is hardware dependent.
    overwrite : bool, default=False
        If set to False, this will only build results if there is not a result file
        already present. If True, it will overwrite anything already there.
    predefined_resample : bool, default=False
        Read a predefined resample from file instead of performing a resample. If True
        the file format must include the resample_id at the end of the dataset name i.e.
        <problem_path>/<dataset>/<dataset>+<resample_id>+"_TRAIN.ts".
    cv_folds : int or None, default=None
        If set, combine train and test and use fold ``resample_id`` (from 0) of a
        stratified ``cv_folds``-fold cross-validation instead of a resample. If the
        dataset has subject IDs (<problem_path>/<dataset>/<dataset>+"_id_TRAIN.txt"
        and "_id_TEST.txt"), every subject is kept on one side of the split and the
        number of folds is at most the number of subjects. Folds are the same for
        every classifier; ``resample_id`` is still the classifier's seed and the
        results file suffix. A classifier with a ``train_groups`` parameter has it set
        to the subject IDs of the fold's training cases.
    checkpoint : bool, default=False
        If True and the classifier can checkpoint, save its fit to
        <results_path>/<classifier_name>/Checkpoints/<dataset>/Resample<id>.ckpt
        and resume from that file if it already exists, so a run killed part way
        (at a time limit, say) carries on from its last checkpoint. The file is
        removed once the results are written.
    checkpoint_interval : float or None, default=None
        Minimum minutes between periodic checkpoints. None saves only at the
        estimator's own fixed points and on completion.
    train_cv_groups : int or None, default=None
        If set with ``build_train_file`` and the dataset has subject IDs, a train
        estimate made by cross-validation uses ``train_cv_groups`` folds grouped by
        subject (see ``run_classification_experiment``'s ``train_estimate_groups``).
        Not available with a random resample (``resample_id`` > 0 and no
        ``cv_folds`` or ``subject_resample``), which loses the case order.
    subject_resample : bool, default=False
        Resample by subject: every subject is kept on one side of the split, with as
        many test subjects as the default split (see ``subject_resample_indices``).
        Needs subject IDs (<problem_path>/<dataset>/<dataset>+"_id_TRAIN.txt" and
        "_id_TEST.txt") and a default split with no subject on both sides.
    """
    if classifier_name is None:
        classifier_name = type(classifier).__name__
    if cv_folds is not None and predefined_resample:
        raise ValueError("cv_folds and predefined_resample cannot be used together")
    if subject_resample and (cv_folds is not None or predefined_resample):
        raise ValueError(
            "subject_resample cannot be used with cv_folds or predefined_resample"
        )

    build_test_file, build_train_file = _check_existing_results(
        results_path,
        classifier_name,
        dataset,
        resample_id,
        overwrite,
        True,
        build_train_file,
    )

    if not build_test_file and not build_train_file:
        warnings.warn("All files exist and not overwriting, skipping.", stacklevel=1)
        return

    X_train, y_train, X_test, y_test, resample = load_experiment_data(
        problem_path, dataset, resample_id, predefined_resample
    )

    if subject_resample:
        subjects = load_subject_ids(problem_path, dataset)
        if subjects is None:
            raise ValueError(f"subject_resample needs subject ID files for {dataset}")
        train_idx, _ = subject_resample_indices(y_train, y_test, subjects, resample_id)
        train_subjects = subjects[train_idx]
        if "train_groups" in classifier.get_params(deep=False):
            # as for cv_folds below
            classifier.set_params(train_groups=list(train_subjects))

    train_estimate_groups = None
    if train_cv_groups is not None and build_train_file:
        ids = load_subject_ids(problem_path, dataset)
        if ids is None:
            raise ValueError(f"train_cv_groups needs subject ID files for {dataset}")
        if subject_resample:
            train_estimate_groups = train_subjects
        elif cv_folds is not None:
            train_idx, _ = cv_fold_indices(y_train, y_test, resample_id, cv_folds, ids)
            train_estimate_groups = ids[train_idx]
        elif resample:
            raise ValueError("train_cv_groups cannot be used with a random resample")
        else:
            train_estimate_groups = ids[: len(y_train)]

    if cv_folds is not None:
        groups = load_subject_ids(problem_path, dataset)
        if groups is not None and "train_groups" in classifier.get_params(deep=False):
            # the subject IDs of this fold's training cases, for estimators that split
            # a validation set by subject (a train_groups file follows the TRAIN file,
            # which is not this fold's training set)
            train_idx, _ = cv_fold_indices(
                y_train, y_test, resample_id, cv_folds, groups
            )
            classifier.set_params(train_groups=list(groups[train_idx]))
        X_train, y_train, X_test, y_test = cv_fold_data(
            X_train,
            y_train,
            X_test,
            y_test,
            resample_id,
            n_folds=cv_folds,
            groups=groups,
        )
    elif resample and subject_resample:
        X_train, y_train, X_test, y_test = subject_resample_data(
            X_train, y_train, X_test, y_test, subjects, resample_id
        )
    elif resample:
        X_train, y_train, X_test, y_test = stratified_resample_data(
            X_train, y_train, X_test, y_test, random_state=resample_id
        )

    if write_attributes:
        attribute_file_path = f"{results_path}/{classifier_name}/Workspace/{dataset}/"
    else:
        attribute_file_path = None

    run_classification_experiment(
        X_train,
        y_train,
        X_test,
        y_test,
        classifier,
        results_path,
        classifier_name=classifier_name,
        dataset_name=dataset,
        resample_id=resample_id,
        data_transforms=data_transforms,
        transform_train_only=transform_train_only,
        build_test_file=build_test_file,
        build_train_file=build_train_file,
        attribute_file_path=attribute_file_path,
        att_max_shape=att_max_shape,
        benchmark_time=benchmark_time,
        checkpoint_path=(
            f"{results_path}/{classifier_name}/Checkpoints/{dataset}/"
            f"Resample{resample_id}.ckpt"
            if checkpoint
            else None
        ),
        checkpoint_interval=checkpoint_interval,
        train_estimate_groups=train_estimate_groups,
        train_estimate_folds=train_cv_groups or 10,
    )


def run_regression_experiment(
    X_train: np.ndarray | list,
    y_train: np.ndarray,
    X_test: np.ndarray | list,
    y_test: np.ndarray,
    regressor,
    results_path,
    regressor_name=None,
    dataset_name="",
    resample_id=None,
    data_transforms=None,
    build_test_file=True,
    build_train_file=False,
    ignore_custom_train_estimate=False,
    attribute_file_path=None,
    att_max_shape=0,
    benchmark_time=True,
):
    """Run a regression experiment and save the results to file.

    Function to run a basic regression experiment for a
    <dataset>/<regressor>/<resample> combination and write the results to csv file(s)
    at a given location.

    Parameters
    ----------
    X_train : np.ndarray or list of np.ndarray
        The data to train the classifier. Numpy array or list of numpy arrays in the
        ``aeon`` data format.
    y_train : np.array
        Training data class labels. One label per case in the training data using the
        same ordering.
    X_test : np.ndarray or list of np.ndarray
        The data used to test the trained classifier. Numpy array or list of numpy
        arrays in the ``aeon`` data format.
    y_test : np.array
        Testing data class labels. One label per case in the testing data using the
        same ordering.
    regressor : BaseRegressor
        Regressor to be used in the experiment.
    results_path : str
        Location of where to write results. Any required directories will be created.
    regressor_name : str or None, default=None
        Name of regressor used in writing results. If None, the name is taken from
        the regressor.
    dataset_name : str, default="N/A"
        Name of dataset.
    resample_id : int or None, default=None
        Seed for resampling. If set to 0, the default train/test split from file is
        used. Also used in output file name.
    data_transforms : transformer, list of transformers or None, default=None
        Transformer(s) to apply to the data before running the experiment.
        If a list, the transformers are applied in order.
        If None, no transformation is applied.
        Calls fit_transform on the training data and transform on the test data.
    build_test_file : bool, default=True:
        Whether to generate test files or not. If the regressor can generate its own
        train predictions, the classifier will be built but no file will be output.
    build_train_file : bool, default=False
        Whether to generate train files or not. If true, it performs a 10-fold
        cross-validation on the train data and saves. If the regressor can produce its
        own estimates, those are used instead.
    ignore_custom_train_estimate : bool, default=False
        todo
    attribute_file_path : str or None, default=None
        todo (only test)
    att_max_shape : int, default=0
        todo
    benchmark_time : bool, default=True
        Whether to benchmark the hardware used with a simple function and write the
        results. This will typically take ~2 seconds, but is hardware dependent.
    """
    if not build_test_file and not build_train_file:
        raise ValueError(
            "Both test_file and train_file are set to False. "
            "At least one must be written."
        )

    if regressor_name is None:
        regressor_name = type(regressor).__name__

    use_fit_predict = False
    # aeon regressor
    if isinstance(regressor, BaseRegressor):
        if not ignore_custom_train_estimate and regressor.get_tag(
            "capability:train_estimate", False, False
        ):
            use_fit_predict = True
    elif isinstance(regressor, BaseEstimator) and is_regressor(regressor):
        is_sklearn = True
        if _check_soft_dependencies("tsml", severity="none"):
            from tsml.base import BaseTimeSeriesEstimator

            # tsml regressor
            if isinstance(regressor, BaseTimeSeriesEstimator):
                is_sklearn = False

        # assumed sklearn regressor
        if is_sklearn:
            regressor = SklearnToAeonRegressor(
                regressor=regressor,
                pad_unequal=True,
                concatenate_channels=True,
                random_state=(
                    regressor.random_state
                    if hasattr(regressor, "random_state")
                    else None
                ),
            )
    else:
        raise TypeError("regressor must be a tsml, aeon or sklearn regressor.")

    if data_transforms is not None:
        if not isinstance(data_transforms, list):
            data_transforms = [data_transforms]

        for transform in data_transforms:
            X_train = transform.fit_transform(X_train, y_train)
            X_test = transform.transform(X_test, y_test)

    needs_fit = True
    fit_time = -1
    mem_usage = -1
    benchmark = -1
    train_time = -1
    fit_and_train_time = -1

    if benchmark_time:
        benchmark = timing_benchmark(random_state=resample_id)

    first_comment = (
        "Generated by run_regression_experiment on "
        f"{datetime.now().strftime('%m/%d/%Y, %H:%M:%S')}"
    )

    second = str(regressor.get_params()).replace("\n", " ").replace("\r", " ")

    if build_train_file:
        cv_size = min(10, len(y_train))
        start = int(round(time.time() * 1000))
        if use_fit_predict:
            train_preds = regressor.fit_predict(X_train, y_train)
            needs_fit = False
            fit_and_train_time = int(round(time.time() * 1000)) - start
        else:
            train_preds = cross_val_predict(regressor, X_train, y=y_train, cv=cv_size)
            train_time = int(round(time.time() * 1000)) - start

        train_mse = mean_squared_error(y_train, train_preds)

        write_regression_results(
            train_preds,
            y_train,
            regressor_name,
            dataset_name,
            results_path,
            full_path=False,
            first_line_regressor_name=f"{regressor_name} ({type(regressor).__name__})",
            split="TRAIN",
            resample_id=resample_id,
            time_unit="MILLISECONDS",
            first_line_comment=first_comment,
            parameter_info=second,
            mse=train_mse,
            fit_time=fit_time,
            predict_time=-1,
            benchmark_time=benchmark,
            memory_usage=mem_usage,
            train_estimate_method="Custom" if use_fit_predict else f"{cv_size}F-CV",
            train_estimate_time=train_time,
            fit_and_estimate_time=fit_and_train_time,
        )

    if build_test_file:
        if needs_fit:
            mem_usage, fit_time = record_max_memory(
                regressor.fit,
                args=(X_train, y_train),
                interval=MEMRECORD_INTERVAL,
                return_func_time=True,
            )
            fit_time += int(round(getattr(regressor, "fit_time_milli_", 0)))

        if attribute_file_path is not None:
            estimator_attributes_to_file(
                regressor, attribute_file_path, max_list_shape=att_max_shape
            )

        start = int(round(time.time() * 1000))
        test_preds = regressor.predict(X_test)
        test_time = (int(round(time.time() * 1000)) - start) + int(
            round(getattr(regressor, "predict_time_milli_", 0))
        )

        test_mse = mean_squared_error(y_test, test_preds)

        write_regression_results(
            test_preds,
            y_test,
            regressor_name,
            dataset_name,
            results_path,
            full_path=False,
            first_line_regressor_name=f"{regressor_name} ({type(regressor).__name__})",
            split="TEST",
            resample_id=resample_id,
            time_unit="MILLISECONDS",
            first_line_comment=first_comment,
            parameter_info=second,
            mse=test_mse,
            fit_time=fit_time,
            predict_time=test_time,
            benchmark_time=benchmark,
            memory_usage=mem_usage,
            train_estimate_method="N/A",
            train_estimate_time=-1,
            fit_and_estimate_time=fit_and_train_time,
        )


def load_and_run_regression_experiment(
    problem_path,
    results_path,
    dataset,
    regressor,
    regressor_name=None,
    resample_id=0,
    data_transforms=None,
    build_train_file=False,
    write_attributes=False,
    att_max_shape=0,
    benchmark_time=True,
    overwrite=False,
    predefined_resample=False,
):
    """Load a dataset and run a regression experiment.

    Function to load a dataset, run a basic regression experiment for a
    <dataset>/<regressor>/<resample> combination, and write the results to csv file(s)
    at a given location.

    Parameters
    ----------
    problem_path : str
        Location of problem files, full path.
    results_path : str
        Location of where to write results. Any required directories will be created.
    dataset : str
        Name of problem. Files must be <problem_path>/<dataset>/<dataset>+"_TRAIN.ts",
        same for "_TEST.ts".
    regressor : BaseRegressor
        Regressor to be used in the experiment.
    regressor_name : str or None, default=None
        Name of regressor used in writing results. If None, the name is taken from
        the regressor.
    resample_id : int, default=0
        Seed for resampling. If set to 0, the default train/test split from file is
        used. Also used in output file name.
    data_transforms : transformer, list of transformers or None, default=None
        Transformer(s) to apply to the data before running the experiment.
        If a list, the transformers are applied in order.
        If None, no transformation is applied.
        Calls fit_transform on the training data and transform on the test data.
    build_train_file : bool, default=False
        Whether to generate train files or not. If true, it performs a 10-fold
        cross-validation on the train data and saves. If the regressor can produce its
        own estimates, those are used instead.
    benchmark_time : bool, default=True
        Whether to benchmark the hardware used with a simple function and write the
        results. This will typically take ~2 seconds, but is hardware dependent.
    overwrite : bool, default=False
        If set to False, this will only build results if there is not a result file
        already present. If True, it will overwrite anything already there.
    predefined_resample : bool, default=False
        Read a predefined resample from file instead of performing a resample. If True
        the file format must include the resample_id at the end of the dataset name i.e.
        <problem_path>/<dataset>/<dataset>+<resample_id>+"_TRAIN.ts".
    """
    if regressor_name is None:
        regressor_name = type(regressor).__name__

    build_test_file, build_train_file = _check_existing_results(
        results_path,
        regressor_name,
        dataset,
        resample_id,
        overwrite,
        True,
        build_train_file,
    )

    if not build_test_file and not build_train_file:
        warnings.warn("All files exist and not overwriting, skipping.", stacklevel=1)
        return

    X_train, y_train, X_test, y_test, resample = load_experiment_data(
        problem_path, dataset, resample_id, predefined_resample
    )

    if resample:
        X_train, y_train, X_test, y_test = resample_data(
            X_train, y_train, X_test, y_test, random_state=resample_id
        )

    if write_attributes:
        attribute_file_path = f"{results_path}/{regressor_name}/Workspace/{dataset}/"
    else:
        attribute_file_path = None

    # Ensure labels are floats
    y_train = y_train.astype(float)
    y_test = y_test.astype(float)

    run_regression_experiment(
        X_train,
        y_train,
        X_test,
        y_test,
        regressor,
        results_path,
        regressor_name=regressor_name,
        dataset_name=dataset,
        resample_id=resample_id,
        data_transforms=data_transforms,
        build_test_file=build_test_file,
        build_train_file=build_train_file,
        attribute_file_path=attribute_file_path,
        att_max_shape=att_max_shape,
        benchmark_time=benchmark_time,
    )


def run_clustering_experiment(
    X_train: np.ndarray | list,
    y_train: np.ndarray,
    clusterer,
    results_path,
    X_test: np.ndarray | list | None = None,
    y_test: np.ndarray | None = None,
    n_clusters=None,
    clusterer_name=None,
    dataset_name="N/A",
    resample_id=None,
    data_transforms=None,
    build_test_file=False,
    build_train_file=True,
    attribute_file_path=None,
    att_max_shape=0,
    benchmark_time=True,
):
    """Run a clustering experiment and save the results to file.

    Function to run a basic clustering experiment for a
    <dataset>/<clusterer>/<resample> combination and write the results to csv file(s)
    at a given location.

    Parameters
    ----------
    X_train : np.ndarray or list of np.ndarray
        The data to train the classifier. Numpy array or list of numpy arrays in the
        ``aeon`` data format.
    y_train : np.array
        Training data class labels. One label per case in the training data using the
        same ordering.
    clusterer : BaseClusterer
        Clusterer to be used in the experiment.
    results_path : str
        Location of where to write results. Any required directories will be created.
    X_test : np.ndarray or list of np.ndarray
        The data used to test the trained classifier. Numpy array or list of numpy
        arrays in the ``aeon`` data format.
    y_test : np.array
        Testing data class labels. One label per case in the testing data using the
        same ordering.
    n_clusters : int or None, default=None
        Number of clusters to use if the clusterer has an `n_clusters` parameter.
        If None, the clusterers default is used. If -1, the number of classes in the
        dataset is used.

        The `n_clusters` parameter for arguments which are estimators will also be
        set to this value if it exists. Please ensure that the argument input itself
        has the `n_clusters` parameters and is not a default such as None. This is
        likely to be the case for parameters such as `estimator` or `clusterer` in
        pipelines and deep learners.
    clusterer_name : str or None, default=None
        Name of clusterer used in writing results. If None, the name is taken from
        the clusterer.
    dataset_name : str, default="N/A"
        Name of dataset.
    resample_id : int or None, default=None
        Seed for resampling. If set to 0, the default train/test split from file is
        used. Also used in output file name.
    data_transforms : transformer, list of transformers or None, default=None
        Transformer(s) to apply to the data before running the experiment.
        If a list, the transformers are applied in order.
        If None, no transformation is applied.
        Calls fit_transform on the training data and transform on the test data.
    build_test_file : bool, default=False:
        Whether to generate test files or not. If True, X_test and y_test must be
        provided.
    build_train_file : bool, default=True
        Whether to generate train files or not. The clusterer is fit using train data
        regardless of input.
    benchmark_time : bool, default=True
        Whether to benchmark the hardware used with a simple function and write the
        results. This will typically take ~2 seconds, but is hardware dependent.
    """
    if not build_test_file and not build_train_file:
        raise ValueError(
            "Both test_file and train_file are set to False. "
            "At least one must be written."
        )

    if clusterer_name is None:
        clusterer_name = type(clusterer).__name__

    can_predict = True
    # aeon clusterer
    if isinstance(clusterer, BaseClusterer):
        # transductive clusterers cannot predict, labels_ is used for train results.
        # TimeSeriesAgglomerative does not set the tag in aeon 1.6.0
        can_predict = (
            clusterer.get_tag("capability:predict", False, True)
            and type(clusterer).__name__ != "TimeSeriesAgglomerative"
        )
    elif isinstance(clusterer, BaseEstimator) and is_clusterer(clusterer):
        is_sklearn = True
        if _check_soft_dependencies("tsml", severity="none"):
            from tsml.base import BaseTimeSeriesEstimator

            # tsml clusterer
            if isinstance(clusterer, BaseTimeSeriesEstimator):
                is_sklearn = False

        # assumed sklearn clusterer
        if is_sklearn:
            clusterer = SklearnToAeonClusterer(
                clusterer=clusterer,
                pad_unequal=True,
                concatenate_channels=True,
                random_state=(
                    clusterer.random_state
                    if hasattr(clusterer, "random_state")
                    else None
                ),
            )
    else:
        raise TypeError("clusterer must be a tsml, aeon or sklearn clusterer.")

    if build_test_file and (X_test is None or y_test is None):
        raise ValueError("Test data and labels not provided, cannot build test file.")

    if data_transforms is not None:
        if not isinstance(data_transforms, list):
            data_transforms = [data_transforms]

        for transform in data_transforms:
            X_train = transform.fit_transform(X_train, y_train)
            if build_test_file:
                X_test = transform.transform(X_test, y_test)

    le = preprocessing.LabelEncoder()
    y_train = le.fit_transform(y_train)
    if build_test_file:
        y_test = le.transform(y_test)

    encoder_dict = {label: i for i, label in enumerate(le.classes_)}
    n_classes = len(np.unique(y_train))

    benchmark = -1
    if benchmark_time:
        benchmark = timing_benchmark(random_state=resample_id)

    first_comment = (
        "Generated by run_clustering_experiment on "
        f"{datetime.now().strftime('%m/%d/%Y, %H:%M:%S')}. "
        f"Encoder dictionary: {str(encoder_dict)}"
    )

    # set n_clusters for clusterer and any contained estimators
    # NOTE: If the clusterer has an estimator parameteri.e. `estimator` or `clusterer`
    # which defaults to None, we cannot set the n_clusters parameter for it here.
    if isinstance(n_clusters, int):
        if n_clusters == -1:
            n_clusters = n_classes

        if "n_clusters" in clusterer.get_params():
            clusterer.set_params(n_clusters=n_clusters)
        for att in clusterer.__dict__.values():
            if isinstance(att, BaseEstimator) and "n_clusters" in att.get_params():
                att.set_params(n_clusters=n_clusters)
    elif n_clusters is not None:
        raise ValueError("n_clusters must be an int or None.")

    second = str(clusterer.get_params()).replace("\n", " ").replace("\r", " ")

    mem_usage, fit_time = record_max_memory(
        clusterer.fit,
        args=(X_train,),
        interval=MEMRECORD_INTERVAL,
        return_func_time=True,
    )
    fit_time += int(round(getattr(clusterer, "fit_time_milli_", 0)))

    if attribute_file_path is not None:
        estimator_attributes_to_file(
            clusterer, attribute_file_path, max_list_shape=att_max_shape
        )

    start = int(round(time.time() * 1000))
    if can_predict and callable(getattr(clusterer, "predict_proba", None)):
        train_probs = clusterer.predict_proba(X_train)
        train_preds = np.argmax(train_probs, axis=1)
    else:
        train_preds = (
            clusterer.labels_
            if hasattr(clusterer, "labels_")
            else clusterer.predict(X_train)
        )
        train_probs = np.zeros(
            (
                len(train_preds),
                len(np.unique(train_preds)),
            )
        )
        train_probs[np.arange(len(train_preds)), train_preds] = 1
    train_time = int(round(time.time() * 1000)) - start

    if build_train_file:
        train_acc = clustering_accuracy_score(y_train, train_preds)

        write_clustering_results(
            train_preds,
            train_probs,
            y_train,
            clusterer_name,
            dataset_name,
            results_path,
            full_path=False,
            first_line_clusterer_name=f"{clusterer_name} ({type(clusterer).__name__})",
            split="TRAIN",
            resample_id=resample_id,
            time_unit="MILLISECONDS",
            first_line_comment=first_comment,
            parameter_info=second,
            clustering_accuracy=train_acc,
            fit_time=fit_time,
            predict_time=train_time,
            benchmark_time=benchmark,
            memory_usage=mem_usage,
            n_classes=n_classes,
            n_clusters=len(train_probs[0]),
        )

    if build_test_file:
        start = int(round(time.time() * 1000))
        if callable(getattr(clusterer, "predict_proba", None)):
            test_probs = clusterer.predict_proba(X_test)
            test_preds = np.argmax(test_probs, axis=1)
        else:
            test_preds = clusterer.predict(X_test)
            test_probs = np.zeros(
                (
                    len(test_preds),
                    len(np.unique(train_preds)),
                )
            )
            test_probs[np.arange(len(test_preds)), test_preds] = 1
        test_time = (
            int(round(time.time() * 1000))
            - start
            + int(round(getattr(clusterer, "_predict_time_milli", 0)))
        )

        test_acc = clustering_accuracy_score(y_test, test_preds)

        write_clustering_results(
            test_preds,
            test_probs,
            y_test,
            clusterer_name,
            dataset_name,
            results_path,
            full_path=False,
            first_line_clusterer_name=f"{clusterer_name} ({type(clusterer).__name__})",
            split="TEST",
            resample_id=resample_id,
            time_unit="MILLISECONDS",
            first_line_comment=first_comment,
            parameter_info=second,
            clustering_accuracy=test_acc,
            fit_time=fit_time,
            predict_time=test_time,
            benchmark_time=benchmark,
            memory_usage=mem_usage,
            n_classes=n_classes,
            n_clusters=len(test_probs[0]),
        )


def load_and_run_clustering_experiment(
    problem_path,
    results_path,
    dataset,
    clusterer,
    n_clusters=None,
    clusterer_name=None,
    resample_id=0,
    data_transforms=None,
    build_test_file=False,
    write_attributes=False,
    att_max_shape=0,
    benchmark_time=True,
    overwrite=False,
    predefined_resample=False,
    combine_train_test_split=False,
):
    """Load a dataset and run a clustering experiment.

    Function to load a dataset, run a basic clustering experiment for a
    <dataset>/<clusterer>/<resample> combination, and write the results to csv file(s)
    at a given location.

    Parameters
    ----------
    problem_path : str
        Location of problem files, full path.
    results_path : str
        Location of where to write results. Any required directories will be created.
    dataset : str
        Name of problem. Files must be <problem_path>/<dataset>/<dataset>+"_TRAIN.ts",
        same for "_TEST.ts".
    clusterer : BaseClusterer
        Clusterer to be used in the experiment.
    n_clusters : int or None, default=None
        Number of clusters to use if the clusterer has an `n_clusters` parameter.
        If None, the clusterers default is used. If -1, the number of classes in the
        dataset is used.

        The `n_clusters` parameter for attributes which are estimators will also be
        set to this value if it exists.
    clusterer_name : str or None, default=None
        Name of clusterer used in writing results. If None, the name is taken from
        the clusterer.
    resample_id : int, default=0
        Seed for resampling. If set to 0, the default train/test split from file is
        used. Also used in output file name.
    data_transforms : transformer, list of transformers or None, default=None
        Transformer(s) to apply to the data before running the experiment.
        If a list, the transformers are applied in order.
        If None, no transformation is applied.
        Calls fit_transform on the training data and transform on the test data.
    build_test_file : bool, default=False
        Whether to generate test files or not. If true, the clusterer will assign
        clusters to the loaded test data.
    benchmark_time : bool, default=True
        Whether to benchmark the hardware used with a simple function and write the
        results. This will typically take ~2 seconds, but is hardware dependent.
    overwrite : bool, default=False
        If set to False, this will only build results if there is not a result file
        already present. If True, it will overwrite anything already there.
    predefined_resample : bool, default=False
        Read a predefined resample from file instead of performing a resample. If True
        the file format must include the resample_id at the end of the dataset name i.e.
        <problem_path>/<dataset>/<dataset>+<resample_id>+"_TRAIN.ts".
    combine_train_test_split: bool, default=False
        Whether the train/test split should be combined. If True then
        the train/test split is combined into a single train set. If False then the
        train/test split is used as normal.
    """
    if clusterer_name is None:
        clusterer_name = type(clusterer).__name__

    if combine_train_test_split:
        build_test_file = False

    build_test_file, build_train_file = _check_existing_results(
        results_path,
        clusterer_name,
        dataset,
        resample_id,
        overwrite,
        build_test_file,
        True,
    )

    if not build_test_file and not build_train_file:
        warnings.warn("All files exist and not overwriting, skipping.", stacklevel=1)
        return

    X_train, y_train, X_test, y_test, resample = load_experiment_data(
        problem_path, dataset, resample_id, predefined_resample
    )

    if resample:
        X_train, y_train, X_test, y_test = stratified_resample_data(
            X_train, y_train, X_test, y_test, random_state=resample_id
        )

    if write_attributes:
        attribute_file_path = f"{results_path}/{clusterer_name}/Workspace/{dataset}/"
    else:
        attribute_file_path = None

    if combine_train_test_split:
        y_train = np.concatenate((y_train, y_test), axis=None)
        X_train = (
            np.concatenate([X_train, X_test], axis=0)
            if isinstance(X_train, np.ndarray)
            else X_train + X_test
        )
        X_test = None
        y_test = None

    run_clustering_experiment(
        X_train,
        y_train,
        clusterer,
        results_path,
        X_test=X_test,
        y_test=y_test,
        n_clusters=n_clusters,
        clusterer_name=clusterer_name,
        dataset_name=dataset,
        resample_id=resample_id,
        data_transforms=data_transforms,
        build_train_file=build_train_file,
        build_test_file=build_test_file,
        attribute_file_path=attribute_file_path,
        att_max_shape=att_max_shape,
        benchmark_time=benchmark_time,
    )


def run_forecasting_experiment(
    train,
    test,
    forecaster,
    results_path,
    forecaster_name=None,
    dataset_name="N/A",
    random_seed=None,
    attribute_file_path=None,
    att_max_shape=0,
    benchmark_time=True,
):
    """Run a forecasting experiment and save the results to file.

    Function to run a basic forecasting experiment for a
    <dataset>/<forecaster>/<resample> combination and write the results to csv file(s)
    at a given location.

    Parameters
    ----------
    train : pd.DataFrame or np.array
        The series used to train the forecaster.
    test : pd.DataFrame or np.array
        The series used to test the trained forecaster.
    forecaster : BaseForecaster
        Regressor to be used in the experiment.
    results_path : str
        Location of where to write results. Any required directories will be created.
    forecaster_name : str or None, default=None
        Name of forecaster used in writing results. If None, the name is taken from
        the forecaster.
    dataset_name : str, default="N/A"
        Name of dataset.
    random_seed : int or None, default=None
        Indicates what random seed was used as a random_state for the forecaster. Only
        used for the results file name.
    benchmark_time : bool, default=True
        Whether to benchmark the hardware used with a simple function and write the
        results. This will typically take ~2 seconds, but is hardware dependent.
    """
    if not isinstance(forecaster, BaseForecaster):
        raise TypeError("forecaster must be an aeon forecaster.")

    if forecaster_name is None:
        forecaster_name = type(forecaster).__name__

    benchmark = -1
    if benchmark_time:
        benchmark = timing_benchmark(random_state=random_seed)

    first_comment = (
        "Generated by run_forecasting_experiment on "
        f"{datetime.now().strftime('%m/%d/%Y, %H:%M:%S')}"
    )

    second = str(forecaster.get_params()).replace("\n", " ").replace("\r", " ")

    mem_usage, fit_time = record_max_memory(
        forecaster.fit,
        args=(train,),
        interval=MEMRECORD_INTERVAL,
        return_func_time=True,
    )
    fit_time += int(round(getattr(forecaster, "fit_time_milli_", 0)))

    if attribute_file_path is not None:
        estimator_attributes_to_file(
            forecaster, attribute_file_path, max_list_shape=att_max_shape
        )

    start = int(round(time.time() * 1000))
    test_preds = forecaster.predict(np.arange(1, len(test) + 1))
    test_time = (
        int(round(time.time() * 1000))
        - start
        + int(round(getattr(forecaster, "predict_time_milli_", 0)))
    )
    test_preds = test_preds.flatten()

    test_mape = mean_absolute_percentage_error(test, test_preds)

    write_forecasting_results(
        test_preds,
        test,
        forecaster_name,
        dataset_name,
        results_path,
        full_path=False,
        first_line_forecaster_name=f"{forecaster_name} ({type(forecaster).__name__})",
        split="TEST",
        random_seed=random_seed,
        time_unit="MILLISECONDS",
        first_line_comment=first_comment,
        parameter_info=second,
        mape=test_mape,
        fit_time=fit_time,
        predict_time=test_time,
        benchmark_time=benchmark,
        memory_usage=mem_usage,
    )


def load_and_run_forecasting_experiment(
    problem_path,
    results_path,
    dataset,
    forecaster,
    forecaster_name=None,
    random_seed=None,
    write_attributes=False,
    att_max_shape=0,
    benchmark_time=True,
    overwrite=False,
):
    """Load a dataset and run a regression experiment.

    Function to load a dataset, run a basic regression experiment for a
    <dataset>/<regressor/<resample> combination, and write the results to csv file(s)
    at a given location.

    Parameters
    ----------
    problem_path : str
        Location of problem files, full path.
    results_path : str
        Location of where to write results. Any required directories will be created.
    dataset : str
        Name of problem. Files must be <problem_path>/<dataset>/<dataset>+"_TRAIN.csv",
        same for "_TEST.csv".
    forecaster : BaseForecaster
        Regressor to be used in the experiment.
    forecaster_name : str or None, default=None
        Name of forecaster used in writing results. If None, the name is taken from
        the forecaster.
    random_seed : int or None, default=None
        Indicates what random seed was used as a random_state for the forecaster. Only
        used for the results file name.
    benchmark_time : bool, default=True
        Whether to benchmark the hardware used with a simple function and write the
        results. This will typically take ~2 seconds, but is hardware dependent.
    overwrite : bool, default=False
        If set to False, this will only build results if there is not a result file
        already present. If True, it will overwrite anything already there.
    """
    if forecaster_name is None:
        forecaster_name = type(forecaster).__name__

    build_test_file, _ = _check_existing_results(
        results_path,
        forecaster_name,
        dataset,
        random_seed,
        overwrite,
        True,
        False,
    )

    if not build_test_file:
        warnings.warn("All files exist and not overwriting, skipping.", stacklevel=1)
        return

    if write_attributes:
        attribute_file_path = f"{results_path}/{forecaster_name}/Workspace/{dataset}/"
    else:
        attribute_file_path = None

    train = pd.read_csv(
        f"{problem_path}/{dataset}/{dataset}_TRAIN.csv", index_col=0
    ).squeeze("columns")
    train = train.astype(float).to_numpy()
    test = pd.read_csv(
        f"{problem_path}/{dataset}/{dataset}_TEST.csv", index_col=0
    ).squeeze("columns")
    test = test.astype(float).to_numpy()

    run_forecasting_experiment(
        train,
        test,
        forecaster,
        results_path,
        forecaster_name=forecaster_name,
        dataset_name=dataset,
        random_seed=random_seed,
        attribute_file_path=attribute_file_path,
        att_max_shape=att_max_shape,
        benchmark_time=benchmark_time,
    )
