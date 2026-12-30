"""Functions to perform machine learning/data mining experiments.

Results are saved in a standardised format used by tsml.
"""

__maintainer__ = ["TonyBagnall", "MatthewMiddlehurst"]
__all__ = [
    "run_classification_experiment",
    "load_and_run_classification_experiment",
    "run_regression_experiment",
    "load_and_run_regression_experiment",
    "run_clustering_experiment",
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
from sklearn.base import (
    BaseEstimator,
    clone,
    is_classifier,
    is_clusterer,
    is_regressor,
)
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_percentage_error,
    mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold

from tsml_eval.estimators.classification._sklearn import SklearnToAeonClassifier
from tsml_eval.estimators.clustering._sklearn import SklearnToAeonClusterer
from tsml_eval.estimators.regression._sklearn import SklearnToAeonRegressor
from tsml_eval.utils.datasets import load_experiment_data, load_subject_ids
from tsml_eval.utils.experiments import (
    _attributes_path,
    _check_existing_results,
    _convert_collection,
    _convert_series,
    _fit_is_empty,
    _index_cases,
    estimator_attributes_to_file,
    timing_benchmark,
)
from tsml_eval.utils.memory_recorder import record_max_memory
from tsml_eval.utils.resampling import (
    resample_data,
    stratified_resample_data,
    subject_resample_data,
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
    extra_comment=None,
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
        Resample id used in the output file names. The data is not resampled.
    data_transforms : transformer, list of transformers or None, default=None
        Transformer(s) to apply to the data before running the experiment.
        If a list, the transformers are applied in order.
        If None, no transformation is applied.
        Calls fit_transform on the training data and transform on the test data.
        A cross-validated train estimate refits clones of the transforms in each
        fold, unless every transform has the aeon ``fit_is_empty`` tag and
        ``transform_train_only`` is False.
    transform_train_only : bool, default=False
        If True, the data transforms are only applied to the training data.
    build_test_file : bool, default=True
        Whether to generate test files or not.
    build_train_file : bool, default=False
        Whether to generate train files or not. The train estimate is the classifier's
        own if it can produce one, otherwise a cross-validation on the train data with
        up to 10 folds.
    ignore_custom_train_estimate : bool, default=False
        Whether to ignore the classifier's own train estimate. If False and the
        classifier has the ``capability:train_estimate`` tag, the train file uses its
        own estimate. Otherwise, a cross-validation on the train data is used.
    attribute_file_path : str or None, default=None
        Directory to write the fitted classifier's attributes to using
        ``estimator_attributes_to_file``. Attributes are only written when
        ``build_test_file`` is True. If None, no attributes are written.
    att_max_shape : int, default=0
        Maximum list shape when writing attributes, passed to
        ``estimator_attributes_to_file`` as ``max_list_shape``. At 0, estimators in
        lists are not written. At 1, estimators in one-dimensional lists are written.
    benchmark_time : bool, default=True
        Whether to benchmark the hardware used with a simple function and write the
        results. This will typically take ~2 seconds, but is hardware dependent.
    extra_comment : str or None, default=None
        Text appended to the comment on the first line of the results files.
    """
    if not build_test_file and not build_train_file:
        raise ValueError(
            "Both test_file and train_file are set to False. "
            "At least one must be written."
        )

    if classifier_name is None:
        classifier_name = type(classifier).__name__

    X_train = _convert_collection(X_train)
    X_test = _convert_collection(X_test)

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

    le = preprocessing.LabelEncoder()
    y_train = le.fit_transform(y_train)
    y_test = le.transform(y_test)
    encoder_dict = {label: i for i, label in enumerate(le.classes_)}

    # the CV train estimate refits transforms in each fold unless fit learns nothing
    X_cv, y_cv, fold_transforms = X_train, y_train, []
    if data_transforms is not None:
        if not isinstance(data_transforms, list):
            data_transforms = [data_transforms]

        X_train, y_train, X_test, y_test = _transform_data(
            data_transforms, X_train, y_train, X_test, y_test, transform_train_only
        )

        if transform_train_only or not _fit_is_empty(data_transforms):
            fold_transforms = data_transforms
        else:
            X_cv, y_cv = X_train, y_train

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
        f"Data transformers: {str(data_transforms)}."
    )
    if extra_comment is not None:
        first_comment += f" {extra_comment}"
    first_comment = first_comment.replace("\n", " ").replace("\r", " ")

    second = str(classifier.get_params()).replace("\n", " ").replace("\r", " ")

    if build_train_file:
        cv_size = 10
        start = int(round(time.time() * 1000))
        if use_fit_predict:
            estimate = []
            mem_usage, fit_and_train_time = record_max_memory(
                lambda: estimate.append(classifier.fit_predict_proba(X_train, y_train)),
                interval=MEMRECORD_INTERVAL,
                return_func_time=True,
            )
            train_probs = estimate[0]
            needs_fit = False
            if hasattr(classifier, "fit_time_millis_"):
                fit_time = classifier.fit_time_millis_
        else:
            _, counts = np.unique(y_cv, return_counts=True)
            cv_size = min(cv_size, max(2, int(np.min(counts))))

            train_probs = np.zeros((len(y_cv), n_classes))
            for train, val in StratifiedKFold(n_splits=cv_size).split(X_cv, y_cv):
                X_fold, y_fold, X_val, _ = _transform_data(
                    [clone(t) for t in fold_transforms],
                    _index_cases(X_cv, train),
                    y_cv[train],
                    _index_cases(X_cv, val),
                    y_cv[val],
                    transform_train_only,
                )
                fold_classifier = clone(classifier).fit(X_fold, y_fold)
                train_probs[np.ix_(val, fold_classifier.classes_)] = (
                    fold_classifier.predict_proba(X_val)
                )
            train_time = int(round(time.time() * 1000)) - start

        y_est = y_train if use_fit_predict else y_cv
        train_preds = np.unique(y_est)[np.argmax(train_probs, axis=1)]
        train_acc = accuracy_score(y_est, train_preds)

        write_classification_results(
            train_preds,
            train_probs,
            y_est,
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
            train_estimate_method="Custom" if use_fit_predict else f"{cv_size}F-CV",
            train_estimate_time=train_time,
            fit_and_estimate_time=fit_and_train_time,
        )

    if build_test_file:
        if needs_fit:
            mem_usage, fit_time = record_max_memory(
                classifier.fit,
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
        If True, the data transforms are only applied to the training data.
    build_train_file : bool, default=False
        Whether to generate train files or not. The train estimate is the classifier's
        own if it can produce one, otherwise a cross-validation on the train data with
        up to 10 folds.
    write_attributes : bool, default=False
        Whether to write the fitted classifier's attributes to
        ``<results_path>/<classifier_name>/Workspace/<dataset>/Resample<resample_id>/``.
        Attributes are only written when the test file is built.
    att_max_shape : int, default=0
        Maximum list shape when writing attributes, passed to
        ``estimator_attributes_to_file`` as ``max_list_shape``. At 0, estimators in
        lists are not written. At 1, estimators in one-dimensional lists are written.
    benchmark_time : bool, default=True
        Whether to benchmark the hardware used with a simple function and write the
        results. This will typically take ~2 seconds, but is hardware dependent.
    overwrite : bool, default=False
        If False, existing result files are skipped. If True, existing files are
        overwritten.
    predefined_resample : bool, default=False
        Read a predefined resample from file instead of performing a resample. If True
        the file format must include the resample_id at the end of the dataset name i.e.
        <problem_path>/<dataset>/<dataset>+<resample_id>+"_TRAIN.ts".
    subject_resample : bool, default=False
        Resample by subject: every subject is kept on one side of the split, with as
        many test subjects as the default split (see ``subject_resample_indices``).
        Needs subject IDs (<problem_path>/<dataset>/<dataset>+"_id_TRAIN.txt" and
        "_id_TEST.txt") and a default split with no subject on both sides.
    """
    if classifier_name is None:
        classifier_name = type(classifier).__name__
    if subject_resample and predefined_resample:
        raise ValueError("subject_resample cannot be used with predefined_resample")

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
        warnings.warn("All files exist and not overwriting, skipping.", stacklevel=2)
        return

    X_train, y_train, X_test, y_test, resample = load_experiment_data(
        problem_path, dataset, resample_id, predefined_resample
    )

    if subject_resample:
        subjects = load_subject_ids(problem_path, dataset)
        if subjects is None:
            raise ValueError(f"subject_resample needs subject ID files for {dataset}")
        X_train, y_train, X_test, y_test = subject_resample_data(
            X_train, y_train, X_test, y_test, subjects, resample_id
        )
    elif resample:
        X_train, y_train, X_test, y_test = stratified_resample_data(
            X_train, y_train, X_test, y_test, random_state=resample_id
        )

    if write_attributes:
        attribute_file_path = _attributes_path(
            results_path, classifier_name, dataset, resample_id
        )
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
    )


def run_regression_experiment(
    X_train: np.ndarray | list,
    y_train: np.ndarray,
    X_test: np.ndarray | list,
    y_test: np.ndarray,
    regressor,
    results_path,
    regressor_name=None,
    dataset_name="N/A",
    resample_id=None,
    data_transforms=None,
    build_test_file=True,
    build_train_file=False,
    ignore_custom_train_estimate=False,
    attribute_file_path=None,
    att_max_shape=0,
    benchmark_time=True,
    extra_comment=None,
):
    """Run a regression experiment and save the results to file.

    Function to run a basic regression experiment for a
    <dataset>/<regressor>/<resample> combination and write the results to csv file(s)
    at a given location.

    Parameters
    ----------
    X_train : np.ndarray or list of np.ndarray
        The data to train the regressor. Numpy array or list of numpy arrays in the
        ``aeon`` data format.
    y_train : np.array
        Training data target values. One value per case in the training data using the
        same ordering.
    X_test : np.ndarray or list of np.ndarray
        The data used to test the trained regressor. Numpy array or list of numpy
        arrays in the ``aeon`` data format.
    y_test : np.array
        Testing data target values. One value per case in the testing data using the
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
        Resample id used in the output file names. The data is not resampled.
    data_transforms : transformer, list of transformers or None, default=None
        Transformer(s) to apply to the data before running the experiment.
        If a list, the transformers are applied in order.
        If None, no transformation is applied.
        Calls fit_transform on the training data and transform on the test data.
        A cross-validated train estimate refits clones of the transforms in each
        fold, unless every transform has the aeon ``fit_is_empty`` tag.
    build_test_file : bool, default=True
        Whether to generate test files or not.
    build_train_file : bool, default=False
        Whether to generate train files or not. The train estimate is the regressor's
        own if it can produce one, otherwise a cross-validation on the train data with
        up to 10 folds.
    ignore_custom_train_estimate : bool, default=False
        Whether to ignore the regressor's own train estimate. If False and the
        regressor has the ``capability:train_estimate`` tag, the train file uses its
        own estimate. Otherwise, a cross-validation on the train data is used.
    attribute_file_path : str or None, default=None
        Directory to write the fitted regressor's attributes to using
        ``estimator_attributes_to_file``. Attributes are only written when
        ``build_test_file`` is True. If None, no attributes are written.
    att_max_shape : int, default=0
        Maximum list shape when writing attributes, passed to
        ``estimator_attributes_to_file`` as ``max_list_shape``. At 0, estimators in
        lists are not written. At 1, estimators in one-dimensional lists are written.
    benchmark_time : bool, default=True
        Whether to benchmark the hardware used with a simple function and write the
        results. This will typically take ~2 seconds, but is hardware dependent.
    extra_comment : str or None, default=None
        Text appended to the comment on the first line of the results files.
    """
    if not build_test_file and not build_train_file:
        raise ValueError(
            "Both test_file and train_file are set to False. "
            "At least one must be written."
        )

    if regressor_name is None:
        regressor_name = type(regressor).__name__

    X_train = _convert_collection(X_train)
    X_test = _convert_collection(X_test)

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

    # the CV train estimate refits transforms in each fold unless fit learns nothing
    X_cv, y_cv, fold_transforms = X_train, y_train, []
    if data_transforms is not None:
        if not isinstance(data_transforms, list):
            data_transforms = [data_transforms]

        X_train, y_train, X_test, y_test = _transform_data(
            data_transforms, X_train, y_train, X_test, y_test, False
        )

        if not _fit_is_empty(data_transforms):
            fold_transforms = data_transforms
        else:
            X_cv, y_cv = X_train, y_train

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
        f"{datetime.now().strftime('%m/%d/%Y, %H:%M:%S')}. "
        f"Data transformers: {str(data_transforms)}."
    )
    if extra_comment is not None:
        first_comment += f" {extra_comment}"
    first_comment = first_comment.replace("\n", " ").replace("\r", " ")

    second = str(regressor.get_params()).replace("\n", " ").replace("\r", " ")

    if build_train_file:
        cv_size = min(10, len(y_cv))
        start = int(round(time.time() * 1000))
        if use_fit_predict:
            train_preds = regressor.fit_predict(X_train, y_train)
            needs_fit = False
            fit_and_train_time = int(round(time.time() * 1000)) - start
        else:
            train_preds = np.zeros(len(y_cv))
            for train, val in KFold(n_splits=cv_size).split(X_cv):
                X_fold, y_fold, X_val, _ = _transform_data(
                    [clone(t) for t in fold_transforms],
                    _index_cases(X_cv, train),
                    y_cv[train],
                    _index_cases(X_cv, val),
                    y_cv[val],
                    False,
                )
                train_preds[val] = clone(regressor).fit(X_fold, y_fold).predict(X_val)
            train_time = int(round(time.time() * 1000)) - start

        y_est = y_train if use_fit_predict else y_cv
        train_mse = mean_squared_error(y_est, train_preds)

        write_regression_results(
            train_preds,
            y_est,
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
        Whether to generate train files or not. The train estimate is the regressor's
        own if it can produce one, otherwise a cross-validation on the train data with
        up to 10 folds.
    write_attributes : bool, default=False
        Whether to write the fitted regressor's attributes to
        ``<results_path>/<regressor_name>/Workspace/<dataset>/Resample<resample_id>/``.
        Attributes are only written when the test file is built.
    att_max_shape : int, default=0
        Maximum list shape when writing attributes, passed to
        ``estimator_attributes_to_file`` as ``max_list_shape``. At 0, estimators in
        lists are not written. At 1, estimators in one-dimensional lists are written.
    benchmark_time : bool, default=True
        Whether to benchmark the hardware used with a simple function and write the
        results. This will typically take ~2 seconds, but is hardware dependent.
    overwrite : bool, default=False
        If False, existing result files are skipped. If True, existing files are
        overwritten.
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
        warnings.warn("All files exist and not overwriting, skipping.", stacklevel=2)
        return

    X_train, y_train, X_test, y_test, resample = load_experiment_data(
        problem_path, dataset, resample_id, predefined_resample
    )

    if resample:
        X_train, y_train, X_test, y_test = resample_data(
            X_train, y_train, X_test, y_test, random_state=resample_id
        )

    if write_attributes:
        attribute_file_path = _attributes_path(
            results_path, regressor_name, dataset, resample_id
        )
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
    extra_comment=None,
):
    """Run a clustering experiment and save the results to file.

    Function to run a basic clustering experiment for a
    <dataset>/<clusterer>/<resample> combination and write the results to csv file(s)
    at a given location.

    Parameters
    ----------
    X_train : np.ndarray or list of np.ndarray
        The data to train the clusterer. Numpy array or list of numpy arrays in the
        ``aeon`` data format.
    y_train : np.array
        Training data class labels. One label per case in the training data using the
        same ordering.
    clusterer : BaseClusterer
        Clusterer to be used in the experiment.
    results_path : str
        Location of where to write results. Any required directories will be created.
    X_test : np.ndarray, list of np.ndarray or None, default=None
        The data used to test the trained clusterer. Numpy array or list of numpy
        arrays in the ``aeon`` data format.
    y_test : np.array or None, default=None
        Testing data class labels. One label per case in the testing data using the
        same ordering.
    n_clusters : int or None, default=None
        Number of clusters to use if the clusterer has an `n_clusters` parameter.
        If None, the clusterer's default is used. If -1, the number of classes in the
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
        Resample id used in the output file names. The data is not resampled.
    data_transforms : transformer, list of transformers or None, default=None
        Transformer(s) to apply to the data before running the experiment.
        If a list, the transformers are applied in order.
        If None, no transformation is applied.
        Calls fit_transform on the training data and transform on the test data.
    build_test_file : bool, default=False
        Whether to generate test files or not. If True, X_test and y_test must be
        provided, and the clusterer must be able to predict unseen cases.
    build_train_file : bool, default=True
        Whether to generate train files or not. The clusterer is fit using train data
        regardless of input.
    attribute_file_path : str or None, default=None
        Directory to write the fitted clusterer's attributes to using
        ``estimator_attributes_to_file``. If None, no attributes are written.
    att_max_shape : int, default=0
        Maximum list shape when writing attributes, passed to
        ``estimator_attributes_to_file`` as ``max_list_shape``. At 0, estimators in
        lists are not written. At 1, estimators in one-dimensional lists are written.
    benchmark_time : bool, default=True
        Whether to benchmark the hardware used with a simple function and write the
        results. This will typically take ~2 seconds, but is hardware dependent.
    extra_comment : str or None, default=None
        Text appended to the comment on the first line of the results files.
    """
    if not build_test_file and not build_train_file:
        raise ValueError(
            "Both test_file and train_file are set to False. "
            "At least one must be written."
        )

    if clusterer_name is None:
        clusterer_name = type(clusterer).__name__

    X_train = _convert_collection(X_train)
    if X_test is not None:
        X_test = _convert_collection(X_test)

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
            can_predict = clusterer.get_tag("capability:predict")
    else:
        raise TypeError("clusterer must be a tsml, aeon or sklearn clusterer.")

    if build_test_file and (X_test is None or y_test is None):
        raise ValueError("Test data and labels not provided, cannot build test file.")
    if build_test_file and not can_predict:
        raise ValueError(
            f"{clusterer_name} cannot predict unseen cases, cannot build test file. "
            "Set build_test_file to False or combine the train and test split."
        )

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
        f"Encoder dictionary: {str(encoder_dict)}. "
        f"Data transformers: {str(data_transforms)}."
    )
    if extra_comment is not None:
        first_comment += f" {extra_comment}"
    first_comment = first_comment.replace("\n", " ").replace("\r", " ")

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
        If None, the clusterer's default is used. If -1, the number of classes in the
        dataset is used.

        The `n_clusters` parameter for arguments which are estimators will also be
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
        Whether to generate test files or not. If True, the clusterer will assign
        clusters to the loaded test data, so it must be able to predict unseen cases.
    write_attributes : bool, default=False
        Whether to write the fitted clusterer's attributes to
        ``<results_path>/<clusterer_name>/Workspace/<dataset>/Resample<resample_id>/``.
    att_max_shape : int, default=0
        Maximum list shape when writing attributes, passed to
        ``estimator_attributes_to_file`` as ``max_list_shape``. At 0, estimators in
        lists are not written. At 1, estimators in one-dimensional lists are written.
    benchmark_time : bool, default=True
        Whether to benchmark the hardware used with a simple function and write the
        results. This will typically take ~2 seconds, but is hardware dependent.
    overwrite : bool, default=False
        If False, existing result files are skipped. If True, existing files are
        overwritten.
    predefined_resample : bool, default=False
        Read a predefined resample from file instead of performing a resample. If True
        the file format must include the resample_id at the end of the dataset name i.e.
        <problem_path>/<dataset>/<dataset>+<resample_id>+"_TRAIN.ts".
    combine_train_test_split : bool, default=False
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
        warnings.warn("All files exist and not overwriting, skipping.", stacklevel=2)
        return

    X_train, y_train, X_test, y_test, resample = load_experiment_data(
        problem_path, dataset, resample_id, predefined_resample
    )

    if resample:
        X_train, y_train, X_test, y_test = stratified_resample_data(
            X_train, y_train, X_test, y_test, random_state=resample_id
        )

    if write_attributes:
        attribute_file_path = _attributes_path(
            results_path, clusterer_name, dataset, resample_id
        )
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
    extra_comment=None,
    forecasting_strategy="iterative",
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
        Forecaster to be used in the experiment.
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
    attribute_file_path : str or None, default=None
        Directory to write the fitted forecaster's attributes to using
        ``estimator_attributes_to_file``. If None, no attributes are written.
    att_max_shape : int, default=0
        Maximum list shape when writing attributes, passed to
        ``estimator_attributes_to_file`` as ``max_list_shape``. At 0, estimators in
        lists are not written. At 1, estimators in one-dimensional lists are written.
    benchmark_time : bool, default=True
        Whether to benchmark the hardware used with a simple function and write the
        results. This will typically take ~2 seconds, but is hardware dependent.
    extra_comment : str or None, default=None
        Text appended to the comment on the first line of the results files.
    forecasting_strategy : str, default="iterative"
        How the test series is forecast from the train series. One of
        ``"iterative"``, ``"direct"`` or ``"series_to_series"``, which use the
        forecaster's ``iterative_forecast``, ``direct_forecast`` or
        ``series_to_series_forecast`` method. The forecaster must support the
        strategy. ``iterative_forecast`` and ``direct_forecast`` fit the forecaster
        again, and this time is included in the predict time.
    """
    from aeon.forecasting.base import (
        DirectForecastingMixin,
        IterativeForecastingMixin,
        SeriesToSeriesForecastingMixin,
    )

    if not isinstance(forecaster, BaseForecaster):
        raise TypeError("forecaster must be an aeon forecaster.")

    if forecasting_strategy == "iterative":
        strategy_mixin = IterativeForecastingMixin
    elif forecasting_strategy == "direct":
        strategy_mixin = DirectForecastingMixin
    elif forecasting_strategy == "series_to_series":
        strategy_mixin = SeriesToSeriesForecastingMixin
    else:
        raise ValueError(
            "forecasting_strategy must be one of 'iterative', 'direct' or "
            f"'series_to_series', got '{forecasting_strategy}'."
        )
    if not isinstance(forecaster, strategy_mixin):
        raise ValueError(
            f"{type(forecaster).__name__} does not support the "
            f"'{forecasting_strategy}' forecasting strategy."
        )

    if forecaster_name is None:
        forecaster_name = type(forecaster).__name__

    train = _convert_series(train)
    test = _convert_series(test)

    benchmark = -1
    if benchmark_time:
        benchmark = timing_benchmark(random_state=random_seed)

    first_comment = (
        "Generated by run_forecasting_experiment on "
        f"{datetime.now().strftime('%m/%d/%Y, %H:%M:%S')}. "
        f"Forecasting strategy: {forecasting_strategy}."
    )
    if extra_comment is not None:
        first_comment += f" {extra_comment}"
    first_comment = first_comment.replace("\n", " ").replace("\r", " ")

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
    if forecasting_strategy == "iterative":
        test_preds = forecaster.iterative_forecast(train, len(test))
    elif forecasting_strategy == "direct":
        test_preds = forecaster.direct_forecast(train, len(test))
    else:
        test_preds = forecaster.series_to_series_forecast(train, len(test))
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
    forecasting_strategy="iterative",
):
    """Load a dataset and run a forecasting experiment.

    Function to load a dataset, run a basic forecasting experiment for a
    <dataset>/<forecaster>/<resample> combination, and write the results to csv file(s)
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
        Forecaster to be used in the experiment.
    forecaster_name : str or None, default=None
        Name of forecaster used in writing results. If None, the name is taken from
        the forecaster.
    random_seed : int or None, default=None
        Indicates what random seed was used as a random_state for the forecaster. Only
        used for the results file and attribute directory names.
    write_attributes : bool, default=False
        Whether to write the fitted forecaster's attributes to
        ``<results_path>/<forecaster_name>/Workspace/<dataset>/Resample<random_seed>/``,
        or to a ``Results`` directory in place of ``Resample<random_seed>`` if
        ``random_seed`` is None.
    att_max_shape : int, default=0
        Maximum list shape when writing attributes, passed to
        ``estimator_attributes_to_file`` as ``max_list_shape``. At 0, estimators in
        lists are not written. At 1, estimators in one-dimensional lists are written.
    benchmark_time : bool, default=True
        Whether to benchmark the hardware used with a simple function and write the
        results. This will typically take ~2 seconds, but is hardware dependent.
    overwrite : bool, default=False
        If False, existing result files are skipped. If True, existing files are
        overwritten.
    forecasting_strategy : str, default="iterative"
        How the test series is forecast from the train series. One of
        ``"iterative"``, ``"direct"`` or ``"series_to_series"``. See
        ``run_forecasting_experiment``.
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
        warnings.warn("All files exist and not overwriting, skipping.", stacklevel=2)
        return

    if write_attributes:
        attribute_file_path = _attributes_path(
            results_path, forecaster_name, dataset, random_seed
        )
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
        forecasting_strategy=forecasting_strategy,
    )


def _transform_data(transforms, X_train, y_train, X_test, y_test, train_only):
    """Fit transforms in order on the train data and apply them to the test data."""
    n_cases_test = get_n_cases(X_test)
    for transform in transforms:
        transform_results = transform.fit_transform(X_train, y_train)
        if isinstance(transform_results, tuple) and len(transform_results) == 2:
            # If the transformer returns a tuple of length 2, assume it is (X, y)
            X_train, y_train = transform_results
        else:
            X_train = transform_results

        if not train_only:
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

    return X_train, y_train, X_test, y_test
