"""Run STRIDERRegressor as regression_experiments does, and save each head as well.

Beside the usual test file of ``<name>``, one fit gives test and train files for
``<name>-Forest`` and ``<name>-Ridge``. The train files hold out-of-bag and leave-one-out
predictions, to test weights for the average. They are made after the fit and predict
that are timed. Fit time and memory are only in the file of ``<name>``.
"""

import os
import sys

# Before numpy is imported, as in regression_experiments.
for _name in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"):
    os.environ[f"{_name}_NUM_THREADS"] = "1"

from pathlib import Path

import numba
from sklearn.metrics import mean_squared_error

from tsml_eval.experiments import get_regressor_by_name, run_regression_experiment
from tsml_eval.utils.arguments import parse_args
from tsml_eval.utils.datasets import load_experiment_data
from tsml_eval.utils.resampling import resample_data
from tsml_eval.utils.results_writing import write_regression_results

HEADS = {"forest": "-Forest", "ridge": "-Ridge"}


def outputs(results, name, dataset, resample):
    """Every file one task writes."""

    def path(arm, split):
        folder = Path(results) / arm / "Predictions" / dataset
        return folder / f"{split}Resample{resample}.csv"

    heads = [name + suffix for suffix in HEADS.values()]
    return [path(name, "test")] + [path(h, s) for h in heads for s in ("test", "train")]


def run(data, results, name, dataset, resample, overwrite=False, **kwargs):
    """Fit once and write the five files, unless all are there."""
    if not overwrite and all(p.is_file() for p in outputs(results, name, dataset, resample)):
        print("Ignoring, results already present")
        return
    X_train, y_train, X_test, y_test, again = load_experiment_data(
        data, dataset, resample, False
    )
    if again:
        X_train, y_train, X_test, y_test = resample_data(
            X_train, y_train, X_test, y_test, random_state=resample
        )
    y_train, y_test = y_train.astype(float), y_test.astype(float)
    model = get_regressor_by_name(name, random_state=resample, n_jobs=1, **kwargs)
    run_regression_experiment(
        X_train,
        y_train,
        X_test,
        y_test,
        model,
        str(results),
        regressor_name=name,
        dataset_name=dataset,
        resample_id=resample,
    )
    # Kept from the timed predict; train_predictions does not change them.
    parts = {
        "TEST": (y_test, model.heads_),
        "TRAIN": (y_train, model.train_predictions(X_train, y_train)),
    }
    for head, suffix in HEADS.items():
        for split, (y, predictions) in parts.items():
            write_regression_results(
                predictions[head],
                y,
                name + suffix,
                dataset,
                str(results),
                full_path=False,
                split=split,
                resample_id=resample,
                time_unit="MILLISECONDS",
                first_line_comment=f"The {head} of {name}. Times are in its own file.",
                parameter_info=str(model.get_params()),
                mse=mean_squared_error(y, predictions[head]),
                train_estimate_method=(
                    ""
                    if split == "TEST"
                    else "OOB" if head == "forest" else "LOOCV"
                ),
            )


if __name__ == "__main__":
    print("Input args = ", sys.argv[1:])
    numba.set_num_threads(1)
    args = parse_args(sys.argv[1:])
    run(
        args.data_path,
        args.results_path,
        args.estimator_name,
        args.dataset_name,
        args.resample_id,
        args.overwrite,
        **args.kwargs,
    )
