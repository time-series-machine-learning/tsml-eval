"""Plan the matched DAMI regression studies or explicitly run one task."""

import argparse
import csv
import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

from tsml_eval.utils.datasets import load_experiment_data
from tsml_eval.utils.memory_recorder import record_max_memory
from tsml_eval.utils.resampling import resample_data
from tsml_eval.utils.results_writing import write_regression_results

from ._strider_regressor import ARMS, STRIDERRegressor

WINDOW = 100
ORIGINS = 30


def _names(folder, filename, expected):
    names = (folder / filename).read_text(encoding="utf-8").splitlines()
    if len(names) != expected or len(set(names)) != expected or "" in names:
        raise ValueError(f"Expected {expected} distinct names in {filename}")
    return names


def plan(manifests, archive, all_resamples=False):
    """Check the paper's matched populations before constructing the task list."""
    tser = _names(manifests, "tser58.txt", 58)
    tsfr = _names(manifests, "tsfr100.txt", 100)
    for dataset in tser:
        for split in ("TRAIN", "TEST"):
            path = archive / dataset / f"{dataset}_{split}.ts"
            if not path.is_file():
                raise FileNotFoundError(path)
    series = {}
    with (manifests / "tsfr100_series.csv").open(newline="") as stream:
        for name, *values in csv.reader(stream):
            data = np.asarray(values, dtype=float)
            if (
                name in series
                or not np.isfinite(data).all()
                or len(data) <= WINDOW + ORIGINS + 1
            ):
                raise ValueError(f"Invalid forecasting series {name}")
            series[name] = data
    if set(series) != set(tsfr):
        raise ValueError("Forecasting series do not match tsfr100.txt")
    tasks = [("TSER", name, 0) for name in tser]
    tasks.extend((variant, name, 0) for variant in ("TSFR", "d-TSFR") for name in tsfr)
    if all_resamples:
        tasks.extend(("TSER", name, split) for split in range(1, 30) for name in tser)
    return tasks, series


def rolling_predictions(series, estimator, difference=False, *, origins=ORIGINS):
    """Refit on past windows for each origin, scoring only on the original scale."""
    series = np.asarray(series, dtype=float)
    if origins < 1 or len(series) - origins <= WINDOW + int(difference):
        raise ValueError("Insufficient history for rolling forecasts")
    rows = []
    for origin in range(len(series) - origins, len(series)):
        past = series[:origin]
        base = np.diff(past) if difference else past
        windows = np.lib.stride_tricks.sliding_window_view(base, WINDOW + 1)
        train = windows[:, None, :-1].copy()
        target = windows[:, -1].copy()
        query = base[-WINDOW:].reshape(1, 1, WINDOW).copy()
        fitted = clone(estimator).fit(train, target)
        prediction = fitted.predict(query)[0]
        if difference:
            prediction += past[-1]
        rows.append((origin, series[origin], prediction))
    return np.asarray(rows)


def forecast_metrics(rows):
    """Aggregate the rolling errors within a single series before ranking."""
    actual, predicted = rows[:, 1:].T
    denominator = np.abs(actual) + np.abs(predicted)
    terms = np.divide(
        200 * np.abs(actual - predicted),
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0,
    )
    return dict(
        mse=mean_squared_error(actual, predicted),
        mae=mean_absolute_error(actual, predicted),
        smape=float(terms.mean()),
    )


def run_task(task, archive, series, results, arm="STRIDER"):
    """Publish one complete test file, keeping both forecasting variants separate."""
    kind, dataset, split = task
    # The settings of the first study: 11 points, and no clipping, as a forecast can
    # leave the training range.
    model = STRIDERRegressor(
        quality=ARMS[arm], random_state=split, lengths=None, target_rule=None
    )
    name = "d-" + arm if kind == "d-TSFR" else arm
    folder = results / kind.removeprefix("d-") / name / "Predictions" / dataset
    filename = f"testResample{split}.csv" if kind == "TSER" else "forecasts.csv"
    path = folder / filename
    if path.exists():
        raise FileExistsError(path)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp, threadpool_limits(limits=1):
        output = Path(tmp) / filename
        if kind == "TSER":
            X, y, test, actual, resample = load_experiment_data(
                str(archive), dataset, split, False
            )
            if resample:
                X, y, test, actual = resample_data(
                    X, y, test, actual, random_state=split
                )
            memory, fit_ms = record_max_memory(
                model.fit, args=[X, y], return_func_time=True
            )
            start = perf_counter()
            predictions = model.predict(test)
            predict_ms = round(1000 * (perf_counter() - start))
            metrics = dict(
                rmse=float(np.sqrt(mean_squared_error(actual, predictions))),
                mae=mean_absolute_error(actual, predictions),
                r2=r2_score(actual, predictions),
            )
            write_regression_results(
                predictions,
                actual,
                name,
                dataset,
                tmp,
                split="TEST",
                resample_id=split,
                time_unit="MILLISECONDS",
                parameter_info=json.dumps(model.get_params()),
                mse=mean_squared_error(actual, predictions),
                fit_time=fit_ms,
                predict_time=predict_ms,
                memory_usage=memory,
            )
        else:
            rows = rolling_predictions(series[dataset], model, kind == "d-TSFR")
            metrics = forecast_metrics(rows)
            with output.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["origin", "actual", "predicted"])
                for origin, actual, prediction in rows:
                    writer.writerow([int(origin), actual, prediction])
        output.replace(path)
    return metrics


def main():
    """Default to a read-only inventory. Execution requires a single task ID."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--all-resamples", action="store_true")
    parser.add_argument("--results", type=Path)
    parser.add_argument("--run-task", type=int)
    parser.add_argument("--arm", choices=ARMS, default="STRIDER")
    args = parser.parse_args()
    tasks, series = plan(args.manifests, args.archive, args.all_resamples)
    if args.run_task is None:
        for i, task in enumerate(tasks):
            print(i, *task, sep="\t")
        return
    if args.results is None or not 0 <= args.run_task < len(tasks):
        parser.error("Provide --results and a valid zero-based task ID")
    task = tasks[args.run_task]
    metrics = run_task(task, args.archive, series, args.results, args.arm)
    print(json.dumps(metrics, allow_nan=False))


if __name__ == "__main__":
    main()
