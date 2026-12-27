"""STRIDER regressors as rolling one-step forecasters on LSSH-98 (brief: tsml-eval ajb/stc HYDRA_FORECASTING.md).

Methods (brief's table): STRIDER, d-STRIDER, STRIDER-RankSplit, d-STRIDER-RankSplit. Each uses
``regression.rolling_predictions`` from the pinned tsml-eval (100 lags as one channel, the final 30
observations as origins, oldest first, refit at every origin on observations strictly before it; ``d-``
differences inputs and target and adds the last level back). Defaults, random_state=0, one thread.

One task = (method, series), run in a fresh process so ``ru_maxrss`` is the peak over that task's 30 refits
(it includes the interpreter and imports). Fit and predict times are measured per refit by wrapping the
estimator, summed over the 30 refits, in milliseconds. Output per task, written under a temporary name and
then renamed: ``<out>/<method>/Predictions/<series>/testResample0.csv`` (tsml-eval forecasting format).
Finished files are skipped, so a rerun resumes. Longest series first.

    PYTHONPATH=<aeon 276368489>:<tsml-eval worktree> python run_strider_lssh.py --out DIR --series FILE \\
        --data TSFR100_CSV --methods d-STRIDER d-STRIDER-RankSplit --workers 60 [--origins 1]
"""
import argparse
import json
import os
import resource
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np  # noqa: E402

METHODS = {"STRIDER": ("STRIDER", False), "d-STRIDER": ("STRIDER", True),
           "STRIDER-RankSplit": ("STRIDER-RankSplit", False), "d-STRIDER-RankSplit": ("STRIDER-RankSplit", True)}


def load_series(path):
    out = {}
    for line in open(path):
        p = line.rstrip("\n").split(",")
        out[p[0]] = np.array([float(x) for x in p[1:] if x != ""])
    return out


class Timed:
    """Wraps the regressor so each refit's fit and predict times are recorded (clone keeps the log)."""

    log = []

    def __init__(self, est):
        self.est = est

    def get_params(self, deep=True):
        return {"est": self.est}

    def set_params(self, **p):
        self.est = p.get("est", self.est)
        return self

    def fit(self, X, y):
        from sklearn.base import clone
        t = time.perf_counter()
        self.fitted_ = clone(self.est).fit(X, y)
        Timed.log.append(("fit", time.perf_counter() - t))
        return self

    def predict(self, X):
        t = time.perf_counter()
        p = self.fitted_.predict(X)
        Timed.log.append(("predict", time.perf_counter() - t))
        return p


def task(method, name, y, out, origins):
    from tsml_eval._wip.shapelet_transform.regression import rolling_predictions
    from tsml_eval.experiments import get_regressor_by_name
    from tsml_eval.utils.results_writing import write_forecasting_results

    reg, diff = METHODS[method]
    final = Path(out) / method / "Predictions" / name / "testResample0.csv"
    t0 = time.time()
    try:
        Timed.log = []
        rows = rolling_predictions(y, Timed(get_regressor_by_name(reg, random_state=0)), diff, origins=origins)
        fit_ms = int(round(1000 * sum(t for k, t in Timed.log if k == "fit")))
        pred_ms = int(round(1000 * sum(t for k, t in Timed.log if k == "predict")))
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        tmp = final.parent / f".tmp-{os.getpid()}"
        tmp.mkdir(parents=True, exist_ok=True)
        write_forecasting_results(rows[:, 2], rows[:, 1], method, name, str(tmp), full_path=True, split="test",
                                  random_seed=0, time_unit="MILLISECONDS",
                                  first_line_comment=f"STRIDER rolling one-step, {len(rows)} origins, "
                                                     f"{'differenced' if diff else 'level'}, regressor {reg}",
                                  parameter_info=f"regressor={reg}, difference={diff}, random_state=0",
                                  fit_time=fit_ms, predict_time=pred_ms, memory_usage=peak)
        written = list(tmp.glob("*.csv"))
        assert len(written) == 1, written
        os.replace(written[0], final)
        tmp.rmdir()
        return dict(method=method, series=name, status="ok", n_origins=len(rows), fit_ms=fit_ms, predict_ms=pred_ms,
                    peak_bytes=peak, seconds=time.time() - t0)
    except Exception as e:
        return dict(method=method, series=name, status="error", error=f"{type(e).__name__}: {e}",
                    trace=traceback.format_exc(), seconds=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--series", required=True, help="file with one series name per line")
    ap.add_argument("--data", required=True, help="tsfr100_series.csv: name, then the values")
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--origins", type=int, default=30)
    a = ap.parse_args()
    data = load_series(a.data)
    names = open(a.series).read().split()
    names.sort(key=lambda n: -len(data[n]))  # longest first
    todo = [(m, n) for m in a.methods for n in names
            if not (Path(a.out) / m / "Predictions" / n / "testResample0.csv").exists()]
    todo.sort(key=lambda t: (a.methods.index(t[0]), -len(data[t[1]])))  # methods in the order given
    log = Path(a.out) / "tasks.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(todo)} tasks, {a.workers} workers", flush=True)
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        futs = [ex.submit(task, m, n, data[n], a.out, a.origins) for m, n in todo]
        for f in as_completed(futs):
            r = f.result()
            with open(log, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(f"{r['status']:5s} {r['method']:20s} {r['series'][:50]:50s} {r['seconds']:8.0f}s"
                  + (f" {r['error']}" if r["status"] != "ok" else ""), flush=True)
    print("RUN DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
