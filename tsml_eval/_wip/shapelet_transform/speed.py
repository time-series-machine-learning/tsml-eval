"""Time STC-C3 on the fast kernels against the original code and aeon's RDST.

One task runs every arm in turn on the same node, each in a new process on one
thread after a warm-up on other data:

- STC-C3-Fast: this checkout, with out-of-bag train estimates;
- plain: the same without train estimates, recorded in STC-C3-Fast's header;
- STC-C3-Ref: the checkout in STC_REFERENCE_DIR (the code before the fast
  kernels), with train estimates, on the first REFERENCE_RESAMPLES splits;
- RDST: aeon's RDSTClassifier with its defaults, no train estimate.

STC-C3-Fast is written last, so its files mark a finished task.
"""

import argparse
import hashlib
import json
import os
import pickle
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

FAST = "STC-C3-Fast"
REFERENCE = "STC-C3-Ref"
PLAIN = "plain"
RDST = "RDST"
REFERENCE_RESAMPLES = 3

# Passed with -c, so the working directory comes first on the import path and
# the reference arm imports its own checkout. It may use only what both have.
WORKER = """
import pickle, sys
from pathlib import Path
import tsml_eval
root = Path(sys.argv[3]).resolve()
if Path(tsml_eval.__file__).resolve().parent.parent != root:
    raise ImportError(f"{tsml_eval.__file__} is not in {root}")
with open(sys.argv[1], "rb") as f:
    job = pickle.load(f)
if job["arm"] == "RDST":
    from tsml_eval._wip.shapelet_transform.speed import rdst
    out = rdst(job)
else:
    from tsml_eval._wip.shapelet_transform.confirmation import _step_worker
    out = _step_worker(
        "STC-C3", job["X"], job["y"], job["test"], job["draws"], job["trees"],
        seed=job["seed"], train_estimate=job["train_estimate"],
    )
with open(sys.argv[2], "wb") as f:
    pickle.dump(out, f)
"""


def rdst(job):
    """Fit and predict aeon's RDST, with the timing and memory STC-C3 reports."""
    import gc

    import psutil
    from aeon.classification.shapelet_based import RDSTClassifier
    from threadpoolctl import threadpool_limits

    from tsml_eval._wip.shapelet_transform.confirmation import (
        _pad_test,
        _peak_bytes,
        _reset_peak,
    )

    def cases(X):
        if len({x.shape[1] for x in X}) == 1:
            return np.stack([np.asarray(x, dtype=np.float64) for x in X])
        return [np.asarray(x, dtype=np.float64) for x in X]

    with threadpool_limits(limits=1):
        test, padded = _pad_test(job["X"], job["test"])
        X, test = cases(job["X"]), cases(test)
        warm = np.random.default_rng(1).normal(size=(16, X[0].shape[0], 48))
        if isinstance(X, list):
            warm = list(warm)
        small = RDSTClassifier(max_shapelets=50, random_state=0, n_jobs=1)
        small.fit(warm, np.arange(16) % 2).predict_proba(warm[:4])
        gc.collect()
        baseline = psutil.Process().memory_info().rss
        reset = _reset_peak()
        model = RDSTClassifier(
            max_shapelets=job["draws"], random_state=job["seed"], n_jobs=1
        )
        start = perf_counter()
        model.fit(X, job["y"])
        fit = perf_counter() - start
        start = perf_counter()
        probs = model.predict_proba(test)
        predict = perf_counter() - start
        peak = _peak_bytes()
    return probs, dict(
        fit_s=fit,
        predict_s=predict,
        baseline_rss_bytes=baseline,
        peak_rss_bytes=peak,
        fit_memory_bytes=max(0, peak - baseline),
        rss_scope="phase" if reset else "worker",
        padded_test_cases=padded,
        max_shapelets=job["draws"],
    )


def run_arm(job, root):
    """Run one arm in a new process that imports tsml_eval from root."""
    env = dict(os.environ)
    path = [str(root), *(p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p)]
    env["PYTHONPATH"] = os.pathsep.join(path)
    env["NUMBA_NUM_THREADS"] = "1"
    with tempfile.TemporaryDirectory() as tmp:
        source, target = Path(tmp) / "job.pkl", Path(tmp) / "out.pkl"
        with open(source, "wb") as f:
            pickle.dump(job, f, protocol=pickle.HIGHEST_PROTOCOL)
        done = subprocess.run(
            [sys.executable, "-c", WORKER, str(source), str(target), str(root)],
            cwd=root,
            env=env,
        )
        if done.returncode == -9:
            # Worded for the runner, which then retries with more memory.
            raise MemoryError(f"{job['arm']} was killed, probably out of memory")
        done.check_returncode()
        with open(target, "rb") as f:
            return pickle.load(f)


def _agreement(a, b):
    return dict(
        label_changes=int(np.sum(a.argmax(1) != b.argmax(1))),
        max_probability_change=float(np.abs(a - b).max()),
        mean_probability_change=float(np.abs(a - b).mean()),
    )


def speed(data, results, dataset, resample, *, draws=10000, trees=200):
    """Run the arms on one split and write their predictions and timings."""
    import aeon
    from sklearn.preprocessing import LabelEncoder

    from tsml_eval._wip.shapelet_transform.compare import (
        _interpolate_missing,
        _write_prediction,
    )
    from tsml_eval.utils.datasets import load_experiment_data
    from tsml_eval.utils.resampling import stratified_resample_data

    results = Path(results)
    folder = results / FAST / "Predictions" / dataset
    files = [folder / f"{s}Resample{resample}.csv" for s in ("test", "train")]
    if all(f.is_file() and f.stat().st_size for f in files):
        return
    here = Path(__file__).resolve().parents[3]
    X, y, test, y_test, shuffle = load_experiment_data(data, dataset, resample, False)
    if shuffle:
        X, y, test, y_test = stratified_resample_data(
            X, y, test, y_test, random_state=resample
        )
    encoder = LabelEncoder().fit(y)
    y, y_test = encoder.transform(y), encoder.transform(y_test)
    imputed = _interpolate_missing(X), _interpolate_missing(test)

    arms = [FAST, PLAIN, RDST]
    if resample < REFERENCE_RESAMPLES:
        arms.append(REFERENCE)
    # Vary the order, so a drift in the node's load does not favour one arm.
    key = hashlib.sha256(f"speed:{dataset}:{resample}".encode()).digest()
    order = np.random.default_rng(list(key[:8])).permutation(arms).tolist()
    outputs = {}
    for arm in order:
        root = Path(os.environ["STC_REFERENCE_DIR"]) if arm == REFERENCE else here
        job = dict(
            arm=arm,
            X=X,
            y=y,
            test=test,
            seed=resample,
            draws=draws,
            trees=trees,
            train_estimate=arm in (FAST, REFERENCE),
        )
        start = perf_counter()
        outputs[arm] = run_arm(job, root.resolve())
        print(  # noqa: T201
            dataset,
            resample,
            arm,
            f"fit {outputs[arm][1]['fit_s']:.2f}s",
            f"predict {outputs[arm][1]['predict_s']:.2f}s",
            f"accuracy {np.mean(outputs[arm][0].argmax(1) == y_test):.4f}",
            f"process {perf_counter() - start:.1f}s",
            flush=True,
        )

    metadata = {
        "host": platform.node(),
        "job": os.environ.get("SLURM_JOB_ID"),
        "aeon": os.environ.get("STC_AEON_COMMIT"),
        "aeon_file": aeon.__file__,
        "tsml_eval": os.environ.get("STC_EVAL_COMMIT"),
        "tsml_eval_reference": os.environ.get("STC_REFERENCE_COMMIT"),
        "order": order,
        "seed": resample,
        "classes": encoder.classes_.tolist(),
        "imputed_train": imputed[0],
        "imputed_test": imputed[1],
    }
    probs, stats = outputs[FAST]
    oob = stats.pop("oob_probabilities")
    plain_probs, plain = outputs.pop(PLAIN)
    keys = ("fit_s", "predict_s", "fit_memory_bytes", "peak_rss_bytes")
    stats["plain"] = {k: plain[k] for k in keys} | _agreement(probs, plain_probs)
    if REFERENCE in outputs:
        ref_probs, ref = outputs[REFERENCE]
        ref_oob = ref.pop("oob_probabilities")
        stats["reference"] = {k: ref[k] for k in keys} | dict(
            same_dictionary=ref["dictionary_sha256"] == stats["dictionary_sha256"],
            test=_agreement(probs, ref_probs),
            train=_agreement(oob, ref_oob),
        )
    stats["rdst"] = {k: outputs[RDST][1][k] for k in keys}
    for arm in (RDST, REFERENCE):
        if arm in outputs:
            p, s = outputs[arm]
            _write_prediction(results, arm, dataset, y_test, p, {**s, **metadata})
    stats.update(metadata)
    json.dumps(stats, allow_nan=False)
    _write_prediction(results, FAST, dataset, y, oob, stats, train=True)
    _write_prediction(results, FAST, dataset, y_test, probs, stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("results")
    parser.add_argument("estimator", choices=["STC-C3"])
    parser.add_argument("dataset")
    parser.add_argument("resample", type=int, choices=range(30))
    # The Slurm runner passes -tr when the experiment sets train_files.
    parser.add_argument("-tr", "--train", action="store_true", required=True)
    args = parser.parse_args()
    speed(args.data, args.results, args.dataset, args.resample)
