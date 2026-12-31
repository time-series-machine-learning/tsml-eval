"""Fit time of the faster LITE against aeon's, one problem at a time on one GPU.

    python -m tsml_eval._wip.lite.speed_test run <results> --data <UCR> --gpus 0 1 2 3
    python -m tsml_eval._wip.lite.speed_test score <results> --output speed.csv

Every fit is a process of its own, as in an experiment. All versions of a problem run
one after another on the same GPU. If the run is started again, finished fits are
skipped.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

# version: number of networks it trains
VERSIONS = {
    "LITE-Raw-1": 1,
    "LITE-Memory": 1,
    "LITE-Fast-1": 1,
    "LITE-Fast-6": 6,
    "LITE-Fast-6-XLA": 6,
}
# Largest first, so that the GPUs finish at about the same time.
PROBLEMS = [
    "AsphaltRegularityUni_eq",
    "HandOutlines",
    "FordA",
    "Crop",
    "StarLightCurves",
    "UWaveGestureLibraryAll",
    "EOGHorizontalSignal",
    "ShapesAll",
    "ACSF1",
    "ECG5000",
    "Coffee",
    "ItalyPowerDemand",
]


def fit_one(data, problem, version, epochs, output):
    """Fit and score one version on the original split, and write a json file."""
    import numpy as np
    import tensorflow as tf
    from aeon.datasets import load_from_ts_file

    from tsml_eval.experiments import get_classifier_by_name

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    stem = f"{data}/{problem}/{problem}"
    X, y = load_from_ts_file(f"{stem}_TRAIN.ts")
    X_test, y_test = load_from_ts_file(f"{stem}_TEST.ts")
    model = get_classifier_by_name(version, random_state=0, n_epochs=epochs)
    start = time.perf_counter()
    model.fit(X, y)
    fit = time.perf_counter() - start
    start = time.perf_counter()
    p = model.predict_proba(X_test)
    predict = time.perf_counter() - start
    truth = np.searchsorted(model.classes_, y_test)
    right = p.argmax(axis=1) == truth
    row = {
        "problem": problem,
        "version": version,
        "networks": VERSIONS[version],
        "epochs": epochs,
        "train_cases": len(X),
        "length": X.shape[2],
        "fit_s": fit,
        "predict_s": predict,
        "accuracy": float(right.mean()),
        "balanced_accuracy": float(
            np.mean([right[truth == c].mean() for c in np.unique(truth)])
        ),
        "log_loss": float(
            -np.log(np.clip(p[np.arange(len(p)), truth], 1e-15, 1)).mean()
        ),
        "gpu": (
            tf.config.experimental.get_device_details(gpus[0]).get("device_name")
            if gpus
            else "none"
        ),
        "gpu_peak_bytes": (
            tf.config.experimental.get_memory_info("GPU:0")["peak"] if gpus else None
        ),
        "tensorflow": tf.__version__,
    }
    Path(output).write_text(json.dumps(row, indent=1))


def run(args):
    """Give each GPU one problem at a time."""
    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)
    free = Queue()
    for g in args.gpus:
        free.put(g)

    def one(problem):
        gpu = free.get()
        try:
            for version in args.versions:
                f = out / f"{problem}__{version}.json"
                if f.exists():
                    continue
                cmd = [sys.executable, "-m", "tsml_eval._wip.lite.speed_test", "fit"]
                cmd += [args.data, problem, version, str(args.epochs), str(f)]
                env = {
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": gpu,
                    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                }
                with open(f.with_suffix(".log"), "w") as log:
                    code = subprocess.run(
                        cmd, env=env, stdout=log, stderr=subprocess.STDOUT
                    ).returncode
                print(f"GPU {gpu} {problem} {version} exit {code}", flush=True)
        finally:
            free.put(gpu)

    with ThreadPoolExecutor(len(args.gpus)) as pool:
        list(pool.map(one, args.problems))


def score(args):
    """Write one row a fit and print the speedup for the same number of networks."""
    import pandas as pd

    rows = [json.loads(f.read_text()) for f in Path(args.results).glob("*__*.json")]
    df = pd.DataFrame(rows).sort_values(["problem", "version"])
    df["s_per_network"] = df.fit_s / df.networks
    df.to_csv(args.output, index=False)
    done = set(zip(df.problem, df.version))
    wanted = [(p, v) for p in PROBLEMS for v in VERSIONS]
    print("missing", [w for w in wanted if w not in done])
    t = df.pivot(index="problem", columns="version", values="s_per_network")
    t = t.reindex(columns=[v for v in VERSIONS if v in t])
    print("Seconds per network\n", t.round(1).to_string())
    s = t.rdiv(t["LITE-Raw-1"], axis=0)
    print("Speedup over aeon\n", s.round(2).to_string())
    print("Median\n", s.median().round(2).to_string())
    full = t.dropna()
    print(f"From total time, {len(full)} problems with every version")
    print((full["LITE-Raw-1"].sum() / full.sum()).round(2).to_string())


def main():
    """Read the command line."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("results")
    r.add_argument("--data", required=True)
    r.add_argument("--gpus", nargs="+", default=["0"])
    r.add_argument("--problems", nargs="+", default=PROBLEMS)
    r.add_argument("--versions", nargs="+", default=list(VERSIONS), choices=VERSIONS)
    r.add_argument("--epochs", type=int, default=1500)
    s = sub.add_parser("score")
    s.add_argument("results")
    s.add_argument("--output", required=True)
    f = sub.add_parser("fit")
    for name in ("data", "problem", "version"):
        f.add_argument(name)
    f.add_argument("epochs", type=int)
    f.add_argument("output")
    args = parser.parse_args()
    if args.command == "fit":
        fit_one(args.data, args.problem, args.version, args.epochs, args.output)
    else:
        {"run": run, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
