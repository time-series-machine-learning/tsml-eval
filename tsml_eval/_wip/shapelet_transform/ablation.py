"""Run the ablation of STRIDER 1.0 on one machine without Slurm, and score it.

``run`` fits every arm on the original split, one thread a fit, several fits at once.
Finished fits are skipped, so it can be stopped and started again. ``score`` writes one
row for each fit to a CSV file.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from tsml_eval._wip.shapelet_transform._quality_study import ABLATIONS

HERE = Path(__file__).resolve().parent
BASE = "STC-C3-Lean-S1000-K2000"
# Collection: STRIDER 1.0's name there, other arms, all problems, those with a floor.
COLLECTIONS = {
    "UCR": (
        f"{BASE}-LenSet",
        {"OnePointLength": BASE},
        "ucr142.txt",
        "ucr_floor36.txt",
    ),
    "Multiverse": (
        f"{BASE}-MCR3-LenSet",
        {"OnePointLength": f"{BASE}-MCR3", "OneChannel": f"{BASE}-LenSet"},
        "multiverse_core66.txt",
        "multiverse_floor13.txt",
    ),
}
LARGE_BYTES = 50_000_000


def _problems(name):
    return (HERE / name).read_text(encoding="utf-8").split()


def arms(collection):
    """Each arm's label and experiment name, STRIDER first."""
    name, others, _, _ = COLLECTIONS[collection]
    changed = {s[1:]: name + s for s in (*ABLATIONS, "-RankRandom")}
    return {"STRIDER": name, **changed, **others}


def fits(collection):
    """Every (label, experiment name, problem) of a collection."""
    _, _, whole, floor = COLLECTIONS[collection]
    return [
        (label, name, problem)
        for label, name in arms(collection).items()
        for problem in _problems(floor if label == "NoFloor" else whole)
    ]


def prediction_file(results, collection, name, problem):
    """Where compare.py writes a fit's test predictions."""
    folder = Path(results) / collection / name / "Predictions" / problem
    return folder / "testResample0.csv"


def _train_file(data, problem):
    return Path(data) / problem / f"{problem}_TRAIN.ts"


def _fit(task):
    data, results, collection, name, problem = task
    log = Path(results) / "logs" / collection / name / f"{problem}.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "tsml_eval._wip.shapelet_transform.compare"]
    command += [data, str(Path(results) / collection), name, problem, "0"]
    command += ["--c3-only", "-tr"]
    threads = ("NUMBA", "OMP", "OPENBLAS", "MKL")
    env = {**os.environ, **{f"{t}_NUM_THREADS": "1" for t in threads}}
    with open(log, "w", encoding="utf-8") as out:
        code = subprocess.run(command, stdout=out, stderr=out, env=env).returncode
    ok = code == 0 and prediction_file(results, collection, name, problem).exists()
    result = "done" if ok else f"FAILED ({log})"
    print(f"{result} {name} {problem}\n", end="", flush=True)
    return ok


def run(data, results, jobs=32, problems=None, only=None):
    """Fit what is missing. ``data`` maps a collection to its folder."""
    tasks, absent = [], set()
    for collection, folder in data.items():
        for label, name, problem in fits(collection):
            if problems and problem not in problems or only and label not in only:
                continue
            if not _train_file(folder, problem).exists():
                absent.add(problem)
            elif not prediction_file(results, collection, name, problem).exists():
                size = _train_file(folder, problem).stat().st_size
                tasks.append((size, (folder, str(results), collection, name, problem)))
    if absent:
        print("No data for:", *sorted(absent), flush=True)
    print(len(tasks), "fits to run", flush=True)
    # The longest first. Those with much data share a quarter of the places, so that
    # their memory (up to 6 GB each) does not add up.
    tasks.sort(key=lambda t: -t[0])
    few = max(1, jobs // 4)
    with ThreadPoolExecutor(few) as big, ThreadPoolExecutor(max(1, jobs - few)) as rest:
        out = [
            (big if size > LARGE_BYTES else rest).submit(_fit, task)
            for size, task in tasks
        ]
    failed = sum(not f.result() for f in out)
    print(len(out) - failed, "finished,", failed, "failed", flush=True)
    return failed


def _score(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = np.array([[float(v) for v in x.split(",") if v] for x in lines[3:] if x])
    y, predicted, probs = rows[:, 0].astype(int), rows[:, 1].astype(int), rows[:, 2:]
    right = predicted == y
    true = np.clip(probs[np.arange(len(y)), y], np.finfo(float).eps, 1)
    info = json.loads(lines[1])
    return {
        "accuracy": right.mean(),
        "balanced_accuracy": np.mean([right[y == c].mean() for c in np.unique(y)]),
        "log_loss": -np.log(true).mean(),
        "fit_s": info["fit_s"],
        "predict_s": info["predict_s"],
        "peak_rss_bytes": info["peak_rss_bytes"],
        "cases": len(y),
        "labels_md5": hashlib.md5(y.tobytes()).hexdigest(),
        "predictions_md5": hashlib.md5(predicted.tobytes()).hexdigest(),
    }


def score(results, output):
    """One row for each finished fit, and a count of those missing."""
    rows, missing = [], Counter()
    for collection in COLLECTIONS:
        for label, name, problem in fits(collection):
            path = prediction_file(results, collection, name, problem)
            if path.exists():
                key = dict(collection=collection, arm=label, name=name, problem=problem)
                rows.append({**key, **_score(path)})
            else:
                missing[collection, label] += 1
    if rows:
        with open(output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print(len(rows), "scored; missing:", dict(missing) or "none", flush=True)
    return rows


def main():
    """Run or score the ablation."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["run", "score"])
    parser.add_argument("results")
    parser.add_argument("--ucr", help="folder of the UCR problems")
    parser.add_argument("--multiverse", help="folder of the Multiverse problems")
    parser.add_argument("--jobs", type=int, default=32)
    parser.add_argument("--problems", nargs="+", help="only these, for a try")
    parser.add_argument("--arms", nargs="+", help="only these labels, for a try")
    parser.add_argument("--output", default="ablation.csv")
    args = parser.parse_args()
    if args.step == "score":
        score(args.results, args.output)
        return
    data = {"UCR": args.ucr, "Multiverse": args.multiverse}
    data = {k: str(Path(v).resolve()) for k, v in data.items() if v}
    if not data:
        parser.error("give --ucr, --multiverse or both")
    results = Path(args.results).resolve()
    sys.exit(bool(run(data, results, args.jobs, args.problems, args.arms)))


if __name__ == "__main__":
    main()
