"""Compare STRIDER with and without differences between channels, without Slurm.

``run`` fits the three versions, one thread a fit, several fits at once. Finished fits
are skipped, so it can be stopped and started again. ``score`` writes one row for each
fit to a CSV file. See CHANNEL_DIFFERENCE.md.
"""

import argparse
import csv
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tsml_eval._wip.shapelet_transform.ablation import (
    LARGE_BYTES,
    _problems,
    _score,
    _train_file,
)

BASE = "STC-C3-Lean-S1000-K2000-MCR3-LenSet"
VERSIONS = {
    "STRIDER": BASE,
    "Difference": f"{BASE}-ChanDiff",
    "ScaledDifference": f"{BASE}-ChanDiffScaled",
}
# Resamples only on the problems where they cannot mix subjects.
PROBLEMS = {
    "original": ("multiverse_core66.txt", range(1)),
    "resamples": ("multiverse_sound43.txt", range(1, 30)),
}


def fits(stage):
    """Every (version, experiment name, problem, resample) of a stage."""
    names, resamples = PROBLEMS[stage]
    return [
        (version, name, problem, r)
        for r in resamples
        for problem in _problems(names)
        for version, name in VERSIONS.items()
    ]


def prediction_file(results, name, problem, resample):
    """Where compare.py writes a fit's test predictions."""
    folder = Path(results) / name / "Predictions" / problem
    return folder / f"testResample{resample}.csv"


def _fit(task):
    data, results, name, problem, resample = task
    log = Path(results) / "logs" / name / f"{problem}-{resample}.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "tsml_eval._wip.shapelet_transform.compare"]
    command += [data, results, name, problem, str(resample), "--c3-only", "-tr"]
    threads = ("NUMBA", "OMP", "OPENBLAS", "MKL")
    env = {**os.environ, **{f"{t}_NUM_THREADS": "1" for t in threads}}
    with open(log, "w", encoding="utf-8") as out:
        code = subprocess.run(command, stdout=out, stderr=out, env=env).returncode
    ok = code == 0 and prediction_file(results, name, problem, resample).exists()
    result = "done" if ok else f"FAILED ({log})"
    print(f"{result} {name} {problem} {resample}\n", end="", flush=True)
    return ok


def run(data, results, stage="original", jobs=24, problems=None):
    """Fit what is missing, and return the number that failed."""
    tasks, absent = [], set()
    for _, name, problem, r in fits(stage):
        if problems and problem not in problems:
            continue
        if not _train_file(data, problem).exists():
            absent.add(problem)
        elif not prediction_file(results, name, problem, r).exists():
            size = _train_file(data, problem).stat().st_size
            tasks.append((size, (str(data), str(results), name, problem, r)))
    if absent:
        print("No data for:", *sorted(absent), flush=True)
    print(len(tasks), "fits to run", flush=True)
    # As in ablation.py: the longest first, and few of those with much data at once.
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


def score(results, output, stage="original"):
    """One row for each finished fit, and a count of those missing."""
    rows, missing = [], Counter()
    for version, name, problem, r in fits(stage):
        path = prediction_file(results, name, problem, r)
        if path.exists():
            key = dict(version=version, name=name, problem=problem, resample=r)
            rows.append({**key, **_score(path)})
        else:
            missing[version] += 1
    if rows:
        with open(output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print(len(rows), "scored; missing:", dict(missing) or "none", flush=True)
    return rows


def main():
    """Run or score the comparison."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["run", "score"])
    parser.add_argument("results")
    parser.add_argument("--data", help="folder of the Multiverse problems")
    parser.add_argument("--stage", choices=list(PROBLEMS), default="original")
    parser.add_argument("--jobs", type=int, default=24)
    parser.add_argument("--problems", nargs="+", help="only these, for a try")
    parser.add_argument("--output", default="channel_difference.csv")
    args = parser.parse_args()
    results = Path(args.results).resolve()
    if args.step == "score":
        score(results, args.output, args.stage)
        return
    if not args.data:
        parser.error("run needs --data")
    data = Path(args.data).resolve()
    sys.exit(bool(run(data, results, args.stage, args.jobs, args.problems)))


if __name__ == "__main__":
    main()
