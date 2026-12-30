"""Time STRIDER, RDST and MultiROCKET-Hydra side by side on one Linux machine.

``run`` fits the three methods on a problem one after another, each in its own process
on the same physical core, in an order that rotates over the problems. So other work on
the machine affects all three alike. Compiled code is loaded by a small fit before the
clock starts. Finished fits are skipped.
``score`` writes one row for each fit to a CSV file.
"""

import argparse
import csv
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
METHODS = ("STRIDER", "RDST", "MR-Hydra")
CODE_NAMES = {"MR-Hydra": "MRHydra"}
THREADS = ("NUMBA", "OMP", "OPENBLAS", "MKL")
# The archive's versions with equal lengths or with missing values filled. The stored
# results of RDST and MR-Hydra used them. STRIDER takes the original files.
VERSIONS = {
    "AsphaltObstaclesCoordinates": "_eq",
    "AsphaltRegularityCoordinates": "_eq",
    "CharacterTrajectories": "_eq",
    "CounterMovementJump": "_eq",
    "JapaneseVowels": "_eq",
    "SpokenArabicDigits": "_eq",
    "BeijingPM10Quality_disc": "_nmv",
    "BeijingPM25Quality_disc": "_nmv",
    "BenzeneConcentration_disc": "_nmv",
    "HouseholdPowerConsumption1_disc": "_nmv",
    "HouseholdPowerConsumption2_disc": "_nmv",
}


def needs():
    """Peak GB of each method and hours of all three, as measured on the clusters.

    Only the problems that all three finished there: AustraliaRainfall_disc, PenDigits,
    Tiselac and USCActivity of the Multiverse 66 are left out. STC has its own hours,
    on UCR only; its GB are the peak of HC2, which contains it.
    """
    table = {}
    with open(HERE / "timing_needs.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = row.pop("collection"), row.pop("problem")
            table[key] = {k: float(v) for k, v in row.items() if v}
    return table


def problems(collection):
    """The problems of a collection that are timed."""
    return [p for c, p in needs() if c == collection]


def memory(need, method):
    """GB to set aside for a fit: a fifth more than was measured, and one more."""
    return 1.2 * need[method] + 1


def data_file(data, method, problem, split):
    """The .ts file a method reads for a problem."""
    version = "" if method == "STRIDER" else VERSIONS.get(problem, "")
    return Path(data) / problem / f"{problem}{version}_{split}.ts"


def result_file(results, collection, method, problem):
    """Where the measurements of one fit are kept."""
    return Path(results) / collection / method / f"{problem}.json"


def _status(field):
    with open("/proc/self/status", encoding="ascii") as f:
        return next(int(x.split()[1]) * 1024 for x in f if x.startswith(field + ":"))


def _measured(call):
    """The call's result, its seconds and the peak resident memory during it."""
    with open("/proc/self/clear_refs", "w", encoding="ascii") as f:
        f.write("5")
    start = perf_counter()
    result = call()
    seconds = perf_counter() - start
    return result, seconds, _status("VmHWM")


def measure(method, X_train, y_train, X_test, measured=_measured):
    """Fit and predict once, after a small fit that loads the compiled code."""
    from threadpoolctl import threadpool_limits

    from tsml_eval.experiments import get_classifier_by_name

    def model():
        name = CODE_NAMES.get(method, method)
        return get_classifier_by_name(name, random_state=0, n_jobs=1)

    with threadpool_limits(limits=1):
        rng = np.random.default_rng(1)
        # Several channels where there are several: other compiled code is used.
        warm = rng.normal(size=(16, min(X_train[0].shape[0], 4), 32))
        start = perf_counter()
        model().fit(warm, np.arange(16) % 2).predict_proba(warm[:4])
        info = {"warm_up_s": perf_counter() - start}
        classifier = model()
        _, info["fit_s"], info["fit_peak_bytes"] = measured(
            lambda: classifier.fit(X_train, y_train)
        )
        probs, info["predict_s"], info["predict_peak_bytes"] = measured(
            lambda: classifier.predict_proba(X_test)
        )
    return np.asarray(probs), info


def one(data, results, collection, method, problem, measured=_measured):
    """Measure one fit on the original split and write its file."""
    from aeon.datasets import load_from_ts_file
    from sklearn.preprocessing import LabelEncoder

    (X_train, y_train), (X_test, y_test) = (
        load_from_ts_file(str(data_file(data, method, problem, split)))
        for split in ("TRAIN", "TEST")
    )
    encoder = LabelEncoder().fit(y_train)
    y_train, y_test = encoder.transform(y_train), encoder.transform(y_test)
    probs, info = measure(method, X_train, y_train, X_test, measured)
    predicted = probs.argmax(axis=1)
    right = predicted == y_test
    row = {
        "collection": collection,
        "method": method,
        "problem": problem,
        "accuracy": float(right.mean()),
        "balanced_accuracy": float(
            np.mean([right[y_test == c].mean() for c in np.unique(y_test)])
        ),
        **info,
        "train_cases": len(y_train),
        "test_cases": len(y_test),
        "channels": X_train[0].shape[0],
        "length": max(x.shape[1] for x in X_train),
        "predictions_md5": hashlib.md5(
            predicted.astype(np.int64).tobytes()
        ).hexdigest(),
    }
    path = result_file(results, collection, method, problem)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(row), encoding="utf-8")
    part.replace(path)
    return row


def physical_cores():
    """One logical CPU for each physical core this process may use."""
    first = set()
    for cpu in os.sched_getaffinity(0):
        path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
        text = Path(path).read_text(encoding="ascii")
        first.add(int(text.replace("-", ",").split(",")[0]))
    return sorted(first)


class _Memory:
    """Memory shared by the fits, given out in the order it is asked for."""

    def __init__(self, gigabytes):
        self.free, self.total = gigabytes, gigabytes
        self.queue = []
        self.changed = threading.Condition()

    @contextmanager
    def hold(self, need):
        need, ticket = min(need, self.total), object()
        with self.changed:
            self.queue.append(ticket)
            self.changed.wait_for(
                lambda: self.queue[0] is ticket and self.free >= need
            )
            self.queue.pop(0)
            self.free -= need
            self.changed.notify_all()
        try:
            yield
        finally:
            with self.changed:
                self.free += need
                self.changed.notify_all()


def _problem(task, cores, shared, methods):
    data, results, collection, problem, turn, need = task
    core = cores.get()
    failed = 0
    try:
        for k in range(len(methods)):
            method = methods[(turn + k) % len(methods)]
            path = result_file(results, collection, method, problem)
            if path.exists():
                continue
            log = Path(results) / "logs" / collection / method / f"{problem}.txt"
            log.parent.mkdir(parents=True, exist_ok=True)
            command = [shutil.which("taskset"), "-c", str(core), sys.executable, "-m"]
            command += ["tsml_eval._wip.shapelet_transform.timing", "one", str(results)]
            command += ["--data", data, "--fit", collection, method, problem]
            env = {**os.environ, **{f"{t}_NUM_THREADS": "1" for t in THREADS}}
            env["CUDA_VISIBLE_DEVICES"] = ""
            with shared.hold(memory(need, method)):
                with open(log, "w", encoding="utf-8") as out:
                    code = subprocess.run(command, stdout=out, stderr=out, env=env)
            ok = code.returncode == 0 and path.exists()
            failed += not ok
            word = "done" if ok else f"FAILED ({log})"
            print(f"{word} {method} {problem}\n", end="", flush=True)
    finally:
        cores.put(core)
    return failed


def run(data, results, jobs=8, gigabytes=130, only=None, methods=METHODS):
    """Measure what is missing. ``data`` maps a collection to its folder."""
    tasks = []
    for turn, ((collection, problem), need) in enumerate(needs().items()):
        if collection not in data or only and problem not in only:
            continue
        folder = data[collection]
        for method in methods:
            for split in ("TRAIN", "TEST"):
                file = data_file(folder, method, problem, split)
                if not file.exists():
                    raise FileNotFoundError(file)
        tasks.append((folder, results, collection, problem, turn, need))
    hours = "STC_hours" if tuple(methods) == ("STC",) else "hours"
    tasks.sort(key=lambda t: -t[-1][hours])
    names = physical_cores()[-jobs:]
    cores = queue.Queue()
    for core in names:
        cores.put(core)
    shared = _Memory(gigabytes)
    print(len(tasks), "problems on cores", *names, flush=True)
    with ThreadPoolExecutor(len(names)) as pool:
        failed = sum(pool.map(lambda t: _problem(t, cores, shared, methods), tasks))
    print("finished,", failed, "failed", flush=True)
    return failed


def score(results, output, methods=METHODS):
    """One row for each finished fit; says which are missing."""
    rows, missing = [], []
    for collection in ("UCR", "Multiverse"):
        for method in methods:
            for problem in problems(collection):
                path = result_file(results, collection, method, problem)
                if path.exists():
                    rows.append(json.loads(path.read_text(encoding="utf-8")))
                else:
                    missing.append(f"{method}/{problem}")
    if rows:
        with open(output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print(len(rows), "scored; missing:", *(missing or ["none"]), flush=True)
    return rows


def main():
    """Run or score the timing."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["run", "score", "one"])
    parser.add_argument("results")
    parser.add_argument("--ucr", help="folder of the UCR problems")
    parser.add_argument("--multiverse", help="folder of the Multiverse problems")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--memory", type=float, default=130, help="GB for all fits")
    parser.add_argument("--problems", nargs="+", help="only these, for a try")
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--output", default="timing.csv")
    parser.add_argument("--data", help=argparse.SUPPRESS)
    parser.add_argument("--fit", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    results = Path(args.results).resolve()
    if args.step == "one":
        one(args.data, results, *args.fit)
    elif args.step == "score":
        score(results, args.output, args.methods)
    else:
        data = {"UCR": args.ucr, "Multiverse": args.multiverse}
        data = {k: str(Path(v).resolve()) for k, v in data.items() if v}
        if not data:
            parser.error("give --ucr, --multiverse or both")
        options = args.jobs, args.memory, args.problems, args.methods
        sys.exit(bool(run(data, results, *options)))


if __name__ == "__main__":
    main()
