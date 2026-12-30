"""Time and memory of the shapelet classifiers as cases or series length grow.

All sizes come from one problem: its train and test cases together, sampled with the
class proportions kept, and stretched or shrunk to the length by linear interpolation.
``run`` works through the sizes from small to large, each fit in its own process on one
core. A line stops after a fit longer than ``--limit`` hours. Finished fits are skipped.
``score`` writes one row for each fit, and the growth rates.
"""

import argparse
import csv
import json
import os
import queue
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from tsml_eval._wip.shapelet_transform import timing

SIZES = {
    "cases": [(n, 512) for n in (125, 250, 500, 1000, 2000, 4000)],
    "length": [(500, m) for m in (128, 256, 512, 1024, 2048, 4096)],
}
TEST_CASES = 100


def sample(X, y, cases, length, seed):
    """Train and test cases of the size asked for."""
    from sklearn.model_selection import train_test_split

    train, test = train_test_split(
        np.arange(len(y)),
        train_size=cases,
        test_size=TEST_CASES,
        stratify=y,
        random_state=seed,
    )
    old, new = np.linspace(0, 1, X.shape[-1]), np.linspace(0, 1, length)

    def resize(rows):
        return np.stack([np.interp(new, old, X[i, 0]) for i in rows])[:, None]

    return resize(train), y[train], resize(test)


def measured(call, interval=0.005):
    """The call's result, its seconds and by how much resident memory grew at its peak."""
    import psutil

    process, stop = psutil.Process(), threading.Event()
    start_bytes = peak = process.memory_info().rss

    def watch():
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, process.memory_info().rss)
            sleep(interval)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    start = perf_counter()
    try:
        result = call()
        seconds = perf_counter() - start
    finally:
        stop.set()
        watcher.join()
    return result, seconds, max(peak, process.memory_info().rss) - start_bytes


def result_file(results, method, cases, length, seed):
    """Where the measurements of one fit are kept."""
    return Path(results) / method / f"{cases}x{length}-{seed}.json"


def one(problem, results, method, cases, length, seed, core=None):
    """Measure one fit and write its file."""
    import psutil
    from aeon.datasets import load_from_ts_file

    if core is not None:
        psutil.Process().cpu_affinity([core])
    folder = Path(problem)
    parts = [
        load_from_ts_file(str(folder / f"{folder.name}_{s}.ts"))
        for s in ("TRAIN", "TEST")
    ]
    X, y = (np.concatenate(p) for p in zip(*parts, strict=True))
    y = np.unique(y, return_inverse=True)[1]
    data = sample(X, y, cases, length, seed)
    _, info = timing.measure(method, *data, measured)
    row = {"method": method, "cases": cases, "length": length, "seed": seed, **info}
    path = result_file(results, method, cases, length, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(f".{os.getpid()}")
    part.write_text(json.dumps(row), encoding="utf-8")
    part.replace(path)
    return row


def _line(problem, results, method, axis, seed, cores, limit):
    core, failed = cores.get(), 0
    try:
        for cases, length in SIZES[axis]:
            path = result_file(results, method, cases, length, seed)
            if not path.exists():
                name = f"{method} {cases}x{length}-{seed}"
                log = Path(results) / "logs" / f"{name.replace(' ', '-')}.txt"
                log.parent.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, "-m", __spec__.name, "one", str(results)]
                command += ["--problem", str(problem), "--core", str(core), "--fit"]
                command += [method, str(cases), str(length), str(seed)]
                env = {**os.environ, **{f"{t}_NUM_THREADS": "1" for t in timing.THREADS}}
                env["CUDA_VISIBLE_DEVICES"] = ""
                with open(log, "w", encoding="utf-8") as out:
                    subprocess.run(command, stdout=out, stderr=out, env=env)
                if not path.exists():
                    print(f"FAILED {name} ({log}); line stopped", flush=True)
                    return 1
                print("done", name, flush=True)
            if json.loads(path.read_text(encoding="utf-8"))["fit_s"] > 3600 * limit:
                print(f"{method} {axis} {seed}: stopped at the limit", flush=True)
                break
    finally:
        cores.put(core)
    return failed


def run(problem, results, methods, cores, repeats=3, limit=1.0):
    """Measure what is missing, one line of sizes on each core at a time."""
    free = queue.Queue()
    for core in cores:
        free.put(core)
    # The size both axes share is measured by the first and then found by the second.
    lines = [(m, a, s) for a in SIZES for s in range(repeats) for m in methods]
    with ThreadPoolExecutor(len(cores)) as pool:
        failed = sum(
            pool.map(lambda x: _line(problem, results, *x, free, limit), lines)
        )
    print("finished,", failed, "lines failed", flush=True)
    return failed


def growth(sizes, values):
    """Exponent of the growth: the slope between logs."""
    return float(np.polyfit(np.log(sizes), np.log(values), 1)[0])


def score(results, output):
    """Write one row for each fit, and print exponents over the four largest sizes."""
    files = sorted(Path(results).glob("*/*x*-*.json"))
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    table = {}
    for method in sorted({r["method"] for r in rows}):
        for k, axis in enumerate(SIZES):
            for what in ("fit_s", "fit_peak_bytes"):
                at = {}
                for r in rows:
                    size = r["cases"], r["length"]
                    if r["method"] == method and size in SIZES[axis]:
                        at.setdefault(size[k], []).append(r[what])
                sizes = sorted(at)[-4:]
                if len(sizes) > 1:
                    middle = [max(np.median(at[s]), 1e-9) for s in sizes]
                    table[method, axis, what] = growth(sizes, middle)
                    text = f"{table[method, axis, what]:.2f} over {sizes}"
                    print(method, axis, what, text, flush=True)
    return rows, table


def main():
    """Run or score the study."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["run", "score", "one"])
    parser.add_argument("results")
    parser.add_argument("--problem", help="folder of the problem, with its .ts files")
    parser.add_argument("--methods", nargs="+", default=["STRIDER", "RDST"])
    parser.add_argument("--cores", nargs="+", type=int, help="logical CPUs to pin to")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=float, default=1.0, help="hours")
    parser.add_argument("--output", default="scaling.csv")
    parser.add_argument("--core", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--fit", nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    results = Path(args.results).resolve()
    if args.step == "score":
        score(results, args.output)
    elif args.step == "one":
        method, *size = args.fit
        one(args.problem, results, method, *map(int, size), core=args.core)
    else:
        if not args.problem or not args.cores:
            parser.error("give --problem and --cores")
        options = args.methods, args.cores, args.repeats, args.limit
        sys.exit(bool(run(Path(args.problem).resolve(), results, *options)))


if __name__ == "__main__":
    main()
