"""Single-threaded classifier timing and resident memory on two supplied splits."""

import argparse
import gc
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np
import psutil
from aeon.classification.shapelet_based import (
    RDSTClassifier,
    ShapeletTransformClassifier,
)
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

from tsml_eval._wip.shapelet_transform import confirmation
from tsml_eval._wip.shapelet_transform._batch_shapelet_transform import _numba_threads
from tsml_eval.utils.datasets import load_experiment_data


def _classifier(name, warm):
    if name == "STC":
        return ShapeletTransformClassifier(
            n_shapelet_samples=50 if warm else 10000, n_jobs=1, random_state=0
        )
    return RDSTClassifier(max_shapelets=50 if warm else 10000, n_jobs=1, random_state=0)


def _worker(pipe, data, dataset, name):
    with threadpool_limits(limits=1), _numba_threads(1):
        X, labels, test, truth, _ = load_experiment_data(data, dataset, 0, False)
        encoder = LabelEncoder().fit(labels)
        y = encoder.transform(labels)
        warm = np.random.default_rng(1).normal(size=(20, X.shape[1], 36))
        warm_y = np.arange(len(warm)) % 2
        if name == "MinIG-Count":
            confirmation._evaluate(name, warm, warm_y, warm[:4], 0, 50, 10)
        else:
            _classifier(name, True).fit(warm, warm_y).predict_proba(warm[:4])
        gc.collect()
        pipe.send("ready")
        pipe.recv()
        if name == "MinIG-Count":
            probs, stats = confirmation._evaluate(name, X, y, test, 0, 10000, 1000)
            fit, predict = stats["fit_s"], stats["predict_s"]
        else:
            model = _classifier(name, False)
            start = time.perf_counter()
            model.fit(X, y)
            fit = time.perf_counter() - start
            start = time.perf_counter()
            probs = model.predict_proba(test)
            predict = time.perf_counter() - start
        pipe.send(
            dict(
                fit_s=fit,
                predict_s=predict,
                total_s=fit + predict,
                accuracy=float(np.mean(probs.argmax(1) == encoder.transform(truth))),
            )
        )
        pipe.recv()


def measure(data, dataset, name):
    """Sample a fresh worker from the parent to avoid GIL-related gaps."""
    context = multiprocessing.get_context("spawn")
    conn, child = context.Pipe()
    worker = context.Process(target=_worker, args=(child, data, dataset, name))
    worker.start()
    child.close()
    try:
        if conn.recv() != "ready":
            raise RuntimeError("Benchmark warm-up failed")
        process = psutil.Process(worker.pid)
        baseline = peak = process.memory_info().rss
        conn.send("go")
        samples = 0
        while True:
            peak = max(peak, process.memory_info().rss)
            samples += 1
            if conn.poll():
                result = conn.recv()
                break
            time.sleep(0.005)
        conn.send("done")
    finally:
        conn.close()
        worker.join()
    if worker.exitcode:
        raise RuntimeError(f"Benchmark worker exited with code {worker.exitcode}")
    return dict(
        dataset=dataset,
        method=name,
        baseline_rss_bytes=baseline,
        peak_rss_bytes=peak,
        extra_rss_bytes=peak - baseline,
        samples=samples,
        **result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    with args.output.open("x") as out:
        for repeat in range(args.repeats):
            for group, dataset in [("UCR", "GunPoint"), ("Multiverse", "Epilepsy")]:
                methods = ["STC", "RDST", "MinIG-Count"]
                for name in methods[repeat % 3 :] + methods[: repeat % 3]:
                    record = measure(str(args.data / group), dataset, name)
                    line = json.dumps(dict(repeat=repeat, **record))
                    print(line, flush=True)  # noqa: T201
                    print(line, file=out, flush=True)
