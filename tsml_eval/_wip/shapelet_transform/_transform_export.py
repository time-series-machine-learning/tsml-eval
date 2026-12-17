"""Save fitted STC features as aeon .ts files for head experiments."""

import hashlib
import os
import shutil
from pathlib import Path

import numpy as np
from aeon.datasets import load_from_ts_file
from aeon.datasets._data_writers import save_to_ts_file


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_transform(directory, dataset, train, test, y_train, y_test, header):
    """Write <directory>/<dataset>/<dataset>_{TRAIN,TEST}.ts and verify a reload.

    Each case is one univariate series of its feature vector. aeon writes
    float64 with the shortest repr that round-trips, so the reload must equal
    the features used by the head exactly. Files are written to a temporary
    folder and moved into place only after the check.
    """
    final = Path(directory) / dataset
    tmp = Path(directory) / f".{dataset}.tmp{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    out = {}
    for suffix, X, y in (("_TRAIN", train, y_train), ("_TEST", test, y_test)):
        X = np.ascontiguousarray(X, dtype=np.float64)
        y = np.asarray(y).astype(str)
        save_to_ts_file(
            X[:, None, :],
            y,
            label_type="classification",
            path=str(tmp),
            problem_name=dataset,
            file_suffix=suffix,
            header=header,
        )
        path = tmp / f"{dataset}{suffix}.ts"
        X2, y2 = load_from_ts_file(str(path))
        if X2.shape != X[:, None, :].shape or not np.array_equal(X2[:, 0], X):
            raise ValueError(f"{path.name} does not reload to the same features")
        if not np.array_equal(np.asarray(y2).astype(str), y):
            raise ValueError(f"{path.name} does not reload to the same labels")
        out[f"{suffix[1:].lower()}_ts_sha256"] = _sha256(path)
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    out["transform_dir"] = str(final)
    return out
