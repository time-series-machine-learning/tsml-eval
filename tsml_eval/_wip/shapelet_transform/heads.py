"""Fit classifier heads on saved STC features (.ts files from the checkpoint run).

The data directory holds <dataset>/<dataset>_{TRAIN,TEST}.ts as written by
_transform_export.save_transform: one univariate series per case, MAX
columns then PPV. Every head uses the seed derivation of compare.evaluate,
so STC-C1-RotF here must reproduce the STC-C1 predictions exactly.
"""

import argparse
import hashlib
import json
import os
import platform
import re
from pathlib import Path
from time import perf_counter

import aeon
import numpy as np
import sklearn
from aeon.base._base import _clone_estimator
from aeon.classification.sklearn import RotationForestClassifier
from aeon.datasets import load_from_ts_file
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
from threadpoolctl import threadpool_limits

PREFIX = "STC-C1-"
# Stage 1 of ROTF_PROFILE.md: keep the RotF rotation, swap the base tree.
TREES = {
    "RotF": None,
    "RotF-GiniSqrt": (
        DecisionTreeClassifier,
        {"criterion": "gini", "max_features": "sqrt"},
    ),
    "RotF-EntropySqrt": (
        DecisionTreeClassifier,
        {"criterion": "entropy", "max_features": "sqrt"},
    ),
    "RotF-ETEntropy10": (
        ExtraTreeClassifier,
        {"criterion": "entropy", "max_features": 0.1},
    ),
    "RotF-ETGiniSqrt": (
        ExtraTreeClassifier,
        {"criterion": "gini", "max_features": "sqrt"},
    ),
}
# The no-rotation anchor, configured as the earlier ExtraTrees comparison.
EXTRA_TREES = "ExtraTrees"
# One rotation per tree, no class subsets, numba Gini sqrt tree on all cases.
SIMPLE = "SimpleRotF"
# Why SimpleRotF loses to RotF-GiniSqrt: a case subsample per group, then also
# aeon's class subsets per group, and aeon's own rotation with the numba tree
# (the same rotations as RotF-GiniSqrt, so only the tree differs).
SAMPLING = {"SimpleRotF-Group": "group", "SimpleRotF-Class": "class"}
NUMBA_TREE = "RotF-GiniSqrtNumba"
# aeon's class subsets per group, from SimpleRotF's one subsample per tree.
TREE_CLASS = "SimpleRotF-TreeClass"
# SimpleRotF with 500 trees (NEXT_EXPERIMENTS.md, univariate wrap-up). Each tree's
# seed comes from SeedSequence(seed).spawn(n_estimators), so with the same seed
# its first 200 trees are SimpleRotF's: the comparison is nested.
SIMPLE_500 = "SimpleRotF500"
SIMPLE_SAMPLING = {
    SIMPLE: "tree",
    **SAMPLING,
    TREE_CLASS: "tree-class",
    SIMPLE_500: "tree",
}
SIMPLE_TREES = {SIMPLE_500: 500}
# Candidate members of a head ensemble with Rotation Forest: standardised
# features, probabilities and train estimates (_probability_heads.py).
PROBABILITY = {
    "Ridge-PreVal": "ridge-preval",
    "Ridge-Platt": "ridge-platt",
    "LinearSVM": "linear-svm",
    "RBFSVM": "rbf-svm",
    "MLP": "mlp",
}
# Straight votes (VoteHead) of a simple rotation forest and the prevalidated
# ridge, the head of STC checkpoint 3.
VOTES = {
    "SimpleRotF-PreVal": (SIMPLE, "Ridge-PreVal"),
    "SimpleRotF-Class-PreVal": ("SimpleRotF-Class", "Ridge-PreVal"),
    "SimpleRotF500-PreVal": (SIMPLE_500, "Ridge-PreVal"),
}
HEADS = tuple(
    PREFIX + h
    for h in (
        *TREES,
        EXTRA_TREES,
        SIMPLE,
        *SAMPLING,
        NUMBA_TREE,
        TREE_CLASS,
        *PROBABILITY,
        *VOTES,
    )
)
STAGE_ONE = tuple(PREFIX + h for h in (*list(TREES)[1:], EXTRA_TREES))
SIMPLE_HEADS = (PREFIX + SIMPLE,)
ABLATION_HEADS = tuple(PREFIX + h for h in (*SAMPLING, NUMBA_TREE))
TREE_CLASS_HEADS = (PREFIX + TREE_CLASS,)
ENSEMBLE_HEADS = tuple(PREFIX + h for h in PROBABILITY)
VOTE_HEADS = tuple(PREFIX + h for h in VOTES)
# Heads that also write split-0 train estimates for HIVE-COTE: out-of-bag
# probabilities, as the STC-Rank-BinaryF train files. The first is the
# stc-heads-train experiment's head.
TRAIN_HEADS = (
    PREFIX + "RotF-GiniSqrt",
    *SIMPLE_HEADS,
    *ABLATION_HEADS,
    *TREE_CLASS_HEADS,
    *ENSEMBLE_HEADS,
    *VOTE_HEADS,
)


def make_head(name, seed):
    """Build a head with compare.evaluate's seed derivation."""
    head = name.removeprefix(PREFIX)
    if head in VOTES:
        from tsml_eval._wip.shapelet_transform._probability_heads import VoteHead

        members = [make_head(PREFIX + m, seed) for m in VOTES[head]]
        model = VoteHead([m for m, _ in members])
        info = {
            "members": list(VOTES[head]),
            "n_estimators": members[0][1].get("n_estimators"),
            **{f"member_{i}": m_info for i, (_, m_info) in enumerate(members)},
        }
        model.n_jobs = 1
        return model, {"head": head, "head_type": "VoteHead", **info}
    if head == EXTRA_TREES:
        model = ExtraTreesClassifier(
            n_estimators=500, criterion="entropy", max_features="sqrt"
        )
        info = {"n_estimators": 500, "criterion": "entropy", "max_features": "sqrt"}
    elif head in SIMPLE_SAMPLING:
        # Imported here: hali.py loads this file as a top-level module, where
        # tsml_eval is the installed package without _wip.shapelet_transform.
        from tsml_eval._wip.shapelet_transform._simple_rotation_forest import (
            SimpleRotationForest,
        )

        model = SimpleRotationForest(
            n_estimators=SIMPLE_TREES.get(head, 200), sampling=SIMPLE_SAMPLING[head]
        )
        info = {
            k: v for k, v in model.get_params().items() if k != "random_state"
        }
    elif head in PROBABILITY:
        from tsml_eval._wip.shapelet_transform._probability_heads import (
            ProbabilityHead,
        )

        model = ProbabilityHead(kind=PROBABILITY[head])
        info = {
            k: v for k, v in model.get_params().items() if k != "random_state"
        }
    elif head == NUMBA_TREE:
        from tsml_eval._wip.shapelet_transform._simple_rotation_forest import (
            GiniTree,
        )

        model = RotationForestClassifier(
            n_estimators=200, base_estimator=GiniTree(max_features="sqrt")
        )
        info = {
            "n_estimators": 200,
            "base_estimator": "GiniTree",
            "criterion": "gini",
            "max_features": "sqrt",
        }
    else:
        spec = TREES[head]
        base = None if spec is None else spec[0](**spec[1])
        model = RotationForestClassifier(n_estimators=200, base_estimator=base)
        info = {
            "n_estimators": 200,
            "base_estimator": None if spec is None else spec[0].__name__,
            **({} if spec is None else spec[1]),
        }
    model = _clone_estimator(model, seed)
    model.n_jobs = 1
    return model, {"head": head, "head_type": type(model).__name__, **info}


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _header_hashes(path):
    """Recover the transform hashes recorded in the .ts comment header."""
    text = []
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                break
            text.append(line[1:].strip())
    text = " ".join(text)
    return {
        key: match.group(1)
        for key in ("dictionary_sha256", "proposal_sha256", "thresholds_sha256")
        if (match := re.search(key + r" ([0-9a-f]{64})", text))
    }


def load(data, dataset):
    """Load train and test features with their labels and file hashes."""
    folder = Path(data) / dataset
    out = {}
    for split in ("TRAIN", "TEST"):
        path = folder / f"{dataset}_{split}.ts"
        X, y = load_from_ts_file(str(path))
        if X.ndim != 3 or X.shape[1] != 1:
            raise ValueError(f"{path.name} is not one series per case")
        out[split] = (np.ascontiguousarray(X[:, 0], dtype=np.float64), np.asarray(y))
        out[f"{split.lower()}_ts_sha256"] = _sha256(path)
    out["hashes"] = _header_hashes(folder / f"{dataset}_TRAIN.ts")
    return out


def run(data, results, name, dataset, resample, train=False):
    """Fit one head on the saved features and write its test file.

    With train, the forest is fitted by fit_predict_proba, which builds the
    same forest as fit and then scores each case with bootstrap trees that
    did not see it. The out-of-bag probabilities go to trainResample0.csv.
    The timings in both files then include the estimate.
    """
    from tsml_eval._wip.shapelet_transform.compare import _write_prediction

    if name not in HEADS:
        raise ValueError(f"Unknown head {name}")
    if train and name not in TRAIN_HEADS:
        raise ValueError(f"{name} has no train estimate")
    if resample != 0:
        raise ValueError("Saved transforms exist for split 0 only")
    folder = Path(results) / name / "Predictions" / dataset
    targets = [folder / "testResample0.csv"]
    if train:
        targets.append(folder / "trainResample0.csv")
    if all(t.is_file() and t.stat().st_size for t in targets):
        return
    start = perf_counter()
    bank = load(data, dataset)
    load_s = perf_counter() - start
    X, y_raw = bank["TRAIN"]
    Z, v_raw = bank["TEST"]
    # Same encoding as compare: LabelEncoder on the original training labels.
    encoder = LabelEncoder().fit(y_raw)
    y = encoder.transform(y_raw)
    v = encoder.transform(v_raw)
    with threadpool_limits(limits=1):
        model, info = make_head(name, resample)
        start = perf_counter()
        if train:
            train_probs = model.fit_predict_proba(X, y)
        else:
            model.fit(X, y)
        fit = perf_counter() - start
        start = perf_counter()
        probs = model.predict_proba(Z)
        predict = perf_counter() - start
    if probs.shape[1] != len(encoder.classes_):
        raise ValueError("Probability columns do not match the training classes")
    metadata = {
        **info,
        **bank["hashes"],
        "train_ts_sha256": bank["train_ts_sha256"],
        "test_ts_sha256": bank["test_ts_sha256"],
        "features": X.shape[1],
        "training_cases": X.shape[0],
        "load_s": load_s,
        "fit_s": fit,
        "predict_s": predict,
        "seed": resample,
        "classes": encoder.classes_.tolist(),
        "host": platform.node(),
        "job": os.environ.get("SLURM_JOB_ID"),
        "aeon": os.environ.get("STC_AEON_COMMIT"),
        "aeon_file": aeon.__file__,
        "tsml_eval": os.environ.get("STC_EVAL_COMMIT"),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
    }
    try:
        import resource

        metadata["peak_rss_bytes"] = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        )
    except ImportError:
        pass
    accuracy = float(np.mean(probs.argmax(1) == v))
    print(dataset, name, "accuracy", accuracy, flush=True)  # noqa: T201
    if train:
        if (
            train_probs.shape != (len(y), len(encoder.classes_))
            or not np.isfinite(train_probs).all()
        ):
            raise ValueError("Train estimate has the wrong shape or is not finite")
        kind = getattr(model, "train_estimate_kind", "OOB")
        metadata["train_estimate"] = f"{type(model).__name__}-{kind}"
        _write_prediction(
            Path(results), name, dataset, y, train_probs, metadata, train=True
        )
    _write_prediction(Path(results), name, dataset, v, probs, metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("results")
    parser.add_argument("estimator", choices=HEADS)
    parser.add_argument("dataset")
    parser.add_argument("resample", type=int, choices=[0])
    # The Slurm runner passes -tr when the experiment sets train_files.
    parser.add_argument("-tr", "--train", action="store_true")
    args = parser.parse_args()
    run(
        args.data, args.results, args.estimator, args.dataset, args.resample, args.train
    )
