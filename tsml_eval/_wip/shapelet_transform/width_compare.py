"""Hold the supervised Batch dictionary fixed and vary the number of columns."""

from copy import copy
from time import perf_counter

import numpy as np
from aeon.base._base import _clone_estimator
from aeon.classification.sklearn import RotationForestClassifier

from tsml_eval._wip.shapelet_transform import (
    BatchShapeletTransform,
    FixedRandomShapeletTransform,
)
from tsml_eval._wip.shapelet_transform._fixed_shapelet_transform import _CLASS
from tsml_eval._wip.shapelet_transform._quality_study import WIDTH_ARMS


def _counts(model):
    return np.bincount([s[_CLASS] for s in model.shapelets], minlength=model.n_classes_)


def match_columns(model, target):
    """Keep the initial IG-ranked subsequence per source class, preserving order."""
    remaining = target.copy()
    keep = []
    for i, shapelet in enumerate(model.shapelets):
        c = shapelet[_CLASS]
        if remaining[c] > 0:
            keep.append(i)
            remaining[c] -= 1
    if not keep:
        raise ValueError("Fixed and Batch have no common source classes")
    # Repack only the retained templates. Computing every test distance then
    # slicing columns would hide the actual change in prediction time.
    subset = copy(model)
    subset.shapelets = [model.shapelets[i] for i in keep]
    if getattr(model, "shapelet_channels_", None) is not None:
        subset.shapelet_channels_ = [model.shapelet_channels_[i] for i in keep]
    subset.dilations_ = model.dilations_[keep]
    subset._sorted_indices = [model._sorted_indices[i] for i in keep]
    subset._build_transform_inputs()
    return subset, keep


def evaluate_width(order, X_train, y_train, X_test, *, draws=10000, trees=200):
    """Share training discovery and separately time each dictionary and forest."""
    params = dict(n_shapelet_samples=draws, batch_size=100, random_state=0, n_jobs=1)
    start = perf_counter()
    fixed = FixedRandomShapeletTransform(**params)
    fixed.fit_transform(X_train, y_train)
    target = _counts(fixed)
    calibration = perf_counter() - start
    del fixed

    batch = BatchShapeletTransform(**params)
    start = perf_counter()
    matrix = batch.fit_transform(X_train, y_train)
    discovery = perf_counter() - start
    available = _counts(batch)
    results = {}
    for name in order:
        if name == WIDTH_ARMS[1]:
            start = perf_counter()
            model, keep = match_columns(batch, target)
            train = matrix[:, keep]
            selection = perf_counter() - start
        else:
            model, train, selection = batch, matrix, 0.0
        forest = _clone_estimator(RotationForestClassifier(n_estimators=trees), 0)
        forest.n_jobs = 1
        start = perf_counter()
        forest.fit(
            np.nan_to_num(train, copy=False, nan=-1, posinf=-1, neginf=-1), y_train
        )
        forest_fit = perf_counter() - start
        start = perf_counter()
        test = model.transform(X_test)
        transform = perf_counter() - start
        probabilities = forest.predict_proba(
            np.nan_to_num(test, copy=False, nan=-1, posinf=-1, neginf=-1)
        )
        predict = perf_counter() - start
        results[name] = (
            probabilities,
            {
                "transform": type(model).__name__,
                "quality_measure": "information_gain",
                "draws": draws,
                "trees": trees,
                "width": train.shape[1],
                "fixed_counts": target.tolist(),
                "batch_counts": available.tolist(),
                "retained_counts": _counts(model).tolist(),
                "shortfall": np.maximum(target - available, 0).tolist(),
                "calibration_s": calibration,
                "discovery_s": discovery,
                "selection_s": selection,
                "fit_transform_s": discovery + selection,
                "transform_s": transform,
                "fit_s": discovery + selection + forest_fit,
                "predict_s": predict,
            },
        )
        del forest, test, train, model
    return results
