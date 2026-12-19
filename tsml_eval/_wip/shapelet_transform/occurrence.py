"""Count subthreshold matches of the retained, distance-ranked STC templates."""

import hashlib

import numpy as np
from aeon.utils.numba.general import AEON_NUMBA_STD_THRESHOLD
from numba import njit

from ._fixed_shapelet_transform import _window_moments
from ._shapelet_distance import _channel


@njit(cache=True)
def _distances(series, template, stride, normalise, out):
    """Fill the valid prefix of out with MSE at every start, including overlaps."""
    k = len(template)
    starts = len(series) - (k - 1) * stride
    if starts <= 0:
        raise ValueError("No valid starts for the retained template")
    for start in range(starts):
        origin, mean, scale = 0.0, 0.0, 1.0
        if normalise:
            origin, _, _, mean, std = _window_moments(series[start::stride], 0, k)
            scale = 1.0 / std if std > AEON_NUMBA_STD_THRESHOLD else 0.0
        total = 0.0
        for j in range(k):
            val = (series[start + j * stride] - origin - mean) * scale
            diff = template[j] - val
            total += diff * diff
        out[start] = total / k
    return starts


def thresholds(model, X, y, seed):
    """Sample RDST-style cutoffs using only same-class training distances."""
    rng = np.random.default_rng([seed, 3])
    groups = {label: np.flatnonzero(y == label) for label in np.unique(y)}
    cutoffs = np.empty(len(model.shapelets))
    scratch = np.empty(max(case.shape[1] for case in X))
    for j, shapelet in enumerate(model.shapelets):
        _, _, _, channel, source, _, _, template = shapelet
        group = groups[y[source]]
        case = rng.choice(group[group != source]) if len(group) > 1 else source
        starts = _distances(
            X[case][channel],
            template,
            model.dilations_[j],
            model.normalise_[j],
            scratch,
        )
        low, high = np.percentile(scratch[:starts], [5, 10])
        cutoffs[j] = rng.uniform(low, high)
    return cutoffs


@njit(cache=True)
def _occurrences(
    values,
    offsets,
    n_channels,
    channels,
    templates,
    boundaries,
    strides,
    normalise,
    cutoffs,
    ppv,
    out,
):
    scratch = np.empty(np.max(np.diff(offsets)) // n_channels)
    for i in range(len(offsets) - 1):
        for j in range(len(channels)):
            series = _channel(values, offsets, n_channels, i, channels[j])
            template = templates[boundaries[j] : boundaries[j + 1]]
            starts = _distances(series, template, strides[j], normalise[j], scratch)
            hits = 0
            for pos in range(starts):
                if scratch[pos] < cutoffs[j]:
                    hits += 1
            out[i, j] = hits / starts if ppv else hits


def augment(model, X, distances, cutoffs, *, ppv):
    """Preserve the original distance columns and append one feature per template."""
    values, offsets = model._pack_collection(X)
    width = len(model.shapelets)
    if distances.shape != (len(X), width) or cutoffs.shape != (width,):
        raise ValueError("Expected one distance column and cutoff per shapelet")
    out = np.empty((len(X), 2 * width))
    out[:, :width] = distances
    _occurrences(
        values,
        offsets,
        model.n_channels_,
        model._transform_channels,
        model._transform_values,
        model._transform_offsets,
        model.dilations_,
        model.normalise_,
        cutoffs,
        ppv,
        out[:, width:],
    )
    return out


def dictionary_digest(model):
    """Verify identical ordered templates, sources, strides and flags across workers."""
    digest = hashlib.sha256()
    for array in (
        np.asarray([s[1:6] for s in model.shapelets], dtype=np.int64),
        model._transform_values,
        model.dilations_,
        model.normalise_,
    ):
        digest.update(array.tobytes())
    sets = getattr(model, "shapelet_channels_", None) or ()
    if any(len(dims) > 1 for dims in sets):
        # Single-channel dictionaries keep their historical digest.
        digest.update(model._transform_set_bounds.tobytes())
        digest.update(model._transform_set_channels.tobytes())
    return digest.hexdigest()
