"""Compare dilated distance and convolution pooling under fixed STC sampling."""

import hashlib

import numpy as np
from aeon.utils.numba.general import AEON_NUMBA_STD_THRESHOLD
from numba import njit

from ._batch_shapelet_transform import (
    BatchShapeletTransform,
    _channel_template,
    _template,
)
from ._fixed_shapelet_transform import _window_moments
from ._quality_study import (
    CALIB_DESIGNS,
    CALIB_RULES,
    CREDIT_RANK,
    MI_RANK,
    POOL_DESIGNS,
    RANKS,
    SAMPLING_ARMS,
    UNIFORM_CASE,
)
from ._shapelet_distance import _channel
from ._shapelet_quality import (
    _BEST_CLASS_F,
    QUALITY_MEASURES,
    TARGET_MEASURES,
    _best_class_f,
    _shapelet_quality,
    _target_quality,
    scoring_target,
)
from ._threads import run, split
from .occurrence import _distances, augment

_DESIGNS = {**POOL_DESIGNS, **CALIB_DESIGNS}
_RANKING_DESIGNS = {
    **RANKS,
    **dict.fromkeys(SAMPLING_ARMS, RANKS["STC-Rank-BinaryF"]),
    CREDIT_RANK: ("best_class_f", False),
    MI_RANK: ("mutual_information", False),
}
_DESIGNS.update({name: ("dot", "ppv", "best_score") for name in _RANKING_DESIGNS})


@njit(cache=True, inline="always")
def _response(x, start, t, stride, norm, corrected):
    """Compute the dot product, optionally subtracting half the window energy."""
    origin, mean, scale = 0.0, 0.0, 1.0
    if norm:
        origin, _, _, mean, std = _window_moments(x[start::stride], 0, len(t))
        scale = 1.0 / std if std > AEON_NUMBA_STD_THRESHOLD else 0.0
    value = 0.0
    for j in range(len(t)):
        v = (x[start + j * stride] - origin - mean) * scale
        value += v * (t[j] - 0.5 * v) if corrected else v * t[j]
    return value


@njit(cache=True)
def _pool(x, t, stride, norm, corrected, cutoff):
    """Compute both features in one pass, including negative maxima."""
    n = len(x) - (len(t) - 1) * stride
    if n <= 0:
        raise ValueError("Query shorter than the dilated shapelet span")
    best = -np.inf
    hits = 0
    for start in range(n):
        value = _response(x, start, t, stride, norm, corrected)
        best = max(best, value)
        hits += value > cutoff
    return best, hits / n


@njit(cache=True)
def _set_responses(values, base, size, dims, t, stride, norm, corrected, out):
    """Write the summed response at every start into out and return the count.

    The case starts at ``base`` in the channel-major buffer and each channel
    holds ``size`` values. ``t`` holds one template per channel in ``dims``.
    Each channel's windows are normalised on their own. The channel loop sits
    outside the start loop, so each pass reads one contiguous channel, and a
    single channel reproduces ``_pool`` and ``_cutoff`` exactly.
    """
    k = len(t) // len(dims)
    n = size - (k - 1) * stride
    if n <= 0:
        raise ValueError("Query shorter than the dilated shapelet span")
    for start in range(n):
        out[start] = 0.0
    for c in range(len(dims)):
        lo = base + dims[c] * size
        x = values[lo : lo + size]
        tc = t[c * k : (c + 1) * k]
        for start in range(n):
            out[start] += _response(x, start, tc, stride, norm, corrected)
    return n


@njit(cache=True)
def _set_pool(values, base, size, dims, t, stride, norm, corrected, cutoff, out):
    """Both pooled features of a (multi-channel) template, as ``_pool``."""
    if len(dims) == 1:
        # The fused loop skips the buffer pass, a few percent faster.
        lo = base + dims[0] * size
        return _pool(values[lo : lo + size], t, stride, norm, corrected, cutoff)
    n = _set_responses(values, base, size, dims, t, stride, norm, corrected, out)
    best = -np.inf
    hits = 0
    for start in range(n):
        value = out[start]
        best = max(best, value)
        hits += value > cutoff
    return best, hits / n


@njit(cache=True)
def _cutoff(x, t, stride, norm, corrected, u):
    n = len(x) - (len(t) - 1) * stride
    responses = np.empty(n)
    for start in range(n):
        responses[start] = _response(x, start, t, stride, norm, corrected)
    return _upper_cutoff(responses, u)


@njit(cache=True)
def _upper_cutoff(responses, u):
    # Reverse the interpolation direction to pair with the ED lower tail.
    low, high = np.percentile(responses, (90.0, 95.0))
    return high + u * (low - high)


@njit(cache=True)
def _energy_pool(x, t, stride, cutoff):
    """Leave the raw maximum unchanged and penalise energy only for PPV."""
    n = len(x) - (len(t) - 1) * stride
    if n <= 0:
        raise ValueError("Query shorter than the dilated shapelet span")
    best = -np.inf
    hits = 0
    for start in range(n):
        dot, corrected = 0.0, 0.0
        for j in range(len(t)):
            v = x[start + j * stride]
            dot += v * t[j]
            corrected += v * (t[j] - 0.5 * v)
        best = max(best, dot)
        hits += corrected > cutoff
    return best, hits / n


@njit(cache=True)
def _global_raw(values, offsets, channels, ch, t, stride, u, maxima, ppv):
    """Use every valid training start, buffering one raw candidate at a time."""
    span = (len(t) - 1) * stride
    total = len(values) // channels - len(maxima) * span
    responses = np.empty(total)
    pos = 0
    for r in range(len(maxima)):
        x = _channel(values, offsets, channels, r, ch)
        best = -np.inf
        for start in range(len(x) - span):
            value = _response(x, start, t, stride, False, False)
            responses[pos] = value
            best = max(best, value)
            pos += 1
        maxima[r] = best
    cutoff = _upper_cutoff(responses, u)
    pos = 0
    for r in range(len(maxima)):
        n = (offsets[r + 1] - offsets[r]) // channels - span
        hits = 0
        for i in range(pos, pos + n):
            hits += responses[i] > cutoff
        ppv[r] = hits / n
        pos += n
    return cutoff


@njit(cache=True)
def _score(
    values,
    offsets,
    channels,
    candidates,
    channel_sets,
    set_sizes,
    ids,
    y,
    counts,
    klog,
    scores,
    cache,
    strides,
    flags,
    refs,
    fractions,
    corrected,
    both,
    cutoffs,
    proportions,
    ppv_wins,
    global_raw,
    energy_raw,
    measure,
    exclude_source,
    priorities,
    variable=None,
    credit=None,
):
    maxima = np.empty(len(y))
    ppv = np.empty(len(y))
    # One response buffer, reused by every case and candidate.
    scratch = np.empty(np.max(np.diff(offsets)) // channels)
    for i, slot in enumerate(ids):
        case, length, pos, ch = candidates[slot]
        stride = strides[slot]
        norm = flags[slot]
        dims = channel_sets[slot, : set_sizes[slot]]
        t, _ = _channel_template(
            values, offsets, channels, case, dims, pos, length, stride, norm
        )
        # The global and energy PPV rules exist for single channels only. The
        # transform refuses multi-channel candidates under those rules.
        if global_raw and not norm:
            cutoff = _global_raw(
                values, offsets, channels, ch, t, stride, fractions[i], maxima, ppv
            )
        elif energy_raw and not norm:
            ref = _channel(values, offsets, channels, refs[i], ch)
            cutoff = _cutoff(ref, t, stride, norm, True, fractions[i])
            for r in range(len(y)):
                x = _channel(values, offsets, channels, r, ch)
                maxima[r], ppv[r] = _energy_pool(x, t, stride, cutoff)
        else:
            ref = refs[i]
            n = _set_responses(
                values,
                offsets[ref],
                (offsets[ref + 1] - offsets[ref]) // channels,
                dims,
                t,
                stride,
                norm,
                corrected,
                scratch,
            )
            cutoff = _upper_cutoff(scratch[:n], fractions[i])
            for r in range(len(y)):
                maxima[r], ppv[r] = _set_pool(
                    values,
                    offsets[r],
                    (offsets[r + 1] - offsets[r]) // channels,
                    dims,
                    t,
                    stride,
                    norm,
                    corrected,
                    cutoff,
                    scratch,
                )
        cutoffs[slot] = cutoff
        if variable is not None:
            variable[slot] = maxima.max() > maxima.min() or ppv.max() > ppv.min()
        # Scan high responses first to match the ED split order for corrected max.
        exclude = case if exclude_source else -1
        if measure == -1:
            gain = priorities[i]
            ppv_gain = 0.0
        elif measure == _BEST_CLASS_F and exclude < 0:
            # Credit the class that the winning feature separates best.
            gain, label = _best_class_f(-maxima, y, len(counts))
            ppv_gain, ppv_label = (
                _best_class_f(-ppv, y, len(counts)) if both else (0.0, 0)
            )
            if credit is not None:
                credit[slot] = ppv_label if ppv_gain > gain else label
        else:
            gain = _shapelet_quality(
                -maxima, y, y[case], counts, klog, measure, exclude
            )
            ppv_gain = (
                _shapelet_quality(-ppv, y, y[case], counts, klog, measure, exclude)
                if both
                else 0.0
            )
        ppv_wins[slot] = ppv_gain > gain
        scores[slot] = max(gain, ppv_gain)
        if len(cache):
            cache[slot] = maxima
            proportions[slot] = ppv


@njit(cache=True)
def _predict(
    values,
    offsets,
    channels,
    set_bounds,
    set_channels,
    templates,
    bounds,
    strides,
    flags,
    corrected,
    cutoffs,
    energy_raw=False,
):
    """MAX then PPV columns for every template, in dictionary order.

    Template ``j`` spans ``templates[bounds[j]:bounds[j + 1]]`` and its
    channels are ``set_channels[set_bounds[j]:set_bounds[j + 1]]``. Both
    bounds arrays may be slices that start above zero.
    """
    width = len(set_bounds) - 1
    out = np.empty((len(offsets) - 1, 2 * width))
    scratch = np.empty(np.max(np.diff(offsets)) // channels)
    for r in range(len(out)):
        base = offsets[r]
        size = (offsets[r + 1] - base) // channels
        for j in range(width):
            t = templates[bounds[j] : bounds[j + 1]]
            dims = set_channels[set_bounds[j] : set_bounds[j + 1]]
            if energy_raw and not flags[j]:
                x = _channel(values, offsets, channels, r, dims[0])
                out[r, j], out[r, width + j] = _energy_pool(
                    x, t, strides[j], cutoffs[j]
                )
            else:
                out[r, j], out[r, width + j] = _set_pool(
                    values,
                    base,
                    size,
                    dims,
                    t,
                    strides[j],
                    flags[j],
                    corrected,
                    cutoffs[j],
                    scratch,
                )
    return out


# Fast kernels, for one channel and then for channel sets. They compute what
# _score and _predict compute, which stay as the reference, up to rounding. A
# normalised template sums to zero, so a window's mean cancels in the dot product
# and only 1 / std is needed. That depends on the case, channel and stride but not
# the template, so templates are grouped to share it. Responses are built for many
# starts at once, which the compiler can vectorise. Windows that vary little about
# their own mean lose digits this way, so _inverse_std marks them and _repair redoes
# their dot products about a local origin, from the series as given.
_TILE = 512
# Variance over mean square, after centring the series, below which a window is redone.
_NEARLY_FLAT = 1e-6
_FASTMATH = {"nnan", "nsz", "contract"}


@njit(cache=True, fastmath=_FASTMATH, error_model="numpy")
def _dots(x, t, stride, first, n, out):
    """Dot product of t with the n dilated windows of x from start first."""
    out = out[:n]
    k = len(t)
    for i in range(n):
        out[i] = 0.0
    j = 0
    while j + 4 <= k:
        lo = first + j * stride
        a = x[lo : lo + n]
        b = x[lo + stride : lo + stride + n]
        c = x[lo + 2 * stride : lo + 2 * stride + n]
        d = x[lo + 3 * stride : lo + 3 * stride + n]
        ta, tb, tc, td = t[j], t[j + 1], t[j + 2], t[j + 3]
        for i in range(n):
            out[i] += ta * a[i] + tb * b[i] + tc * c[i] + td * d[i]
        j += 4
    while j < k:
        lo = first + j * stride
        a = x[lo : lo + n]
        ta = t[j]
        for i in range(n):
            out[i] += ta * a[i]
        j += 1


@njit(cache=True, fastmath=_FASTMATH, error_model="numpy")
def _inverse_std(x, raw, k, stride, n, sums, squares, out, marks):
    """1 / std of the n dilated windows of a series, 0 if flat, and marked windows.

    ``x`` is ``raw`` less its mean. Direct sums, not rolling ones, so a spike leaves
    no error in later windows. The variance of a nearly flat window loses precision to
    cancellation, so those are recomputed about a local origin by _window_moments, from
    ``raw`` because centring rounds too. The starts of those that are not flat are
    written to ``marks``, in order, and their number is returned.
    """
    sums, squares, out = sums[:n], squares[:n], out[:n]
    for i in range(n):
        sums[i] = 0.0
        squares[i] = 0.0
    for j in range(k):
        a = x[j * stride : j * stride + n]
        for i in range(n):
            sums[i] += a[i]
            squares[i] += a[i] * a[i]
    scale = 1.0 / k
    suspect = 0
    for i in range(n):
        mean = sums[i] * scale
        square = squares[i] * scale
        variance = square - mean * mean
        flat = variance <= _NEARLY_FLAT * square + 1e-15
        suspect += flat
        out[i] = 1.0 / np.sqrt(1.0 if flat else variance)
        sums[i] = 1.0 if flat else 0.0
    marked = 0
    if suspect:
        for i in range(n):
            if sums[i] == 1.0:
                std = _window_moments(raw[i::stride], 0, k)[4]
                out[i] = 0.0
                if std > AEON_NUMBA_STD_THRESHOLD:
                    out[i] = 1.0 / std
                    marks[marked] = i
                    marked += 1
    return marked


@njit(cache=True)
def _repair(raw, t, stride, marks, at, stop, out):
    """Redo the dot products of the marked windows before ``stop``.

    ``marks`` is read from ``at``, and the position reached is returned, so that tiles
    are repaired in turn. ``out`` holds the tile that ends at ``stop``.
    """
    first = stop - len(out)
    while at < len(marks) and marks[at] < stop:
        i = marks[at]
        value = 0.0
        for j in range(1, len(t)):
            value += t[j] * (raw[i + j * stride] - raw[i])
        out[i - first] = value
        at += 1
    return at


@njit(cache=True, fastmath=_FASTMATH)
def _reduce(responses, n, cutoff, best):
    """Running maximum and the number of responses above the cutoff."""
    hits = 0
    for i in range(n):
        value = responses[i]
        best = value if value > best else best
        hits += value > cutoff
    return best, hits


@njit(cache=True, fastmath=_FASTMATH)
def _reduce_scaled(responses, scales, n, cutoff, best):
    hits = 0
    for i in range(n):
        value = responses[i] * scales[i]
        best = value if value > best else best
        hits += value > cutoff
    return best, hits


@njit(cache=True)
def _fast_pool(x, raw, t, stride, norm, scales, marks, cutoff, out):
    """MAX and PPV as _pool, in tiles that stay in the first-level cache."""
    n = len(x) - (len(t) - 1) * stride
    best = -np.inf
    hits, at = 0, 0
    for lo in range(0, n, _TILE):
        size = min(_TILE, n - lo)
        _dots(x, t, stride, lo, size, out)
        if norm:
            if at < len(marks):
                at = _repair(raw, t, stride, marks, at, lo + size, out[:size])
            best, h = _reduce_scaled(out, scales[lo : lo + size], size, cutoff, best)
        else:
            best, h = _reduce(out, size, cutoff, best)
        hits += h
    return best, hits / n


@njit(cache=True)
def _starts(size, k, stride):
    n = size - (k - 1) * stride
    if n <= 0:
        raise ValueError("Query shorter than the dilated shapelet span")
    return n


@njit(cache=True)
def _centre(x, out):
    """Copy x less its mean into out and return the filled part."""
    out = out[: len(x)]
    mean = x.mean()
    for i in range(len(x)):
        out[i] = x[i] - mean
    return out


@njit(cache=True)
def _rank(
    maxima,
    ppv,
    candidates,
    ids,
    y,
    counts,
    klog,
    scores,
    cache,
    both,
    proportions,
    ppv_wins,
    measure,
    exclude_source,
    rows,
    variable,
    target=None,
):
    """Score candidates on their MAX and PPV over the cases in ``rows``.

    A continuous ``target`` for those cases replaces the class labels.
    ``both`` is 0 to rank by MAX alone, 1 by the better of the two, 2 by PPV alone.
    """
    y_rows = y[rows]
    for i, slot in enumerate(ids):
        case = candidates[slot, 0]
        if variable is not None:
            variable[slot] = (
                maxima[i].max() > maxima[i].min() or ppv[i].max() > ppv[i].min()
            )
        exclude = -1
        if exclude_source:
            for r in range(len(rows)):
                if rows[r] == case:
                    exclude = r
        # Scan high responses first, as _score does.
        gain = ppv_gain = 0.0
        if both != 2:
            if target is not None:
                gain = _target_quality(maxima[i], target, measure)
            else:
                gain = _shapelet_quality(
                    -maxima[i], y_rows, y[case], counts, klog, measure, exclude
                )
        if both:
            if target is not None:
                ppv_gain = _target_quality(ppv[i], target, measure)
            else:
                ppv_gain = _shapelet_quality(
                    -ppv[i], y_rows, y[case], counts, klog, measure, exclude
                )
        ppv_wins[slot] = ppv_gain > gain
        scores[slot] = max(gain, ppv_gain)
        if len(cache):
            cache[slot] = maxima[i]
            proportions[slot] = ppv[i]


@njit(cache=True, nogil=True)
def _fast_score(
    values,
    offsets,
    channels,
    candidates,
    ids,
    y,
    counts,
    klog,
    scores,
    cache,
    strides,
    flags,
    refs,
    fractions,
    both,
    cutoffs,
    proportions,
    ppv_wins,
    measure,
    exclude_source,
    rows,
    variable=None,
    target=None,
):
    """_score for single-channel dot products with the single-reference rule.

    Candidates are scored on the cases in ``rows``, with ``counts`` and ``klog``
    for those cases. The feature cache needs all the cases in order.
    """
    size = len(ids)
    k = candidates[ids[0], 1]
    longest = np.max(np.diff(offsets)) // channels
    out, scales = np.empty(longest), np.empty(longest)
    sums, squares, centred = np.empty(longest), np.empty(longest), np.empty(longest)
    marks, marked = np.empty(longest, dtype=np.int64), 0
    templates = np.empty((size, k))
    maxima, ppv = np.empty((size, len(rows))), np.empty((size, len(rows)))
    keys = np.empty(size, dtype=np.int64)
    for i, slot in enumerate(ids):
        case, length, pos, ch = candidates[slot]
        stride, norm = strides[slot], flags[slot]
        source = _channel(values, offsets, channels, case, ch)
        templates[i] = _template(source, pos, length, stride, norm)[0]
        x = _channel(values, offsets, channels, refs[i], ch)
        n = _starts(len(x), k, stride)
        if norm:
            c = _centre(x, centred)
            _dots(c, templates[i], stride, 0, n, out)
            marked = _inverse_std(c, x, k, stride, n, sums, squares, scales, marks)
            _repair(x, templates[i], stride, marks[:marked], 0, n, out[:n])
            for q in range(n):
                out[q] *= scales[q]
        else:
            _dots(x, templates[i], stride, 0, n, out)
        cutoffs[slot] = _upper_cutoff(out[:n], fractions[i])
        keys[i] = (int(norm) * channels + ch) * (longest + 1) + stride
    order = np.argsort(keys, kind="mergesort")
    start = 0
    while start < size:
        stop = start + 1
        while stop < size and keys[order[stop]] == keys[order[start]]:
            stop += 1
        slot = ids[order[start]]
        ch, stride, norm = candidates[slot, 3], strides[slot], flags[slot]
        for r in range(len(rows)):
            raw = _channel(values, offsets, channels, rows[r], ch)
            n = _starts(len(raw), k, stride)
            x = raw
            if norm:
                x = _centre(raw, centred)
                marked = _inverse_std(
                    x, raw, k, stride, n, sums, squares, scales, marks
                )
            for g in range(start, stop):
                i = order[g]
                maxima[i, r], ppv[i, r] = _fast_pool(
                    x,
                    raw,
                    templates[i],
                    stride,
                    norm,
                    scales,
                    marks[:marked],
                    cutoffs[ids[i]],
                    out,
                )
        start = stop
    _rank(
        maxima,
        ppv,
        candidates,
        ids,
        y,
        counts,
        klog,
        scores,
        cache,
        both,
        proportions,
        ppv_wins,
        measure,
        exclude_source,
        rows,
        variable,
        target,
    )


@njit(cache=True, nogil=True)
def _fast_predict(
    values, offsets, channels, dims, templates, bounds, strides, flags, cutoffs
):
    """_predict for single-channel templates of one length."""
    width = len(dims)
    k = bounds[1] - bounds[0]
    longest = np.max(np.diff(offsets)) // channels
    buffer, scales = np.empty(longest), np.empty(longest)
    sums, squares, centred = np.empty(longest), np.empty(longest), np.empty(longest)
    marks, marked = np.empty(longest, dtype=np.int64), 0
    out = np.empty((len(offsets) - 1, 2 * width))
    keys = np.empty(width, dtype=np.int64)
    for j in range(width):
        keys[j] = (int(flags[j]) * channels + dims[j]) * (longest + 1) + strides[j]
    order = np.argsort(keys, kind="mergesort")
    for r in range(len(out)):
        # Refuse a case that is too short for any template. The keys cannot be relied on
        # for this, because a stride above the longest series can repeat another's key.
        _starts((offsets[r + 1] - offsets[r]) // channels, k, np.max(strides))
        last = -1
        x = raw = centred
        for j in order:
            if keys[j] != last:
                last = keys[j]
                raw = _channel(values, offsets, channels, r, dims[j])
                n = _starts(len(raw), k, strides[j])
                x = raw
                if flags[j]:
                    x = _centre(raw, centred)
                    marked = _inverse_std(
                        x, raw, k, strides[j], n, sums, squares, scales, marks
                    )
            t = templates[bounds[j] : bounds[j + 1]]
            out[r, j], out[r, width + j] = _fast_pool(
                x,
                raw,
                t,
                strides[j],
                flags[j],
                scales,
                marks[:marked],
                cutoffs[j],
                buffer,
            )
    return out


@njit(cache=True, fastmath=_FASTMATH)
def _add(total, out, n):
    for i in range(n):
        total[i] += out[i]


@njit(cache=True, fastmath=_FASTMATH)
def _add_scaled(total, out, scales, n):
    for i in range(n):
        total[i] += out[i] * scales[i]


@njit(cache=True)
def _prepare(x, k, stride, centred, scales, marks, sums, squares):
    """Centre one channel, store 1 / std of its windows and count the marked ones."""
    c = _centre(x, centred)
    n = _starts(len(x), k, stride)
    return _inverse_std(c, x, k, stride, n, sums, squares, scales, marks)


@njit(cache=True)
def _set_sum(
    values,
    base,
    size,
    dims,
    t,
    stride,
    norm,
    centred,
    scales,
    marks,
    marked,
    at,
    lo,
    n,
    out,
    total,
):
    """Responses summed over ``dims`` for the ``n`` starts from ``lo``.

    Channel ``d`` is the ``size`` values from ``base + d * size``. If ``norm``, row
    ``d`` of ``centred``, ``scales`` and ``marks`` holds what _prepare made of it, with
    ``marked[d]`` marks. ``at[c]`` is the next mark to repair for ``dims[c]``.
    """
    k = len(t) // len(dims)
    total[:n] = 0.0
    for c in range(len(dims)):
        d = dims[c]
        tc = t[c * k : (c + 1) * k]
        x = values[base + d * size : base + (d + 1) * size]
        if norm:
            _dots(centred[d, :size], tc, stride, lo, n, out)
            if at[c] < marked[d]:
                at[c] = _repair(
                    x, tc, stride, marks[d, : marked[d]], at[c], lo + n, out[:n]
                )
            _add_scaled(total, out, scales[d, lo : lo + n], n)
        else:
            _dots(x, tc, stride, lo, n, out)
            _add(total, out, n)


@njit(cache=True)
def _fast_set_pool(
    values,
    base,
    size,
    dims,
    t,
    stride,
    norm,
    centred,
    scales,
    marks,
    marked,
    cutoff,
    at,
    out,
    total,
):
    """MAX and PPV as _set_pool, in tiles that stay in the first-level cache."""
    n = _starts(size, len(t) // len(dims), stride)
    best = -np.inf
    hits = 0
    at[:] = 0
    for lo in range(0, n, _TILE):
        m = min(_TILE, n - lo)
        _set_sum(
            values,
            base,
            size,
            dims,
            t,
            stride,
            norm,
            centred,
            scales,
            marks,
            marked,
            at,
            lo,
            m,
            out,
            total,
        )
        best, h = _reduce(total, m, cutoff, best)
        hits += h
    return best, hits / n


@njit(cache=True, nogil=True)
def _fast_set_score(
    values,
    offsets,
    channels,
    candidates,
    channel_sets,
    set_sizes,
    ids,
    y,
    counts,
    klog,
    scores,
    cache,
    strides,
    flags,
    refs,
    fractions,
    both,
    cutoffs,
    proportions,
    ppv_wins,
    measure,
    exclude_source,
    rows,
    variable=None,
    target=None,
):
    """_fast_score for candidates of one length on one or more channels.

    Candidates are grouped by stride. Within a case and group, each channel is
    centred and its scales computed once, when a candidate first needs them.
    """
    size = len(ids)
    k = candidates[ids[0], 1]
    longest = np.max(np.diff(offsets)) // channels
    out, total = np.empty(longest), np.empty(longest)
    sums, squares = np.empty(longest), np.empty(longest)
    centred, scales = np.empty((channels, longest)), np.empty((channels, longest))
    marks = np.empty((channels, longest), dtype=np.int64)
    marked = np.zeros(channels, dtype=np.int64)
    at = np.zeros(channel_sets.shape[1], dtype=np.int64)
    ready = np.full(channels, -1, dtype=np.int64)
    templates = np.empty((size, k * channel_sets.shape[1]))
    maxima, ppv = np.empty((size, len(rows))), np.empty((size, len(rows)))
    keys = np.empty(size, dtype=np.int64)
    for i, slot in enumerate(ids):
        case, length, pos, _ = candidates[slot]
        stride, norm = strides[slot], flags[slot]
        dims = channel_sets[slot, : set_sizes[slot]]
        t = templates[i, : k * len(dims)]
        t[:] = _channel_template(
            values, offsets, channels, case, dims, pos, length, stride, norm
        )[0]
        base = offsets[refs[i]]
        m = (offsets[refs[i] + 1] - base) // channels
        n = _starts(m, k, stride)
        if norm:
            for d in dims:
                marked[d] = _prepare(
                    values[base + d * m : base + (d + 1) * m],
                    k,
                    stride,
                    centred[d],
                    scales[d],
                    marks[d],
                    sums,
                    squares,
                )
        at[:] = 0
        _set_sum(
            values,
            base,
            m,
            dims,
            t,
            stride,
            norm,
            centred,
            scales,
            marks,
            marked,
            at,
            0,
            n,
            out,
            total,
        )
        cutoffs[slot] = _upper_cutoff(total[:n], fractions[i])
        keys[i] = 2 * stride + int(norm)
    order = np.argsort(keys, kind="mergesort")
    start, stamp = 0, 0
    while start < size:
        stop = start + 1
        while stop < size and keys[order[stop]] == keys[order[start]]:
            stop += 1
        stride, norm = strides[ids[order[start]]], flags[ids[order[start]]]
        for r in range(len(rows)):
            base = offsets[rows[r]]
            m = (offsets[rows[r] + 1] - base) // channels
            for g in range(start, stop):
                i = order[g]
                slot = ids[i]
                dims = channel_sets[slot, : set_sizes[slot]]
                if norm:
                    for d in dims:
                        if ready[d] != stamp:
                            ready[d] = stamp
                            marked[d] = _prepare(
                                values[base + d * m : base + (d + 1) * m],
                                k,
                                stride,
                                centred[d],
                                scales[d],
                                marks[d],
                                sums,
                                squares,
                            )
                maxima[i, r], ppv[i, r] = _fast_set_pool(
                    values,
                    base,
                    m,
                    dims,
                    templates[i, : k * len(dims)],
                    stride,
                    norm,
                    centred,
                    scales,
                    marks,
                    marked,
                    cutoffs[slot],
                    at,
                    out,
                    total,
                )
            stamp += 1
        start = stop
    _rank(
        maxima,
        ppv,
        candidates,
        ids,
        y,
        counts,
        klog,
        scores,
        cache,
        both,
        proportions,
        ppv_wins,
        measure,
        exclude_source,
        rows,
        variable,
        target,
    )


@njit(cache=True, nogil=True)
def _fast_set_predict(
    values,
    offsets,
    channels,
    set_bounds,
    set_channels,
    templates,
    bounds,
    strides,
    flags,
    cutoffs,
):
    """_predict for templates of one length on one or more channels."""
    width = len(set_bounds) - 1
    k = (bounds[1] - bounds[0]) // (set_bounds[1] - set_bounds[0])
    longest = np.max(np.diff(offsets)) // channels
    buffer, total = np.empty(longest), np.empty(longest)
    sums, squares = np.empty(longest), np.empty(longest)
    centred, scales = np.empty((channels, longest)), np.empty((channels, longest))
    marks = np.empty((channels, longest), dtype=np.int64)
    marked = np.zeros(channels, dtype=np.int64)
    at = np.zeros(np.max(np.diff(set_bounds)), dtype=np.int64)
    ready = np.full(channels, -1, dtype=np.int64)
    out = np.empty((len(offsets) - 1, 2 * width))
    order = np.argsort(2 * strides[:width] + flags[:width], kind="mergesort")
    stamp = 0
    for r in range(len(out)):
        base = offsets[r]
        m = (offsets[r + 1] - base) // channels
        last = -1
        for j in order:
            stride, norm = strides[j], flags[j]
            if stride != last:
                last = stride
                stamp += 1
            dims = set_channels[set_bounds[j] : set_bounds[j + 1]]
            if norm:
                for d in dims:
                    if ready[d] != stamp:
                        ready[d] = stamp
                        marked[d] = _prepare(
                            values[base + d * m : base + (d + 1) * m],
                            k,
                            stride,
                            centred[d],
                            scales[d],
                            marks[d],
                            sums,
                            squares,
                        )
            out[r, j], out[r, width + j] = _fast_set_pool(
                values,
                base,
                m,
                dims,
                templates[bounds[j] : bounds[j + 1]],
                stride,
                norm,
                centred,
                scales,
                marks,
                marked,
                cutoffs[j],
                at,
                buffer,
                total,
            )
    return out


def _features(
    values,
    offsets,
    channels,
    set_bounds,
    set_channels,
    templates,
    bounds,
    strides,
    flags,
    corrected,
    cutoffs,
    energy_raw=False,
    group_lengths=False,
    kernel=None,
    n_jobs=1,
):
    """MAX and PPV columns, from the fast kernel where it applies.

    The fast kernel takes one length at a time. ``group_lengths`` runs it once for
    each length, where otherwise mixed lengths go to the reference kernel. ``kernel``
    is a TorchKernel that takes the fast kernel's place. The fast kernel shares the
    cases between ``n_jobs`` threads.
    """
    counts = np.diff(set_bounds)
    lengths = np.unique(np.diff(bounds) // counts)
    one_length = len(lengths) == 1
    if group_lengths and len(lengths) > 1 and not corrected and not energy_raw:
        width = len(counts)
        out = np.empty((len(offsets) - 1, 2 * width))
        sizes = np.diff(bounds)
        for length in lengths:
            pick = np.flatnonzero(sizes // counts == length)
            part = _features(
                values,
                offsets,
                channels,
                np.concatenate(([0], np.cumsum(counts[pick]))),
                np.concatenate(
                    [set_channels[set_bounds[j] : set_bounds[j + 1]] for j in pick]
                ),
                np.concatenate([templates[bounds[j] : bounds[j + 1]] for j in pick]),
                np.concatenate(([0], np.cumsum(sizes[pick]))),
                strides[pick],
                flags[pick],
                corrected,
                cutoffs[pick],
                kernel=kernel,
                n_jobs=n_jobs,
            )
            out[:, pick] = part[:, : len(pick)]
            out[:, width + pick] = part[:, len(pick) :]
        return out
    if one_length and not corrected and not energy_raw:
        rest = templates, bounds, strides, flags, cutoffs
        if kernel is not None:
            return kernel.predict(
                values, offsets, channels, set_bounds, set_channels, *rest
            )
        if np.any(counts > 1):
            function, rest = _fast_set_predict, (set_bounds, set_channels, *rest)
        else:
            dims = set_channels[set_bounds[0] : set_bounds[-1]]
            function, rest = _fast_predict, (dims, *rest)

        def part(cases):
            return function(values, offsets[cases[0] : cases[-1] + 2], channels, *rest)

        blocks = run(part, split(np.arange(len(offsets) - 1), n_jobs), n_jobs)
        return blocks[0] if len(blocks) == 1 else np.concatenate(blocks)
    if kernel is not None:
        raise ValueError("The torch kernel needs plain dot products of one length")
    return _predict(
        values,
        offsets,
        channels,
        set_bounds,
        set_channels,
        templates,
        bounds,
        strides,
        flags,
        corrected,
        cutoffs,
        energy_raw,
    )


def _calibration(y, draws, seed, source=None):
    """Pair by draw ID even if a change to ranking reorders the survivors."""
    rng = np.random.default_rng([seed, 3])
    if source is None:
        source = np.arange(draws) % len(y)
    refs = source.copy()
    for label in np.unique(y):
        group = np.flatnonzero(y == label)
        if len(group) > 1:
            ids = np.flatnonzero(y[source] == label)
            # A uniform, nonzero cyclic shift samples any other class member.
            pos = np.searchsorted(group, source[ids])
            refs[ids] = group[
                (pos + rng.integers(1, len(group), len(ids))) % len(group)
            ]
    return refs, rng.random(draws)


def credit_stats(credit, source, n_classes):
    """Summarise which class each retained feature was credited to."""
    credit = np.asarray(credit, dtype=np.int64)
    source = np.asarray(source, dtype=np.int64)
    return dict(
        credited_class=credit.tolist(),
        credited_per_class=np.bincount(credit, minlength=n_classes).tolist(),
        source_per_class=np.bincount(source, minlength=n_classes).tolist(),
        credited_elsewhere=int(np.count_nonzero(credit != source)),
    )


class _PoolState:
    """Per-fit storage indexed by the batch transform's reusable slots."""

    # The closed pooling and ranking studies compare arms bit for bit, so they
    # stay on the reference kernel. The class floor transform turns this on.
    fast = False
    # Training cases that score the candidates; None for all of them.
    rows = None
    # A continuous target for every training case, with a measure from
    # TARGET_MEASURES or "random". None to score by class.
    target = None
    # Table of shapelet lengths that the length draw indexes; None for one length.
    lengths = None
    # The features kept and ranked by: "both", or for an ablation "max" or "ppv".
    features = "both"
    # A TorchKernel, or None for the CPU.
    kernel = None
    # Threads that score the candidates.
    n_jobs = 1

    def __init__(self, name, draws, seed):
        self.sampling_study = name in SAMPLING_ARMS
        self.uniform = name == UNIFORM_CASE
        self.response, self.feature, self.ranking = _DESIGNS[name]
        self.rule = CALIB_RULES.get(name, "single")
        self.measure, self.exclude = _RANKING_DESIGNS.get(
            name, ("information_gain", False)
        )
        self.priorities = 1.0 - np.random.default_rng([seed, 4]).random(draws)
        self.distance = self.response == "distance"
        self.corrected = self.response == "corrected"
        self.draws = draws
        self.seed = seed

    def allocate(self, capacity, cache_rows, y):
        # Stream 5 leaves channel, position, dilation and normalisation paired.
        # The PPV reference must follow the actual draw, including singletons.
        self.sources = (
            np.random.default_rng([self.seed, 5]).integers(len(y), size=self.draws)
            if self.uniform
            else None
        )
        self.refs, self.u = _calibration(y, self.draws, self.seed, self.sources)
        self.ids = np.empty(capacity, dtype=np.int64)
        self.cutoffs = np.empty(capacity)
        self.wins = np.zeros(capacity, dtype=bool)
        self.n_wins = 0
        # Credited class per slot for best-class F. Other measures use the source.
        self.credit = (
            np.zeros(capacity, dtype=np.int64)
            if self.measure == "best_class_f"
            else None
        )
        self.calibration = hashlib.sha256(self.refs)
        self.calibration.update(self.u)
        self.thresholds = hashlib.sha256()
        self.norm_thresholds = hashlib.sha256()
        if not self.distance:
            self.ppv = np.empty((cache_rows, len(y)))

    def record(self, first, slots, flags):
        self.ids[slots] = np.arange(first, first + len(slots))
        self.calibration.update(flags[slots])

    def score(
        self,
        values,
        offsets,
        channels,
        candidates,
        channel_sets,
        set_sizes,
        slots,
        y,
        counts,
        klog,
        scores,
        cache,
        strides,
        flags,
    ):
        indices = self.ids[slots]
        continuous = self.target is not None
        measures = TARGET_MEASURES if continuous else QUALITY_MEASURES
        measure = measures.get(self.measure, -1)
        # On the fast kernel random order still scores by Binary F, only to refuse
        # candidates that separate nothing, as every other measure does.
        shuffle = self.fast and self.measure == "random"
        if shuffle:
            measure = measures["squared_correlation" if continuous else "binary_f"]
        lengths = candidates[slots, 1]
        if (
            self.fast
            and not self.corrected
            and self.rule == "single"
            and measure not in (-1, _BEST_CLASS_F)
            and (self.lengths is not None or np.all(lengths == lengths[0]))
        ):
            rows = self.rows
            if rows is None:
                rows = np.arange(len(y))
            else:
                if len(cache):
                    raise ValueError("Features are not cached when scoring a sample")
                counts = np.bincount(y[rows], minlength=len(counts)).astype(
                    counts.dtype
                )
            # A set width of one keeps the single-channel kernel.
            multi = channel_sets.shape[1] > 1
            both = int(self.ranking in ("best_ig", "best_score"))
            if self.features != "both":
                both = {"max": 0, "ppv": 2}[self.features]
            target = (
                scoring_target(self.target[rows], self.measure) if continuous else None
            )
            if continuous and self.kernel is not None:
                raise ValueError("The torch kernel does not score a continuous target")
            # The kernels take one length at a time.
            for length in np.unique(lengths):
                group = np.flatnonzero(lengths == length)
                if self.kernel is not None:
                    self._score_on_device(
                        values,
                        offsets,
                        channels,
                        candidates,
                        channel_sets,
                        set_sizes,
                        slots[group],
                        y,
                        counts,
                        klog,
                        scores,
                        cache,
                        strides,
                        flags,
                        both,
                        measure,
                        rows,
                    )
                    continue
                if self.n_jobs > 1:
                    # Neighbours in this order share window statistics.
                    s = slots[group]
                    keys = strides[s], candidates[s, 3]
                    group = group[np.lexsort((*(keys[::-1] if multi else keys), flags[s]))]

                def part(p):
                    (_fast_set_score if multi else _fast_score)(
                        values,
                        offsets,
                        channels,
                        candidates,
                        *((channel_sets, set_sizes) if multi else ()),
                        slots[p],
                        y,
                        counts,
                        klog,
                        scores,
                        cache,
                        strides,
                        flags,
                        self.refs[indices[p]],
                        self.u[indices[p]],
                        both,
                        self.cutoffs,
                        self.ppv,
                        self.wins,
                        measure,
                        self.exclude,
                        rows,
                        getattr(self, "variable", None),
                        target,
                    )

                run(part, split(group, self.n_jobs), self.n_jobs)
            if shuffle:
                scores[slots] = np.where(scores[slots] > 0, self.priorities[indices], 0)
            self._digest(slots, flags)
            return
        if continuous:
            raise ValueError("Only the fast kernel scores a continuous target")
        if self.kernel is not None:
            raise ValueError("The torch kernel needs the fast kernel's settings")
        if shuffle:
            measure = -1
        if self.features != "both":
            raise ValueError("Only the fast kernel ranks by one feature")
        if self.rows is not None:
            raise ValueError("Only the fast kernel scores a sample of the cases")
        _score(
            values,
            offsets,
            channels,
            candidates,
            channel_sets,
            set_sizes,
            slots,
            y,
            counts,
            klog,
            scores,
            cache,
            strides,
            flags,
            self.refs[indices],
            self.u[indices],
            self.corrected,
            self.ranking in ("best_ig", "best_score"),
            self.cutoffs,
            self.ppv,
            self.wins,
            self.rule == "global",
            self.rule == "energy",
            measure,
            self.exclude,
            self.priorities[indices],
            getattr(self, "variable", None),
            self.credit,
        )
        self._digest(slots, flags)

    def _score_on_device(
        self,
        values,
        offsets,
        channels,
        candidates,
        channel_sets,
        set_sizes,
        slots,
        y,
        counts,
        klog,
        scores,
        cache,
        strides,
        flags,
        both,
        measure,
        rows,
    ):
        """The fast kernels' scoring, with the responses pooled by the torch kernel."""
        indices = self.ids[slots]
        maxima, ppv, self.cutoffs[slots] = self.kernel.features(
            values,
            offsets,
            channels,
            candidates[slots],
            channel_sets[slots],
            set_sizes[slots],
            strides[slots],
            flags[slots],
            self.refs[indices],
            self.u[indices],
            rows,
        )
        _rank(
            maxima,
            ppv,
            candidates,
            slots,
            y,
            counts,
            klog,
            scores,
            cache,
            both,
            self.ppv,
            self.wins,
            measure,
            self.exclude,
            rows,
            getattr(self, "variable", None),
        )

    def _digest(self, slots, flags):
        self.thresholds.update(self.cutoffs[slots])
        self.norm_thresholds.update(self.cutoffs[slots[flags[slots]]])
        self.n_wins += int(self.wins[slots].sum())

    def finish(self, model, X, columns):
        model.draw_ids_ = self.ids[columns]
        if self.distance:
            scratch = np.empty(model.max_n_timepoints_)
            for j, slot in enumerate(columns):
                draw = self.ids[slot]
                shape = model.shapelets[j]
                ref = X[self.refs[draw]][shape[3]]
                n = _distances(
                    ref, shape[-1], model.dilations_[j], model.normalise_[j], scratch
                )
                low, high = np.percentile(scratch[:n], [5, 10])
                self.cutoffs[slot] = low + self.u[draw] * (high - low)
        elif len(self.ppv):
            self.training_ppv = self.ppv[columns].T
        model.cutoffs_ = self.cutoffs[columns]
        model.ppv_wins_ = self.wins[columns]
        model.pool_stats_ = dict(
            quality_measure=self.measure,
            exclude_source=self.exclude,
            raw_ppv_rule=self.rule,
            norm_cutoffs_sha256=self.norm_thresholds.hexdigest(),
            response=self.response,
            occurrence=self.feature,
            ranking=self.ranking,
            calibration_sha256=self.calibration.hexdigest(),
            candidate_cutoffs_sha256=None
            if self.distance
            else self.thresholds.hexdigest(),
            thresholds_sha256=hashlib.sha256(model.cutoffs_).hexdigest(),
            ppv_wins=self.n_wins,
            ppv_wins_retained=int(model.ppv_wins_.sum()),
        )
        if self.credit is not None:
            model.pool_stats_.update(
                credit_stats(
                    [s[5] for s in model.shapelets],
                    model.source_classes_,
                    model.n_classes_,
                )
            )
        if self.sampling_study:
            source = self.sources if self.uniform else np.arange(self.draws) % len(X)
            model.pool_stats_.update(
                source_sampling="uniform" if self.uniform else "round_robin",
                source_sha256=hashlib.sha256(source.astype("<i8")).hexdigest(),
                source_cases=int(np.unique(source).size),
                retained_cases=len({s[4] for s in model.shapelets}),
                training_cases=len(X),
                max_shapelets=model._max_shapelets,
            )


class PoolingTransform(BatchShapeletTransform):
    """Single-worker pooling study with paired candidate streams."""

    _fast_kernel = False

    def __init__(
        self,
        design,
        points=11,
        n_shapelet_samples=10000,
        max_shapelets=None,
        random_state=0,
        shapelet_channels=1,
        proba_multichannel=0.0,
        channel_count="fixed",
    ):
        self.design = design
        self.points = points
        if design in SAMPLING_ARMS and max_shapelets is None:
            max_shapelets = 1000
        super().__init__(
            n_shapelet_samples=n_shapelet_samples,
            max_shapelets=max_shapelets,
            min_shapelet_length=points,
            max_shapelet_length=points,
            remove_self_similar=False,
            use_dilation=True,
            proba_normalisation=0.8,
            random_state=random_state,
            shapelet_channels=shapelet_channels,
            proba_multichannel=proba_multichannel,
            channel_count=channel_count,
        )

    def _set_fit_attributes(self, X, y):
        y = super()._set_fit_attributes(X, y)
        if self._max_shapelet_length > self._min_shapelet_length:
            # Fixed-length pooling clips both bounds when the shortest training
            # series is shorter than points, keeping one length that fits all.
            self._max_shapelet_length = self._min_shapelet_length
        return y

    def _torch_kernel(self):
        """The device kernel, or None for the CPU."""
        return None

    def _fit_shapelets(self, X, y, cache_distance_vectors):
        state = _PoolState(self.design, self.n_shapelet_samples, self.random_state)
        first = super()._fit_shapelets(X, y, cache_distance_vectors, pool=state)
        if cache_distance_vectors:
            if state.distance:
                return augment(
                    self, X, first, self.cutoffs_, ppv=state.feature == "ppv"
                )
            return np.column_stack((first, state.training_ppv))
        return None

    def _transform(self, X, y=None, n_jobs=None):
        n_jobs = self._n_jobs if n_jobs is None else n_jobs
        response, feature, _ = _DESIGNS[self.design]
        if response == "distance":
            return augment(
                self, X, super()._transform(X), self.cutoffs_, ppv=feature == "ppv"
            )
        values, offsets = self._pack_collection(X)
        # Set by the class floor transform when it draws several lengths.
        lengths = getattr(self, "lengths", None) is not None
        grouped = {"group_lengths": True} if self._fast_kernel and lengths else {}
        predict = _features if self._fast_kernel else _predict
        if self._torch_kernel() is not None:
            grouped["kernel"] = self._torch_kernel()
        elif self._fast_kernel and n_jobs > 1:
            grouped["n_jobs"] = n_jobs
        return predict(
            values,
            offsets,
            self.n_channels_,
            self._transform_set_bounds,
            self._transform_set_channels,
            self._transform_values,
            self._transform_offsets,
            self.dilations_,
            self.normalise_,
            response == "corrected",
            self.cutoffs_,
            CALIB_RULES.get(self.design) == "energy",
            **grouped,
        )
