"""Batched shapelet discovery and transformation."""

__all__ = ["BatchShapeletTransform"]

from contextlib import contextmanager
from time import perf_counter

import numpy as np
from aeon.utils._parallel import _NUMBA_PARALLEL_LOCK
from numba import config, get_num_threads, njit, prange, set_num_threads
from sklearn.utils import check_random_state

from ._fixed_shapelet_transform import (
    FixedRandomShapeletTransform,
    _normalise_shapelet,
    _online_shapelet_distance,
)
from ._shapelet_quality import QUALITY_MEASURES, _shapelet_quality

_RANDOM = -1


class BatchShapeletTransform(FixedRandomShapeletTransform):
    """Random shapelet transform with compiled batch scoring and selection.

    Draw single-channel subsequences from successive training cases and rank
    them by how well their minimum local z-normalised squared distances separate
    the classes. Each batch competes with previous survivors in descending score
    order, favouring earlier candidates on ties. Only positive scores survive.

    Parameters
    ----------
    n_shapelet_samples : int, default=10000
        Number of candidates to evaluate outside a time contract.
    max_shapelets : int or None, default=None
        Budget shared equally between source classes, with at least one slot
        per class. None uses the smaller of ten times the case count and 1000.
    min_shapelet_length : int, default=3
        Minimum length, clipped to the shortest training series.
    max_shapelet_length : int or None, default=None
        Inclusive maximum length, limited by the source series length.
    remove_self_similar : bool, default=True
        Discard overlapping candidates from the same source case and channel.
    batch_size : int, default=100
        Candidates evaluated before each selection. Can affect the survivors.
    quality_measure : str, default="information_gain"
        "information_gain" scores legal distance thresholds. "auc" uses
        absolute rank separation, abs(2 * AUC - 1). Both compare the source
        class with the rest. "f_statistic" uses one-way ANOVA across all
        classes and "binary_f" compares the source class with the rest.
        F scores are zero without residual degrees of freedom and infinite
        for perfect separation with no within-group variation.
        "random" assigns independent random priorities under the same class
        quotas and overlap rules. Only the finalists need distance vectors.
    exclude_source : bool, default=False
        Leave the source case out of supervised scoring only. Retain its
        actual training distance. Singleton source classes cannot be scored.
    time_limit_in_minutes : float, default=0
        Positive values replace the sample budget with a time contract checked
        between batches. The first batch may include compilation time.
    contract_max_n_shapelet_samples : int or float, default=np.inf
        Maximum draws under a time contract.
    n_jobs : int, default=1
        Number of Numba threads. Use -1 for all available threads.
    random_state : int, RandomState instance or None, default=None
        Seed or generator for sampling.
    verbose : int, default=0
        Set to one to report completion or two for per-batch progress.

    Attributes
    ----------
    shapelets : list of tuple
        Retained (quality, length, position, channel, case, class, -1, values)
        records in output column order. Class indices refer to classes_.
    classes_ : np.ndarray
        Training labels in encoded order.
    n_shapelet_samples_ : int
        Number of candidates evaluated.

    Notes
    -----
    Batches use Numba threads and greedy, score-ordered selection. The random
    stream and selected shapelets can differ from the fixed transform.
    For a query shorter than a shapelet, match the normalised query against
    windows of the shapelet.

    See Also
    --------
    FixedRandomShapeletTransform
    """

    def __init__(
        self,
        n_shapelet_samples: int = 10000,
        max_shapelets: int | None = None,
        min_shapelet_length: int = 3,
        max_shapelet_length: int | None = None,
        remove_self_similar: bool = True,
        batch_size: int = 100,
        quality_measure: str = "information_gain",
        time_limit_in_minutes: float = 0.0,
        contract_max_n_shapelet_samples: float = np.inf,
        n_jobs: int = 1,
        random_state=None,
        verbose: int = 0,
        exclude_source: bool = False,
    ):
        self.exclude_source = exclude_source
        self.quality_measure = quality_measure
        super().__init__(
            n_shapelet_samples=n_shapelet_samples,
            max_shapelets=max_shapelets,
            min_shapelet_length=min_shapelet_length,
            max_shapelet_length=max_shapelet_length,
            remove_self_similar=remove_self_similar,
            batch_size=batch_size,
            time_limit_in_minutes=time_limit_in_minutes,
            contract_max_n_shapelet_samples=contract_max_n_shapelet_samples,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=verbose,
        )

    def _fit_shapelets(self, X, y, cache_distance_vectors):
        random = self.quality_measure == "random"
        if not random and self.quality_measure not in QUALITY_MEASURES:
            raise ValueError(
                f"quality_measure must be one of {(*QUALITY_MEASURES, 'random')}"
            )
        if random and self.exclude_source:
            raise ValueError("exclude_source applies only to supervised scores")
        y = self._set_fit_attributes(X, y)
        values, offsets = self._pack_collection(X)
        rng = check_random_state(self.random_state)
        measure = _RANDOM if random else QUALITY_MEASURES[self.quality_measure]
        # Do not consume any of the three draws that define each candidate.
        if random:
            state = rng.get_state()
            priority_rng = np.random.default_rng(np.append(state[1], state[2]))
        contracted = self.time_limit_in_minutes > 0
        limit = (
            self.contract_max_n_shapelet_samples
            if contracted
            else self.n_shapelet_samples
        )
        if limit != np.inf:
            limit = int(limit)
        per_class = self._max_shapelets // self.n_classes_
        capacity = min(limit, per_class * self.n_classes_ + self.batch_size)

        # Slots identify rows permanently. Selection reorders only slot IDs, so
        # retained training vectors need neither copying nor renumbering.
        slots = np.arange(capacity, dtype=np.int64)
        candidates = np.empty((capacity, 4), dtype=np.int64)
        scores = np.empty(capacity)
        cache_rows = capacity if cache_distance_vectors and not random else 0
        cache = np.empty((cache_rows, len(y)))
        kept = 0
        self.n_shapelet_samples_ = 0
        with _numba_threads(self._n_jobs):
            start = perf_counter()
            while self.n_shapelet_samples_ < limit:
                size = min(self.batch_size, limit - self.n_shapelet_samples_)
                # The random stream is independent of thread scheduling and
                # batch boundaries. No worker shares mutable RNG state.
                draws = rng.random_sample((size, 3))
                if random:
                    draws = np.column_stack((draws, 1.0 - priority_rng.random(size)))
                kept = _evaluate_batch(
                    values,
                    offsets,
                    self.n_channels_,
                    y,
                    self._class_counts,
                    self._klog,
                    measure,
                    draws,
                    self.n_shapelet_samples_,
                    self._min_shapelet_length,
                    self._max_shapelet_length,
                    candidates,
                    scores,
                    cache,
                    slots,
                    kept,
                    per_class,
                    self.remove_self_similar,
                    self.exclude_source,
                )
                self.n_shapelet_samples_ += size
                if self.verbose >= 2:
                    self._log(f"Evaluated {self.n_shapelet_samples_}, kept {kept}")
                if (
                    contracted
                    and perf_counter() - start >= 60 * self.time_limit_in_minutes
                ):
                    break

        # Extract the survivors from the same packed float64 data used in fit.
        selected = slots[:kept]
        templates = _finalise(values, offsets, self.n_channels_, candidates, selected)
        self.shapelets = []
        self._sorted_indices = []
        columns = []
        seen = set()
        for slot, (template, order) in zip(selected, templates):
            case, length, position, channel = map(int, candidates[slot])
            key = (channel, template.tobytes())
            if key in seen:
                continue
            seen.add(key)
            self.shapelets.append(
                (
                    scores[slot],
                    length,
                    position,
                    channel,
                    case,
                    int(y[case]),
                    -1,
                    template,
                )
            )
            self._sorted_indices.append(order)
            columns.append(slot)
        self._build_transform_inputs()
        if self.verbose:
            self._log(
                f"Finished fit: extracted={self.n_shapelet_samples_}, "
                f"retained={len(self.shapelets)}"
            )
        if cache_distance_vectors:
            if random:
                return self._transform(X)
            return cache[columns].T
        return None

    def _transform(self, X, y=None):
        if not self.shapelets:
            return np.empty((len(X), 0))
        values, offsets = self._pack_collection(X)
        with _numba_threads(self._n_jobs):
            return _transform_collection(
                values,
                offsets,
                self.n_channels_,
                self._transform_positions,
                self._transform_channels,
                self._transform_values,
                self._transform_sorted_indices,
                self._transform_offsets,
            )


@contextmanager
def _numba_threads(n_jobs):
    # Concurrent parallel launches can abort the workqueue threading layer.
    with _NUMBA_PARALLEL_LOCK:
        previous = get_num_threads()
        try:
            set_num_threads(min(n_jobs, config.NUMBA_NUM_THREADS))
            yield
        finally:
            set_num_threads(previous)


@njit(cache=True)
def _channel(values, offsets, n_channels, case, channel):
    length = (offsets[case + 1] - offsets[case]) // n_channels
    start = offsets[case] + channel * length
    return values[start : start + length]


@njit(cache=True)
def _template(series, position, length):
    template = _normalise_shapelet(series[position : position + length])
    order = np.argsort(-np.abs(template), kind="mergesort").astype(np.int32)
    return template, order


@njit(cache=True)
def _finalise(values, offsets, n_channels, candidates, selected):
    templates = []
    for slot in selected:
        case, length, position, channel = candidates[slot]
        series = _channel(values, offsets, n_channels, case, channel)
        templates.append(_template(series, position, length))
    return templates


@njit(cache=True, parallel=True, nogil=True)
def _evaluate_batch(
    values,
    offsets,
    n_channels,
    y,
    counts,
    klog,
    measure,
    draws,
    first,
    min_length,
    max_length,
    candidates,
    scores,
    cache,
    slots,
    kept,
    per_class,
    remove_self_similar,
    exclude_source,
):
    """Score independent candidates, then reduce them in stable priority order."""
    for i in prange(len(draws)):
        slot = slots[kept + i]
        case = (first + i) % len(y)
        channel = int(draws[i, 0] * n_channels)
        source = _channel(values, offsets, n_channels, case, channel)
        upper = min(len(source), max_length)
        length = min_length + int(draws[i, 1] * (upper - min_length + 1))
        position = int(draws[i, 2] * (len(source) - length + 1))
        candidates[slot, 0] = case
        candidates[slot, 1] = length
        candidates[slot, 2] = position
        candidates[slot, 3] = channel

        if measure == _RANDOM:
            scores[slot] = draws[i, 3]
            continue
        template, order = _template(source, position, length)
        distances = cache[slot] if len(cache) else np.empty(len(y))
        for j in range(len(y)):
            series = _channel(values, offsets, n_channels, j, channel)
            distances[j] = _online_shapelet_distance(
                series, template, order, position, length
            )
        scores[slot] = _shapelet_quality(
            distances, y, y[case], counts, klog, measure, case if exclude_source else -1
        )

    return _select(
        candidates,
        scores,
        slots,
        kept + len(draws),
        y,
        len(counts),
        per_class,
        remove_self_similar,
    )


@njit(cache=True)
def _select(candidates, scores, slots, size, y, n_classes, per_class, remove_overlap):
    """Partition active slots into ordered survivors and reusable storage."""
    active = slots[:size].copy()
    ranking = np.argsort(-scores[active], kind="mergesort")
    # Link accepted windows by source case to avoid scanning unrelated cases.
    heads = np.full(len(y), -1, dtype=np.int64)
    previous = np.empty(len(slots), dtype=np.int64)
    used = np.zeros(n_classes, dtype=np.int64)
    kept = 0
    free = size
    for index in ranking:
        slot = active[index]
        case, length, start, channel = candidates[slot]
        label = y[case]
        accept = scores[slot] > 0 and used[label] < per_class
        if accept and remove_overlap:
            other = heads[case]
            while other >= 0:
                _, width, pos, dim = candidates[other]
                if dim == channel and start < pos + width and pos < start + length:
                    accept = False
                    break
                other = previous[other]
        if accept:
            previous[slot] = heads[case]
            heads[case] = slot
            used[label] += 1
            slots[kept] = slot
            kept += 1
        else:
            free -= 1
            slots[free] = slot
    return kept


@njit(cache=True, parallel=True, nogil=True)
def _transform_collection(
    values, offsets, n_channels, positions, channels, templates, orders, boundaries
):
    """Write disjoint case-template pairs directly into the final matrix."""
    n_cases = len(offsets) - 1
    width = len(channels)
    output = np.empty((n_cases, width))
    for pair in prange(n_cases * width):
        case = pair // width
        column = pair % width
        series = _channel(values, offsets, n_channels, case, channels[column])
        lo = boundaries[column]
        hi = boundaries[column + 1]
        output[case, column] = _online_shapelet_distance(
            series, templates[lo:hi], orders[lo:hi], positions[column], hi - lo
        )
    return output
