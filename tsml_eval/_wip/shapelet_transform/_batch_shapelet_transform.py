"""Batched shapelet discovery and transformation."""

__all__ = ["BatchShapeletTransform"]

import hashlib
from contextlib import contextmanager
from numbers import Integral, Real
from time import perf_counter

import numpy as np
from aeon.utils._parallel import _NUMBA_PARALLEL_LOCK
from numba import config, get_num_threads, njit, prange, set_num_threads
from sklearn.utils import check_random_state

from ._fixed_shapelet_transform import (
    FixedRandomShapeletTransform,
    _normalise_shapelet,
)
from ._shapelet_distance import _batch_distances, _channel, _distance_row
from ._shapelet_quality import QUALITY_MEASURES, _shapelet_quality

_RANDOM = -1


class BatchShapeletTransform(FixedRandomShapeletTransform):
    """Random shapelet transform with compiled batch scoring and selection.

    Draw single-channel subsequences from successive training cases and rank
    them by how well their minimum mean squared distances separate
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
    execution_batch_size : int or None, default=None
        Maximum templates per distance call. None fuses matching and scoring
        on CPU during training and transforms all retained templates at once.
        A positive integer separates matching from scoring and bounds temporary
        storage. Training blocks end at each logical batch boundary. With fixed
        draws this changes neither selection nor output order.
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
    use_dilation : bool, default=False
        Draw a log-uniform stride conditional on the sampled point count.
        Overlap uses the entire span. Every possible start is searched.
        Queries must be at least as long as the longest dilated span.
    proba_normalisation : float or "best_ig", default=1.0
        Probability of locally z-normalising a template and its matching
        windows. "best_ig" scores both versions on the same training cases
        and enters only the higher IG version into selection. Ties favour
        normalisation. The sample budget counts distinct draws, not scores.
    shapelet_channels : int, default=1
        Channels in a multi-channel shapelet. A multi-channel candidate keeps
        its uniformly drawn anchor channel and adds ``shapelet_channels - 1``
        others, drawn without replacement from the anchor's channel block
        (all channels unless a subclass sets ``_channel_block``). Fewer are
        used when the block is smaller. All channels share the start, length,
        dilation and normalisation flag; each is z-normalised separately and
        the response at a start is the sum of the per-channel responses.
        Supported only by the dot-product pooling designs.
    proba_multichannel : float, default=0.0
        Probability that a candidate is multi-channel. The draws come from a
        separate stream, so single-channel candidates are unchanged.
    channel_count : {"fixed", "uniform"}, default="fixed"
        "fixed" gives every multi-channel candidate ``shapelet_channels``
        channels (fewer if the block is smaller). "uniform" draws each
        candidate's channel count uniformly from 1 to that number, so some
        candidates stay single-channel; it requires
        ``proba_multichannel=1.0``. The count comes from the same draw that
        otherwise decides whether a candidate is multi-channel, so no stream
        changes.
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
        For a multi-channel shapelet, channel is the anchor channel and values
        holds one template per channel of ``shapelet_channels_``, channel-major
        (``values.reshape(n_channels, length)``).
    shapelet_channels_ : list of tuple of int
        The channels of each retained shapelet in ascending order, aligned
        with ``shapelets``. Single-channel shapelets have one entry.
    classes_ : np.ndarray
        Training labels in encoded order.
    n_shapelet_samples_ : int
        Number of candidates evaluated.
    dilations_ : np.ndarray
        Stride of each retained template in output order.
    normalise_ : np.ndarray
        Boolean normalisation flags in output order.
    n_raw_candidates_ : int
        Candidates assigned raw matching before selection, including raw
        wins with "best_ig".
    n_normalisation_ties_ : int
        Exact score ties with "best_ig", otherwise zero.
    proposal_sha256_ : str
        Digest of candidate coordinates and strides in draw order.
    n_dilated_candidates_ : int
        Number of proposals with stride greater than one before selection.

    Notes
    -----
    Batches use Numba threads and greedy, score-ordered selection. The random
    stream and selected shapelets can differ from the fixed transform.
    For a query shorter than a shapelet, match the query against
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
        execution_batch_size: int | None = None,
        use_dilation: bool = False,
        proba_normalisation: float | str = 1.0,
        shapelet_channels: int = 1,
        proba_multichannel: float = 0.0,
        channel_count: str = "fixed",
    ):
        self.channel_count = channel_count
        self.shapelet_channels = shapelet_channels
        self.proba_multichannel = proba_multichannel
        self.proba_normalisation = proba_normalisation
        self.use_dilation = use_dilation
        self.execution_batch_size = execution_batch_size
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

    def _check_parameters(self):
        super()._check_parameters()
        p = self.proba_normalisation
        if isinstance(p, str) and p == "best_ig":
            if self.quality_measure != "information_gain":
                raise ValueError("best_ig requires quality_measure='information_gain'")
        elif isinstance(p, bool) or not isinstance(p, Real) or not 0 <= p <= 1:
            raise ValueError("proba_normalisation must be between 0 and 1 or 'best_ig'")
        size = self.execution_batch_size
        if size is not None and (
            isinstance(size, bool) or not isinstance(size, Integral) or size < 1
        ):
            raise ValueError("execution_batch_size must be a positive integer or None")
        c = self.shapelet_channels
        if isinstance(c, bool) or not isinstance(c, Integral) or c < 1:
            raise ValueError("shapelet_channels must be a positive integer")
        p = self.proba_multichannel
        if isinstance(p, bool) or not isinstance(p, Real) or not 0 <= p <= 1:
            raise ValueError("proba_multichannel must be between 0 and 1")
        if self.channel_count not in ("fixed", "uniform"):
            raise ValueError("channel_count must be 'fixed' or 'uniform'")
        if self.channel_count == "uniform" and self.proba_multichannel != 1:
            raise ValueError("channel_count='uniform' requires proba_multichannel=1")

    def _multichannel(self):
        """Whether any candidate can span more than one channel."""
        return self.shapelet_channels > 1 and self.proba_multichannel > 0

    def _fit_shapelets(self, X, y, cache_distance_vectors, *, pool=None):
        random = self.quality_measure == "random"
        if not random and self.quality_measure not in QUALITY_MEASURES:
            raise ValueError(
                f"quality_measure must be one of {(*QUALITY_MEASURES, 'random')}"
            )
        if random and self.exclude_source:
            raise ValueError("exclude_source applies only to supervised scores")
        y = self._set_fit_attributes(X, y)
        multi = self._multichannel()
        blocks = getattr(self, "_channel_blocks", None)
        if blocks is not None:
            if sum(blocks) != self.n_channels_:
                raise ValueError("Channel blocks must sum to the number of channels")
            if multi and len(set(blocks)) > 1:
                raise ValueError(
                    "Multi-channel shapelets do not support unequal channel blocks"
                )
            block = blocks[0] if len(set(blocks)) == 1 else self.n_channels_
        else:
            block = getattr(self, "_channel_block", None) or self.n_channels_
            if self.n_channels_ % block:
                raise ValueError("The channel block must divide the number of channels")
        if multi and (pool is None or pool.distance or pool.rule != "single"):
            raise ValueError(
                "Multi-channel shapelets need a dot-product pooling design with "
                "the single-reference PPV rule"
            )
        if multi and self.remove_self_similar:
            raise ValueError("Multi-channel shapelets do not support overlap removal")
        # Channels per multi-channel candidate. A block of one leaves every
        # candidate single-channel, so the draws are skipped.
        set_width = min(self.shapelet_channels, block) if multi else 1
        multi = set_width > 1
        # Subclasses that draw more candidates after the batches reuse these.
        self._set_width, self._set_block = set_width, block
        values, offsets = self._pack_collection(X)
        rng = check_random_state(self.random_state)
        shortest = min(case.shape[1] for case in X)
        adaptive = self.proba_normalisation == "best_ig"
        mixed = not adaptive and self.proba_normalisation < 1
        if self.use_dilation or mixed or multi:
            # A separate stream preserves the exact source, channel, point
            # count and relative start draws of the contiguous baseline.
            if isinstance(self.random_state, Integral):
                entropy = [int(self.random_state)]
            else:
                state = rng.get_state()
                entropy = [*state[1], state[2]]
            stride_rng = np.random.default_rng([*entropy, 1])
            norm_rng = np.random.default_rng([*entropy, 2])
            channel_rng = np.random.default_rng([*entropy, 8])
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
        # A subclass may set a stopper (_stopping.py). It reads the retained
        # slots' training features, so they are cached even in a plain fit.
        stopper = getattr(self, "_stopper", None)
        if stopper is not None and (random or limit == np.inf):
            raise ValueError("Stopping needs a supervised score and a draw limit")
        cache_distance_vectors_ = cache_distance_vectors or stopper is not None

        # Slots identify rows permanently. Selection reorders only slot IDs, so
        # retained training vectors need neither copying nor renumbering.
        slots = np.arange(capacity, dtype=np.int64)
        candidates = np.empty((capacity, 4), dtype=np.int64)
        # Ascending channels of each slot's candidate, the first set_sizes used.
        channel_sets = np.empty((capacity, set_width), dtype=np.int64)
        set_sizes = np.ones(capacity, dtype=np.int64)
        strides = np.ones(capacity, dtype=np.int64)
        normalise = np.ones(capacity, dtype=np.bool_)
        ties = np.zeros(capacity, dtype=np.bool_) if adaptive else None
        proposals = hashlib.sha256()
        self.n_normalisation_ties_ = 0
        self.n_raw_candidates_ = 0
        self.n_dilated_candidates_ = 0
        self.n_multichannel_candidates_ = 0
        scores = np.empty(capacity)
        cache_rows = capacity if cache_distance_vectors_ and not random else 0
        cache = np.empty((cache_rows, len(y)))
        if pool is not None:
            pool.allocate(capacity, cache_rows, y)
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
                if self.use_dilation:
                    draws = np.column_stack((draws, stride_rng.random(size)))
                new_slots = slots[kept : kept + size].copy()
                if mixed:
                    normalise[new_slots] = (
                        norm_rng.random(size) < self.proba_normalisation
                    )
                elif adaptive:
                    normalise[new_slots] = True  # Reused slots start normalised.
                # Column 0 decides multi-channel, the rest pick the partners.
                channel_draws = (
                    channel_rng.random((size, set_width))
                    if multi
                    else np.zeros((size, 1))
                )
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
                    self.execution_batch_size,
                    strides,
                    shortest,
                    self.use_dilation,
                    pool,
                    channel_sets,
                    set_sizes,
                    channel_draws,
                    self.proba_multichannel if multi else 0.0,
                    multi and self.channel_count == "uniform",
                    block,
                    normalise,
                    ties,
                )
                proposals.update(
                    np.column_stack((candidates[new_slots], strides[new_slots]))
                )
                if multi:
                    # Single-channel fits keep their historical digest. Only
                    # the used part of each set is hashed: columns past a
                    # set's size hold whatever the slot held before.
                    sizes = set_sizes[new_slots]
                    sets = channel_sets[new_slots].copy()
                    sets[np.arange(sets.shape[1]) >= sizes[:, None]] = -1
                    proposals.update(sizes)
                    proposals.update(sets)
                    self.n_multichannel_candidates_ += int(
                        np.count_nonzero(set_sizes[new_slots] > 1)
                    )
                if adaptive:
                    self.n_normalisation_ties_ += int(np.count_nonzero(ties[new_slots]))
                if adaptive or mixed:
                    self.n_raw_candidates_ += int(
                        np.count_nonzero(~normalise[new_slots])
                    )
                if self.use_dilation:
                    self.n_dilated_candidates_ += np.count_nonzero(
                        strides[new_slots] > 1
                    )
                self.n_shapelet_samples_ += size
                if self.verbose >= 2:
                    self._log(f"Evaluated {self.n_shapelet_samples_}, kept {kept}")
                if stopper is not None and stopper.due(self.n_shapelet_samples_):
                    retained = slots[:kept]
                    features = cache[retained].T
                    if pool is not None and not pool.distance:
                        features = np.hstack((features, pool.ppv[retained].T))
                    if stopper.check(self.n_shapelet_samples_, features, y):
                        break
                if (
                    contracted
                    and perf_counter() - start >= 60 * self.time_limit_in_minutes
                ):
                    break

        self.proposal_sha256_ = proposals.hexdigest()
        # Extract the survivors from the same packed float64 data used in fit.
        selected = slots[:kept]
        templates = _finalise(
            values,
            offsets,
            self.n_channels_,
            candidates,
            channel_sets,
            set_sizes,
            selected,
            strides,
            normalise,
        )
        self.shapelets = []
        self.shapelet_channels_ = []
        self._sorted_indices = []
        columns = []
        seen = set()
        credit = None if pool is None else getattr(pool, "credit", None)
        for slot, (template, order) in zip(selected, templates):
            case, length, position, channel = map(int, candidates[slot])
            dims = tuple(int(c) for c in channel_sets[slot, : set_sizes[slot]])
            key = (dims, strides[slot], normalise[slot], template.tobytes())
            if key in seen:
                continue
            seen.add(key)
            self.shapelet_channels_.append(dims)
            self.shapelets.append(
                (
                    scores[slot],
                    length,
                    position,
                    channel,
                    case,
                    int(y[case] if credit is None else credit[slot]),
                    -1,
                    template,
                )
            )
            self._sorted_indices.append(order)
            columns.append(slot)
        self.dilations_ = strides[columns]
        self.normalise_ = normalise[columns]
        self.source_classes_ = np.array(
            [int(y[s[4]]) for s in self.shapelets], dtype=np.int64
        )
        self._build_transform_inputs()
        if pool is not None:
            pool.finish(self, X, columns)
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
        if np.any(np.diff(self._transform_set_bounds) > 1):
            raise ValueError("Distance matching supports single-channel shapelets only")
        values, offsets = self._pack_collection(X)
        width = len(self.shapelets)
        dilated = self.dilations_ > 1
        if np.any(dilated):
            spans = (self._transform_lengths[dilated] - 1) * self.dilations_[
                dilated
            ] + 1
            if min(case.shape[1] for case in X) < spans.max():
                raise ValueError("Query shorter than the dilated shapelet span")
        step = self.execution_batch_size or width
        output = np.empty((len(X), width))
        with _numba_threads(self._n_jobs):
            for start in range(0, width, step):
                stop = min(start + step, width)
                extra = (self.dilations_[start:stop],) if self.use_dilation else ()
                if self.n_raw_candidates_:
                    extra = (self.dilations_[start:stop], self.normalise_[start:stop])
                _batch_distances(
                    values,
                    offsets,
                    self.n_channels_,
                    self._transform_positions[start:stop],
                    self._transform_channels[start:stop],
                    self._transform_values,
                    self._transform_sorted_indices,
                    self._transform_offsets[start : stop + 1],
                    output[:, start:stop],
                    *extra,
                )
        return output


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
def _template(series, position, length, stride=1, normalise=True):
    window = series[position : position + length * stride : stride]
    template = _normalise_shapelet(window) if normalise else window.copy()
    order = np.argsort(-np.abs(template), kind="mergesort").astype(np.int32)
    return template, order


@njit(cache=True)
def _channel_template(
    values, offsets, n_channels, case, dims, position, length, stride, normalise
):
    """Concatenate one template per channel in ``dims``, each normalised alone.

    Tap orders index within each channel's block. A single channel returns
    exactly the ``_template`` arrays.
    """
    if len(dims) == 1:
        return _template(
            _channel(values, offsets, n_channels, case, dims[0]),
            position,
            length,
            stride,
            normalise,
        )
    template = np.empty(len(dims) * length)
    order = np.empty(len(dims) * length, dtype=np.int32)
    for c in range(len(dims)):
        t, o = _template(
            _channel(values, offsets, n_channels, case, dims[c]),
            position,
            length,
            stride,
            normalise,
        )
        template[c * length : (c + 1) * length] = t
        order[c * length : (c + 1) * length] = o
    return template, order


@njit(cache=True)
def _finalise(
    values,
    offsets,
    n_channels,
    candidates,
    channel_sets,
    set_sizes,
    selected,
    strides,
    normalise,
):
    templates = []
    for slot in selected:
        case, length, position, _ = candidates[slot]
        templates.append(
            _channel_template(
                values,
                offsets,
                n_channels,
                case,
                channel_sets[slot, : set_sizes[slot]],
                position,
                length,
                strides[slot],
                normalise[slot],
            )
        )
    return templates


@njit(cache=True)
def _draw_channel_sets(
    candidates,
    ids,
    draws,
    proba,
    width,
    block,
    channel_sets,
    set_sizes,
    uniform_count=False,
):
    """Give each candidate its anchor and, if multi-channel, its partners.

    ``draws[i, 0] < proba`` makes candidate ``i`` multi-channel, with
    ``width - 1`` partners from the anchor's block of ``block`` channels,
    picked without replacement by a partial Fisher-Yates shuffle driven by
    ``draws[i, 1:]``. With ``uniform_count`` the candidate instead has
    ``1 + floor(draws[i, 0] * width)`` channels, uniform on 1 to ``width``.
    Sets are stored in ascending order.
    """
    pool = np.empty(max(block - 1, 1), dtype=np.int64)
    for i, slot in enumerate(ids):
        anchor = candidates[slot, 3]
        channel_sets[slot, 0] = anchor
        set_sizes[slot] = 1
        if uniform_count:
            size = 1 + int(draws[i, 0] * width)
        elif draws[i, 0] < proba:
            size = width
        else:
            size = 1
        if size < 2:
            continue
        first = (anchor // block) * block
        n = 0
        for c in range(first, first + block):
            if c != anchor:
                pool[n] = c
                n += 1
        for j in range(size - 1):
            pick = j + int(draws[i, j + 1] * (n - j))
            pool[j], pool[pick] = pool[pick], pool[j]
            channel_sets[slot, j + 1] = pool[j]
        # Insertion sort keeps the stored order canonical.
        for j in range(1, size):
            value = channel_sets[slot, j]
            k = j - 1
            while k >= 0 and channel_sets[slot, k] > value:
                channel_sets[slot, k + 1] = channel_sets[slot, k]
                k -= 1
            channel_sets[slot, k + 1] = value
        set_sizes[slot] = size


@njit(cache=True)
def _draw_candidates(
    offsets,
    n_channels,
    draws,
    first,
    min_length,
    max_length,
    candidates,
    ids,
    sources=None,
    lengths=None,
):
    """Assign the logical batch its source coordinates before scheduling work.

    ``lengths`` is an optional table that the length draw indexes, in place of the
    uniform range from ``min_length`` to ``max_length``.
    """
    for i, slot in enumerate(ids):
        case = (
            (first + i) % (len(offsets) - 1) if sources is None else sources[first + i]
        )
        channel = int(draws[i, 0] * n_channels)
        size = (offsets[case + 1] - offsets[case]) // n_channels
        upper = min(size, max_length)
        if lengths is None:
            length = min_length + int(draws[i, 1] * (upper - min_length + 1))
        else:
            length = lengths[int(draws[i, 1] * len(lengths))]
        position = int(draws[i, 2] * (size - length + 1))
        candidates[slot, 0] = case
        candidates[slot, 1] = length
        candidates[slot, 2] = position
        candidates[slot, 3] = channel


@njit(cache=True)
def _dilate(offsets, n_channels, shortest, draws, candidates, ids, strides):
    """Use aeon's RDST stride law, preserving STC's length and start quantile."""
    for i, slot in enumerate(ids):
        case, length, _, _ = candidates[slot]
        limit = max(1, (shortest - 1) // (length - 1)) if length > 1 else 1
        stride = int(2.0 ** (draws[i, -1] * np.log2(limit)))
        strides[slot] = stride
        size = (offsets[case + 1] - offsets[case]) // n_channels
        candidates[slot, 2] = int(draws[i, 2] * (size - (length - 1) * stride))


@njit(cache=True, inline="always")
def _store_winner(slot, score, row, scores, cache, normalise, ties, cached):
    """On the second pass replace the first row only for a strict raw win."""
    if ties is not None:
        ties[slot] = score == scores[slot]
        normalise[slot] = score <= scores[slot]
        if normalise[slot]:
            return
    scores[slot] = score
    if len(cache) and not cached:
        cache[slot] = row


@njit(cache=True, parallel=True, nogil=True)
def _score_fused(
    values,
    offsets,
    n_channels,
    candidates,
    ids,
    y,
    counts,
    klog,
    measure,
    exclude_source,
    scores,
    cache,
    strides=None,
    normalise=None,
    ties=None,
):
    """Default CPU path. Consume each distance row on the worker that built it."""
    for i in prange(len(ids)):
        slot = ids[i]
        case, length, position, channel = candidates[slot]
        source = _channel(values, offsets, n_channels, case, channel)
        stride = 1 if strides is None else strides[slot]
        norm = True if normalise is None else normalise[slot]
        template, order = _template(source, position, length, stride, norm)
        cached = len(cache) > 0 and ties is None
        distances = cache[slot] if cached else np.empty(len(y))
        _distance_row(
            values,
            offsets,
            n_channels,
            position,
            channel,
            template,
            order,
            distances,
            stride,
            norm,
        )
        score = _shapelet_quality(
            distances, y, y[case], counts, klog, measure, case if exclude_source else -1
        )
        _store_winner(slot, score, distances, scores, cache, normalise, ties, cached)


@njit(cache=True)
def _prepare_templates(
    values, offsets, n_channels, candidates, ids, strides=None, normalise=None
):
    """Pack an execution batch in the same layout as the fitted dictionary."""
    positions = np.empty(len(ids), dtype=np.int32)
    channels = np.empty(len(ids), dtype=np.int32)
    boundaries = np.zeros(len(ids) + 1, dtype=np.int64)
    for i, slot in enumerate(ids):
        boundaries[i + 1] = boundaries[i] + candidates[slot, 1]
    templates = np.empty(boundaries[-1])
    orders = np.empty(boundaries[-1], dtype=np.int32)
    for i, slot in enumerate(ids):
        case, length, position, channel = candidates[slot]
        positions[i] = position
        channels[i] = channel
        source = _channel(values, offsets, n_channels, case, channel)
        lo = boundaries[i]
        hi = boundaries[i + 1]
        stride = 1 if strides is None else strides[slot]
        norm = True if normalise is None else normalise[slot]
        templates[lo:hi], orders[lo:hi] = _template(
            source, position, length, stride, norm
        )
    return positions, channels, templates, orders, boundaries


@njit(cache=True, parallel=True, nogil=True)
def _score_batch(
    distances,
    candidates,
    ids,
    y,
    counts,
    klog,
    measure,
    exclude_source,
    scores,
    cache,
    normalise=None,
    ties=None,
):
    """Score candidate-major rows and scatter to permanent logical slots."""
    for i in prange(len(ids)):
        slot = ids[i]
        case = candidates[slot, 0]
        score = _shapelet_quality(
            distances[i],
            y,
            y[case],
            counts,
            klog,
            measure,
            case if exclude_source else -1,
        )
        _store_winner(slot, score, distances[i], scores, cache, normalise, ties, False)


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
    execution_batch_size,
    strides,
    shortest,
    use_dilation,
    pool,
    channel_sets,
    set_sizes,
    channel_draws,
    proba_multichannel,
    uniform_count,
    block,
    normalise,
    ties,
):
    """Keep one stable selection boundary regardless of execution batch size.

    ``normalise`` and ``ties`` stay the last two arguments, which tests rely on.
    """
    ids = slots[kept : kept + len(draws)]
    _draw_candidates(
        offsets,
        n_channels,
        draws,
        first,
        min_length,
        max_length,
        candidates,
        ids,
        None if pool is None else pool.sources,
        None if pool is None else pool.lengths,
    )
    if use_dilation:
        _dilate(offsets, n_channels, shortest, draws, candidates, ids, strides)
    _draw_channel_sets(
        candidates,
        ids,
        channel_draws,
        proba_multichannel,
        channel_sets.shape[1],
        block,
        channel_sets,
        set_sizes,
        uniform_count,
    )
    if pool is not None:
        pool.record(first, ids, normalise)
    if pool is not None and not pool.distance:
        pool.score(
            values,
            offsets,
            n_channels,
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
            normalise,
        )
    elif measure == _RANDOM:
        scores[ids] = draws[:, 3]
    else:
        for tie_output in (None, ties) if ties is not None else (None,):
            if tie_output is not None:
                normalise[ids] = False
            _score_candidates(
                values,
                offsets,
                n_channels,
                candidates,
                ids,
                y,
                counts,
                klog,
                measure,
                exclude_source,
                scores,
                cache,
                strides,
                normalise,
                execution_batch_size,
                use_dilation,
                tie_output,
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
        strides,
        None if pool is None else getattr(pool, "credit", None),
    )


def _score_candidates(
    values,
    offsets,
    n_channels,
    candidates,
    ids,
    y,
    counts,
    klog,
    measure,
    exclude_source,
    scores,
    cache,
    strides,
    normalise,
    execution_batch_size,
    use_dilation,
    ties,
):
    """Score one representation, keeping a single training cache."""
    if execution_batch_size is None:
        _score_fused(
            values,
            offsets,
            n_channels,
            candidates,
            ids,
            y,
            counts,
            klog,
            measure,
            exclude_source,
            scores,
            cache,
            strides,
            normalise,
            ties,
        )
    else:
        # Reuse candidate-major scratch, including for fit without a cache.
        step = min(execution_batch_size, len(ids))
        scratch = np.empty((step, len(y)))
        for start in range(0, len(ids), step):
            block = ids[start : start + step]
            packed = _prepare_templates(
                values, offsets, n_channels, candidates, block, strides, normalise
            )
            rows = scratch[: len(block)]
            extra = (strides[block],) if use_dilation else ()
            if not normalise[block].all():
                extra = (strides[block], normalise[block])
            _batch_distances(values, offsets, n_channels, *packed, rows.T, *extra)
            _score_batch(
                rows,
                candidates,
                block,
                y,
                counts,
                klog,
                measure,
                exclude_source,
                scores,
                cache,
                normalise,
                ties,
            )


@njit(cache=True)
def _select(
    candidates,
    scores,
    slots,
    size,
    y,
    n_classes,
    per_class,
    remove_overlap,
    strides=None,
    labels=None,
):
    """Partition active slots into ordered survivors and reusable storage.

    Quotas count the source class unless ``labels`` gives a credited class per
    slot.
    """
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
        label = y[case] if labels is None else labels[slot]
        accept = scores[slot] > 0 and used[label] < per_class
        if accept and remove_overlap:
            if strides is not None:
                length = 1 + (length - 1) * strides[slot]
            other = heads[case]
            while other >= 0:
                _, width, pos, dim = candidates[other]
                if strides is not None:
                    width = 1 + (width - 1) * strides[other]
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
