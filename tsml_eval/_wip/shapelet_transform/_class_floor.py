"""Keep the original Binary F dictionary and fill short classes after deduplication."""

import hashlib

import numpy as np
from aeon.utils.validation import check_n_jobs
from scipy.signal import hilbert as _analytic

from ._batch_shapelet_transform import (
    BatchShapeletTransform,
    _channel_template,
    _dilate,
    _draw_candidates,
    _draw_channel_sets,
)
from ._coupling import compute_coupling_series, sample_coupling_spec
from ._stopping import LooStopper
from ._threads import even_blocks, run
from .occurrence import dictionary_digest
from .pooling import (
    PoolingTransform,
    _calibration,
    _features,
    _PoolState,
    credit_stats,
)

BASE = "STC-Rank-BinaryF"
# Shapelet lengths to draw from, in place of one length for all.
LENGTH_SET = (5, 11, 23, 47)
LENGTH_RULES = ("set", "log")
# The lean transform recomputes the training features of the kept shapelets
# above this many cases, instead of holding every candidate slot's.
CACHE_CASES = 1000
# Cases transformed at a time by the lean transform.
BLOCK_CASES = 256
# Series values transformed at a time on a device, 1 GB in float64.
DEVICE_VALUES = 2**27
# Candidates the lean transform scores together. They share the window standard
# deviations of their channel and dilation, so more is faster, but the kernel
# holds two float64 features per candidate and case: at most this many of each.
MAX_BATCH = 2500
BATCH_FEATURES = 500_000


def _lean_batch(cases):
    """Candidates per batch, a multiple of 100, for this many scoring cases."""
    return max(100, min(MAX_BATCH, BATCH_FEATURES // cases // 100 * 100))


def length_table(rule, shortest):
    """Lengths that a uniform draw indexes, none above the shortest training case.

    "set" holds each member of LENGTH_SET that fits once, or the shortest case's
    length if none fits. "log" holds the lengths from 3 (or the shortest case) up to
    the shortest case, repeated so that the draw is close to uniform in log length.
    """
    if rule == "set":
        table = [k for k in LENGTH_SET if k <= shortest] or [shortest]
    elif rule == "log":
        low = min(3, shortest)
        u = (np.arange(4096) + 0.5) / 4096
        table = np.minimum(low * ((shortest + 1) / low) ** u, shortest)
    else:
        raise ValueError(f"lengths must be None or one of {LENGTH_RULES}")
    return np.asarray(table).astype(np.int64)


def add_hilbert(X):
    """Append -H(x) for every channel, the convention of Faouzi and Bagnall.

    H is the imaginary part of the FFT analytic signal (scipy.signal.hilbert),
    computed per series and channel, so unequal lengths are supported. The
    returned cases have 2d channels: the d originals followed by their
    transforms in the same order.
    """
    return add_representations(X, diff=False, hilbert=True)


def _first_difference(x):
    """First difference padded to the input length: d_0 = 0, d_t = x_t - x_{t-1}."""
    return np.diff(x, axis=-1, prepend=x[..., :1])


def add_representations(X, diff=False, hilbert=False):
    """Append channel blocks in the order raw, first difference, -H(raw).

    Every block has the d input channels in their original order, so a
    shapelet's block is its channel index // d. The first difference is
    padded with a leading zero to keep all channels the same length.
    """
    if not (diff or hilbert):
        return X
    if isinstance(X, np.ndarray) and X.ndim == 3:
        # One call for equal lengths: the same values as case by case, faster.
        blocks = [X]
        if diff:
            blocks.append(_first_difference(X))
        if hilbert:
            blocks.append(-np.imag(_analytic(X, axis=-1)))
        return np.concatenate(blocks, axis=1)
    out = []
    for x in X:
        blocks = [x]
        if diff:
            blocks.append(_first_difference(x))
        if hilbert:
            blocks.append(-np.imag(_analytic(x, axis=-1)))
        out.append(np.concatenate(blocks, axis=0))
    return np.stack(out) if isinstance(X, np.ndarray) else out


def channel_pairs(channels, seed):
    """One pair a channel, linking the channels in a random ring.

    Each channel is in two pairs. From three channels up the pairs are all different.
    Two channels give both signs of their one difference.
    """
    ring = np.random.default_rng([seed, 11]).permutation(channels)
    return np.column_stack((ring, np.roll(ring, -1)))


def channel_scales(X):
    """Standard deviation of each channel over all the cases, 1 where constant."""
    size = sum(x.shape[1] for x in X)
    mean = sum(x.sum(axis=1) for x in X) / size
    square = sum(((x - mean[:, None]) ** 2).sum(axis=1) for x in X) / size
    scale = np.sqrt(square)
    return np.where(scale > 1e-12 * np.maximum(1, np.abs(mean)), scale, 1.0)


def add_channel_differences(series, X, pairs, scales):
    """Append x_a - x_b of the raw cases X, each channel divided by its scale."""
    a, b = pairs.T
    out = []
    for s, x in zip(series, X):
        x = x / scales[:, None]
        out.append(np.concatenate((s, x[a] - x[b]), axis=0))
    return np.stack(out) if isinstance(X, np.ndarray) else out


def _score_rows(y, size, seed):
    """At most ``size`` cases, shared as evenly between classes as they allow."""
    counts = np.bincount(y)
    take = np.zeros(len(counts), dtype=np.int64)
    # The smallest classes first, so what they cannot use goes to the others.
    left = size
    order = np.argsort(counts, kind="stable")
    for i, label in enumerate(order):
        take[label] = min(counts[label], left // (len(order) - i))
        left -= take[label]
    rng = np.random.default_rng([seed, 10])
    return np.sort(
        np.concatenate(
            [
                rng.choice(np.flatnonzero(y == label), take[label], replace=False)
                for label in range(len(counts))
            ]
        )
    )


class _Reserve(_PoolState):
    """Save draw metadata before slot reuse, without storing 10,000 feature pairs."""

    fast = True

    def allocate(self, capacity, cache_rows, y):
        super().allocate(capacity, cache_rows, y)
        self.candidates = np.empty((self.draws, 4), dtype=np.int64)
        self.scores = np.empty(self.draws)
        self.strides = np.empty(self.draws, dtype=np.int64)
        self.normalised = np.empty(self.draws, dtype=bool)
        self.threshold = np.empty(self.draws)
        self.ppv_won = np.empty(self.draws, dtype=bool)
        self.variable = np.empty(capacity, dtype=bool)
        self.eligible = np.empty(self.draws, dtype=bool)
        # Sized by the first scored batch, which knows the set width.
        self.channel_sets = None
        self.set_sizes = np.ones(self.draws, dtype=np.int64)
        if self.credit is not None:
            self.credited = np.zeros(self.draws, dtype=np.int64)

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
        super().score(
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
        )
        ids = self.ids[slots]
        if self.channel_sets is None:
            self.channel_sets = np.zeros(
                (self.draws, channel_sets.shape[1]), dtype=np.int64
            )
        self.channel_sets[ids] = channel_sets[slots]
        self.set_sizes[ids] = set_sizes[slots]
        self.candidates[ids] = candidates[slots]
        self.scores[ids] = scores[slots]
        self.strides[ids] = strides[slots]
        self.normalised[ids] = flags[slots]
        self.threshold[ids] = self.cutoffs[slots]
        self.ppv_won[ids] = self.wins[slots]
        self.eligible[ids] = self.variable[slots]
        if self.credit is not None:
            self.credited[ids] = self.credit[slots]

    def truncate(self, drawn):
        """Keep the draws made before an early stop; later IDs were never scored."""
        self.draws = drawn
        for name in (
            "candidates",
            "scores",
            "strides",
            "normalised",
            "threshold",
            "ppv_won",
            "eligible",
            "set_sizes",
            "channel_sets",
            "credited",
        ):
            values = getattr(self, name, None)
            if values is not None:
                setattr(self, name, values[:drawn])


def _additional(model, y, missing, rng, values, offsets, design=BASE):
    """Draw within deficit classes only, independently of the paired stream."""
    sources = []
    for label in np.flatnonzero(missing):
        members = rng.permutation(np.flatnonzero(y == label))
        sources.extend(np.resize(members, 2 * int(missing[label])))
    sources = np.asarray(sources, dtype=np.int64)
    n = len(sources)
    seed = int(rng.integers(2**31))
    bank = model._reserve(design, n, seed)
    bank.rows = model._rows
    bank.lengths = model._length_table
    bank.features = model.features
    bank.kernel = model._torch_kernel()
    bank.n_jobs = model._n_jobs
    bank.allocate(n, 0, y)
    bank.refs, bank.u = _calibration(y, n, seed, sources)
    draws = rng.random((n, 4))
    slots = np.arange(n)
    flags = rng.random(n) < model.proba_normalisation
    shortest = int(np.diff(offsets).min() // model.n_channels_)
    _draw_candidates(
        offsets,
        model.n_channels_,
        draws,
        0,
        model._min_shapelet_length,
        model._max_shapelet_length,
        bank.candidates,
        slots,
        sources,
        bank.lengths,
    )
    _dilate(
        offsets,
        model.n_channels_,
        shortest,
        draws,
        bank.candidates,
        slots,
        bank.strides,
    )
    if not model.use_dilation:
        # A stride of one leaves _draw_candidates' own start.
        bank.strides[:] = 1
        size = np.diff(offsets)[sources] // model.n_channels_
        bank.candidates[:, 2] = draws[:, 2] * (size - bank.candidates[:, 1] + 1)
    # A stream keyed on the bank seed leaves rng, and so every later bank,
    # unchanged when multi-channel candidates are switched on.
    width = model._set_width
    channel_sets = np.empty((n, width), dtype=np.int64)
    set_sizes = np.ones(n, dtype=np.int64)
    _draw_channel_sets(
        bank.candidates,
        slots,
        (
            np.random.default_rng([seed, 8]).random((n, width))
            if width > 1
            else np.zeros((n, 1))
        ),
        model.proba_multichannel if width > 1 else 0.0,
        width,
        model._set_block,
        channel_sets,
        set_sizes,
        width > 1 and model.channel_count == "uniform",
    )
    bank.record(0, slots, flags)
    step = n
    if model.lean:
        step = _lean_batch(len(y) if bank.rows is None else len(bank.rows))
    for first in range(0, n, step):
        bank.score(
            values,
            offsets,
            model.n_channels_,
            bank.candidates,
            channel_sets,
            set_sizes,
            slots[first : first + step],
            y,
            model._class_counts,
            model._klog,
            bank.scores,
            np.empty((0, len(y))),
            bank.strides,
            flags,
        )
    return bank


class ClassFloorTransform(PoolingTransform):
    """Preserve baseline features, then fill deficits by score or random draws.

    ``lean`` returns float32 features, computed in blocks of cases, and does not
    hold the training features of the candidate slots above CACHE_CASES cases.
    ``score_cases`` scores the candidates on at most that many training cases,
    shared evenly between classes. Candidates are still drawn from every case
    and the kept shapelets transform every case. It needs ``lean``.
    ``lengths`` draws each shapelet's length, "set" from LENGTH_SET and "log" from 3
    to the shortest training case, in place of ``points`` (length_table).
    For ablations, ``features`` ranks by and returns only "max" or "ppv", and
    ``use_dilation`` and ``proba_normalisation`` change STRIDER's True and 0.8.
    ``device`` pools the responses with PyTorch there, for example "cuda". None
    uses the CPU kernel. The model is the same up to rounding.
    ``n_jobs`` threads share the candidates while scoring and the cases while
    computing features. The model does not depend on it.
    """

    _fast_kernel = True

    def __init__(
        self,
        points=11,
        n_shapelet_samples=10000,
        random_state=0,
        min_per_class=100,
        random_fill=False,
        min_total=0,
        design=BASE,
        hilbert=False,
        diff=False,
        alpha=None,
        shapelet_channels=1,
        proba_multichannel=0.0,
        channel_count="fixed",
        stopping=None,
        coupling=None,
        coupling_max_pairs=None,
        max_shapelets=None,
        lean=False,
        score_cases=None,
        across_views=False,
        lengths=None,
        features="both",
        use_dilation=True,
        proba_normalisation=0.8,
        device=None,
        n_jobs=1,
        channel_difference=None,
    ):
        if channel_difference not in (None, "raw", "scaled"):
            raise ValueError("channel_difference must be None, 'raw' or 'scaled'")
        if channel_difference and (coupling is not None or across_views):
            raise ValueError("channel_difference is for STRIDER's representations")
        if features not in ("both", "max", "ppv"):
            raise ValueError("features must be 'both', 'max' or 'ppv'")
        if stopping is not None and features != "both":
            raise ValueError("Stopping needs both features")
        if lengths is not None and lengths not in LENGTH_RULES:
            raise ValueError(f"lengths must be None or one of {LENGTH_RULES}")
        if lengths is not None and alpha is not None:
            raise ValueError("alpha similarity needs one length")
        if across_views and coupling is not None:
            raise ValueError("across_views does not support coupling")
        if coupling not in (None, "correlation", "covariance"):
            raise ValueError("coupling must be None, 'correlation', or 'covariance'")
        self.hilbert = hilbert
        self.diff = diff
        self.alpha = alpha
        self.stopping = stopping
        self.coupling = coupling
        self.coupling_max_pairs = coupling_max_pairs
        self.min_per_class = min_per_class
        self.min_total = min_total
        self.lean = lean
        self.score_cases = score_cases
        self.across_views = across_views
        self.lengths = lengths
        self.features = features
        self.device = device
        self.channel_difference = channel_difference
        self.random_fill = random_fill
        super().__init__(
            design,
            points=points,
            n_shapelet_samples=n_shapelet_samples,
            max_shapelets=max_shapelets,
            random_state=random_state,
            shapelet_channels=shapelet_channels,
            proba_multichannel=proba_multichannel,
            channel_count=channel_count,
        )
        # PoolingTransform fixes these two for its own studies.
        self.use_dilation = use_dilation
        self.proba_normalisation = proba_normalisation
        self.n_jobs = n_jobs

    def _selected(self, X):
        """Keep the MAX or the PPV half of the columns if only one is wanted."""
        if self.features == "both" or X is None:
            return X
        width = len(self.shapelets)
        return X[:, :width] if self.features == "max" else X[:, width:]

    def _reserve(self, design, draws, seed):
        """Storage and scoring rule for one stream of draws."""
        return _Reserve(design, draws, seed)

    def _append_representations(self, X):
        base = add_representations(X, self.diff, self.hilbert)
        if self.coupling is None or len(self.coupling_pairs_) == 0:
            return base
        couple = compute_coupling_series(
            X, self.coupling_pairs_, self.coupling_windows_, measure=self.coupling
        )
        out = [np.concatenate((b, c), axis=0) for b, c in zip(base, couple)]
        return np.stack(out) if isinstance(X, np.ndarray) else out

    def _torch_kernel(self):
        """One kernel per fit, so the scoring cases are sent to the device once."""
        if self.device is None:
            return None
        import torch

        want = torch.device(self.device)
        if getattr(self, "_kernel", None) is None or self._kernel.device != want:
            from ._torch_kernel import TorchKernel

            self._kernel = TorchKernel(self.device)
        return self._kernel

    def __getstate__(self):
        state = super().__getstate__()
        return {k: v for k, v in state.items() if k != "_kernel"}

    def _lean_features(self, X):
        """Float32 MAX and PPV columns, from the raw series a block at a time."""
        out = np.empty((len(X), 2 * len(self.shapelets)), dtype=np.float32)
        size = BLOCK_CASES
        if self.device is not None:
            longest = max(x.shape[1] for x in X)
            size = max(size, DEVICE_VALUES // (self.n_channels_ * longest))
        else:
            size = even_blocks(len(X), size, self._n_jobs)
        starts = range(0, len(X), size)
        # Threads take whole blocks, or share each block when there are few.
        outer = self._n_jobs if len(starts) >= self._n_jobs else 1
        if self.device is not None:
            outer = 1
        inner = self._n_jobs if outer == 1 else 1
        transform = super()._transform

        def part(start):
            block = slice(start, start + size)
            out[block] = transform(self._represent(X[block]), n_jobs=inner)

        run(part, starts, outer)
        return out

    def _represent(self, X):
        if self.coupling is not None:
            return self._append_representations(X)
        return self._views(X)

    def _views(self, X):
        """Add the representations, and the channel differences if wanted."""
        out = add_representations(X, self.diff, self.hilbert)
        if self.channel_difference is None or X[0].shape[0] < 2:
            return out
        return add_channel_differences(
            out, X, self.channel_pairs_, self.channel_scales_
        )

    def _transform(self, X, y=None):
        return self._selected(self._both_features(X, y))

    def _both_features(self, X, y=None):
        if self.lean:
            return self._lean_features(X)
        if self.coupling is not None:
            return super()._transform(self._append_representations(X), y)
        return super()._transform(self._views(X), y)

    def _fit_shapelets(self, X, y, cache_distance_vectors):
        return self._selected(self._fit_both(X, y, cache_distance_vectors))

    def _fit_both(self, X, y, cache_distance_vectors):
        # Candidates draw a channel uniformly, so the proposals split evenly
        # across the raw series and each added representation. A
        # multi-channel shapelet takes its channels from one representation.
        if self.score_cases is not None:
            if not self.lean or self.stopping is not None:
                raise ValueError("score_cases needs lean, without stopping")
            if self.score_cases < 2 * len(np.unique(y)):
                raise ValueError("score_cases must allow two cases per class")
        raw_X = X
        self._rows = None
        self._kernel = None
        if self.score_cases is not None and len(y) > self.score_cases:
            codes = np.unique(y, return_inverse=True)[1]
            self._rows = _score_rows(codes, self.score_cases, self.random_state)
        # The cache holds a row per candidate slot, so it outgrows the features.
        cached = cache_distance_vectors and not (
            self.lean and (self._rows is not None or len(y) > CACHE_CASES)
        )
        if self.coupling is not None:
            raw_channels = X[0].shape[0]
            ref_length = int(np.median([case.shape[1] for case in X]))
            self.coupling_pairs_, self.coupling_windows_ = sample_coupling_spec(
                raw_channels,
                ref_length,
                self.random_state,
                max_pairs=self.coupling_max_pairs,
            )
            names = ["raw"] + ["diff"] * self.diff + ["hilbert"] * self.hilbert
            sizes = [raw_channels] * len(names)
            if len(self.coupling_pairs_) > 0:
                names.append("couple")
                sizes.append(len(self.coupling_pairs_))
            self._block_names = tuple(names)
            self._channel_blocks = tuple(sizes)
            self._block_bounds = np.cumsum((0, *sizes))
            X = self._append_representations(X)
        else:
            views = 1 + self.diff + self.hilbert
            channels = X[0].shape[0]
            if self.channel_difference is not None and channels > 1:
                views += 1
                self.channel_pairs_ = channel_pairs(channels, self.random_state)
                self.channel_scales_ = (
                    channel_scales(X)
                    if self.channel_difference == "scaled"
                    else np.ones(channels)
                )
            X = self._views(X)
            self._channel_block = X[0].shape[0] // views
            if self.across_views:
                # One series: a shapelet's channels are its representations.
                if self._channel_block != 1:
                    raise ValueError("across_views needs univariate series")
                self._channel_block = views
        bank = self._reserve(self.design, self.n_shapelet_samples, self.random_state)
        if self.stopping not in (None, "loo"):
            raise ValueError("stopping must be None or 'loo'")
        bank.rows = self._rows
        self._length_table = None
        if self.lengths is not None:
            shortest = min(case.shape[1] for case in X)
            self._length_table = length_table(self.lengths, shortest)
        bank.lengths = self._length_table
        bank.features = self.features
        bank.kernel = self._torch_kernel()
        bank.n_jobs = check_n_jobs(self.n_jobs)
        if self.lean and self.stopping is None:
            self.batch_size = _lean_batch(
                len(y) if self._rows is None else len(self._rows)
            )
        self._stopper = (
            LooStopper(self.n_shapelet_samples) if self.stopping == "loo" else None
        )
        maxima = BatchShapeletTransform._fit_shapelets(
            self, X, y, cached, pool=bank
        )
        # The floor ranks only draws that were made. Without a stop this keeps
        # every array whole, so fits without stopping are unchanged.
        drawn = self.n_shapelet_samples_
        if drawn < bank.draws:
            bank.truncate(drawn)
        meta = self.pool_stats_
        if self._stopper is not None:
            meta.update(self._stopper.stats(drawn))
        start = len(self.shapelets)
        counts = np.bincount([s[5] for s in self.shapelets], minlength=self.n_classes_)
        meta.update(
            min_per_class=self.min_per_class,
            original_counts=counts.tolist(),
            original_dictionary_sha256=dictionary_digest(self),
            original_thresholds_sha256=meta["thresholds_sha256"],
        )
        seen = {
            (dims, stride, norm, s[-1].tobytes())
            for s, dims, stride, norm in zip(
                self.shapelets,
                self.shapelet_channels_,
                self.dilations_,
                self.normalise_,
            )
        }
        additions = []

        # Keep selection randomness independent of proposals and calibration.
        selection = np.random.default_rng([self.random_state, 7])
        target = max(self.min_total, self.min_per_class * self.n_classes_)

        def candidate_order(reserve):
            if self.random_fill:
                return selection.permutation(reserve.draws)
            return np.argsort(-reserve.scores, kind="stable")

        # RDST alpha similarity (aeon _update_alpha_mask), applied at selection:
        # an accepted start p masks p + j * d for |j| < alpha_size on the same
        # case, channel, dilation d and normalisation flag.
        accepted = {}
        alpha_size = 0
        if self.alpha is not None:
            alpha_size = self.points - int(max(1, (1 - self.alpha) * self.points))
        rejected = [0]

        def similar(case, dims, stride, norm, pos):
            if alpha_size <= 0:
                return False
            for other in accepted.get((case, dims, stride, norm), ()):
                gap = abs(pos - other)
                if gap % stride == 0 and gap // stride < alpha_size:
                    return True
            return False

        def fill(reserve, offset, indices, by_class=True, quota=None):
            limit = self.min_per_class if quota is None else quota
            for j in indices:
                if not by_class and len(self.shapelets) >= target:
                    break
                score = reserve.scores[j]
                case, length, pos, channel = map(int, reserve.candidates[j])
                # Best-class F credits the class the feature separates best.
                label = int(
                    encoded[case] if reserve.credit is None else reserve.credited[j]
                )
                if by_class and counts[label] >= limit:
                    continue
                # Do not filter random additions by their supervised score.
                if not (reserve.eligible[j] if self.random_fill else score > 0):
                    continue
                stride, norm = reserve.strides[j], reserve.normalised[j]
                dims = reserve.channel_sets[j, : reserve.set_sizes[j]]
                key_dims = tuple(int(c) for c in dims)
                if similar(case, key_dims, int(stride), bool(norm), pos):
                    rejected[0] += 1
                    continue
                template, order = _channel_template(
                    values,
                    offsets,
                    self.n_channels_,
                    case,
                    dims,
                    pos,
                    length,
                    stride,
                    norm,
                )
                key = (key_dims, stride, norm, template.tobytes())
                if key in seen:
                    # The batch selection counted duplicates against the quota
                    # before removing them. Stage one replays that exactly.
                    if quota is not None:
                        counts[label] += 1
                    continue
                seen.add(key)
                accepted.setdefault((case, key_dims, int(stride), bool(norm)), []).append(
                    pos
                )
                self.shapelets.append(
                    (score, length, pos, channel, case, label, -1, template)
                )
                self.shapelet_channels_.append(key_dims)
                self._sorted_indices.append(order)
                additions.append(
                    (offset + j, stride, norm, reserve.threshold[j], reserve.ppv_won[j])
                )
                counts[label] += 1

        encoded = np.searchsorted(self.classes_, y)
        values, offsets = self._pack_collection(X)
        initial = candidate_order(bank)
        if self.alpha is not None:
            # Rebuild the baseline from the stored ranking under the alpha
            # rule: global score order, quota per source class, then the floor.
            self.shapelets, self._sorted_indices = [], []
            self.shapelet_channels_ = []
            self.draw_ids_ = self.draw_ids_[:0]
            self.dilations_ = self.dilations_[:0]
            self.normalise_ = self.normalise_[:0]
            self.cutoffs_ = self.cutoffs_[:0]
            self.ppv_wins_ = self.ppv_wins_[:0]
            seen.clear()
            counts[:] = 0
            fill(bank, 0, initial, quota=self._max_shapelets // self.n_classes_)
            stage_one = counts.copy()
            counts[:] = np.bincount(
                [s[5] for s in self.shapelets], minlength=self.n_classes_
            )
            meta.update(alpha_stage_one_counts=stage_one.tolist())
            # Every retained column is rebuilt, so none of the batch features
            # can be reused.
            start = 0
            if maxima is not None:
                maxima = maxima[:, :0]
            if getattr(bank, "training_ppv", None) is not None:
                bank.training_ppv = bank.training_ppv[:, :0]
        fill(bank, 0, initial)
        rng = np.random.default_rng([self.random_state, 6])
        extra = np.zeros(self.n_classes_, dtype=int)
        # Bound search on constant data or a finite, exhausted window space.
        for _ in range(8):
            missing = np.maximum(self.min_per_class - counts, 0)
            if not missing.any():
                break
            reserve = _additional(
                self, encoded, missing, rng, values, offsets, self.design
            )
            fill(reserve, self.n_shapelet_samples_, candidate_order(reserve))
            self.n_shapelet_samples_ += reserve.draws
            extra += 2 * missing
        if self.min_total and len(self.shapelets) < target:
            # The remaining places are global. Revisit the original stream
            # first, skipping already retained templates by the same key.
            fill(bank, 0, initial, by_class=False)
            for _ in range(8):
                remaining = target - len(self.shapelets)
                if remaining <= 0:
                    break
                missing = np.bincount(
                    encoded[rng.integers(len(encoded), size=remaining)],
                    minlength=self.n_classes_,
                )
                reserve = _additional(
                    self, encoded, missing, rng, values, offsets, self.design
                )
                fill(
                    reserve,
                    self.n_shapelet_samples_,
                    candidate_order(reserve),
                    by_class=False,
                )
                self.n_shapelet_samples_ += reserve.draws
                extra += 2 * missing
        if additions:
            ids, strides, norm, cutoffs, wins = zip(*additions)
            self.draw_ids_ = np.concatenate((self.draw_ids_, ids))
            self.dilations_ = np.concatenate((self.dilations_, strides))
            self.normalise_ = np.concatenate((self.normalise_, norm))
            self.cutoffs_ = np.concatenate((self.cutoffs_, cutoffs))
            self.ppv_wins_ = np.concatenate((self.ppv_wins_, wins))
            self.source_classes_ = encoded[[s[4] for s in self.shapelets]]
            self._build_transform_inputs()
        original = self.draw_ids_[self.draw_ids_ < bank.draws]
        meta.update(
            counts_from_original_draws=np.bincount(
                encoded[bank.candidates[original, 0]], minlength=self.n_classes_
            ).tolist(),
            fill_rule="random" if self.random_fill else "ranked",
            min_total=self.min_total,
            target_shapelets=target,
            shortfall_total=max(0, target - len(self.shapelets)),
            random_additions=len(additions) if self.random_fill else 0,
            original_draws_retained=len(original),
            retained_per_class=counts.tolist(),
            extra_draws_per_class=extra.tolist(),
            total_draws=self.n_shapelet_samples_,
            shortfall_per_class=np.maximum(self.min_per_class - counts, 0).tolist(),
            thresholds_sha256=hashlib.sha256(self.cutoffs_).hexdigest(),
            ppv_wins_retained=int(self.ppv_wins_.sum()),
        )
        if self.alpha is not None:
            meta.update(
                alpha_similarity=self.alpha,
                alpha_size=alpha_size,
                alpha_rejected=rejected[0],
            )
        if self.hilbert or self.diff or self.coupling is not None:
            if self.coupling is not None:
                names = list(self._block_names)
                raw = self._channel_blocks[0]
                anchors = np.array([s[3] for s in self.shapelets], dtype=np.int64)
                block = np.searchsorted(self._block_bounds[1:], anchors, side="right")
            else:
                names = ["raw"] + ["diff"] * self.diff + ["hilbert"] * self.hilbert
                raw = self.n_channels_ // len(names)
                block = np.array([s[3] // raw for s in self.shapelets], dtype=np.int64)
            labels = np.array([s[5] for s in self.shapelets], dtype=np.int64)
            meta.update(
                representation="+".join(names),
                input_channels=raw,
                representation_retained={
                    n: int(np.count_nonzero(block == i)) for i, n in enumerate(names)
                },
            )
            if self.hilbert:
                on_h = block == names.index("hilbert")
                meta.update(
                    hilbert_retained=int(on_h.sum()),
                    hilbert_per_class=np.bincount(
                        labels[on_h], minlength=self.n_classes_
                    ).tolist(),
                )
            if self.coupling is not None:
                on_c = (
                    block == names.index("couple")
                    if "couple" in names
                    else np.zeros(len(block), dtype=bool)
                )
                meta.update(
                    coupling=self.coupling,
                    coupling_pairs=int(len(self.coupling_pairs_)),
                    couple_retained=int(on_c.sum()),
                    couple_per_class=np.bincount(
                        labels[on_c], minlength=self.n_classes_
                    ).tolist(),
                )
        if self._set_width > 1:
            sizes = np.array([len(c) for c in self.shapelet_channels_], dtype=np.int64)
            labels = np.array([s[5] for s in self.shapelets], dtype=np.int64)
            meta.update(
                shapelet_channels=self.shapelet_channels,
                proba_multichannel=self.proba_multichannel,
                channel_count=self.channel_count,
                channel_block=self._set_block,
                multichannel_candidates=int(np.count_nonzero(bank.set_sizes > 1)),
                multichannel_retained=int(np.count_nonzero(sizes > 1)),
                multichannel_per_class=np.bincount(
                    labels[sizes > 1], minlength=self.n_classes_
                ).tolist(),
            )
        if self.lengths is not None:
            drawn = np.unique(bank.candidates[:, 1], return_counts=True)
            kept = np.unique([s[1] for s in self.shapelets], return_counts=True)
            spans = [
                (s[1] - 1) * int(d) + 1 for s, d in zip(self.shapelets, self.dilations_)
            ]
            meta.update(
                lengths=self.lengths,
                candidates_per_length=dict(zip(*(v.tolist() for v in drawn))),
                retained_per_length=dict(zip(*(v.tolist() for v in kept))),
                median_span_retained=float(np.median(spans)),
            )
        if bank.credit is not None:
            meta.update(
                credit_stats(
                    [s[5] for s in self.shapelets],
                    encoded[[s[4] for s in self.shapelets]],
                    self.n_classes_,
                )
            )
        if self.lean:
            meta.update(
                lean=True,
                score_cases=len(y) if self._rows is None else len(self._rows),
                features_cached=cached,
                batch_size=self.batch_size,
            )
        if self._kernel is not None:
            self._kernel.release()
        if cache_distance_vectors and not cached:
            del values, X
            return self._lean_features(raw_X)
        if cache_distance_vectors:
            if not additions:
                parts = (maxima, bank.training_ppv)
                return self._join(parts)
            more = _features(
                values,
                offsets,
                self.n_channels_,
                self._transform_set_bounds[start:],
                self._transform_set_channels,
                self._transform_values,
                self._transform_offsets[start:],
                self.dilations_[start:],
                self.normalise_[start:],
                False,
                self.cutoffs_[start:],
                group_lengths=self.lengths is not None,
                **({} if self._kernel is None else {"kernel": self._kernel}),
                **({} if self._n_jobs == 1 else {"n_jobs": self._n_jobs}),
            )
            return self._join(
                (
                    maxima,
                    more[:, : len(additions)],
                    bank.training_ppv,
                    more[:, len(additions) :],
                )
            )

    def _join(self, parts):
        if not self.lean:
            return np.column_stack(parts)
        return np.concatenate(parts, axis=1, dtype=np.float32, casting="same_kind")
