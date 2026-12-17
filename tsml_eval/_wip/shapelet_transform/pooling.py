"""Compare dilated distance and convolution pooling under fixed STC sampling."""

import hashlib

import numpy as np
from aeon.utils.numba.general import AEON_NUMBA_STD_THRESHOLD
from numba import njit

from ._batch_shapelet_transform import BatchShapeletTransform, _template
from ._fixed_shapelet_transform import _window_moments
from ._quality_study import (
    CALIB_DESIGNS,
    CALIB_RULES,
    CREDIT_RANK,
    POOL_DESIGNS,
    RANKS,
    SAMPLING_ARMS,
    UNIFORM_CASE,
)
from ._shapelet_distance import _channel
from ._shapelet_quality import (
    _BEST_CLASS_F,
    QUALITY_MEASURES,
    _best_class_f,
    _shapelet_quality,
)
from .occurrence import _distances, augment

_DESIGNS = {**POOL_DESIGNS, **CALIB_DESIGNS}
_RANKING_DESIGNS = {
    **RANKS,
    **dict.fromkeys(SAMPLING_ARMS, RANKS["STC-Rank-BinaryF"]),
    CREDIT_RANK: ("best_class_f", False),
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
    for i, slot in enumerate(ids):
        case, length, pos, ch = candidates[slot]
        stride = strides[slot]
        norm = flags[slot]
        t, _ = _template(
            _channel(values, offsets, channels, case, ch), pos, length, stride, norm
        )
        if global_raw and not norm:
            cutoff = _global_raw(
                values, offsets, channels, ch, t, stride, fractions[i], maxima, ppv
            )
        else:
            energy = energy_raw and not norm
            ref = _channel(values, offsets, channels, refs[i], ch)
            cutoff = _cutoff(ref, t, stride, norm, corrected or energy, fractions[i])
            for r in range(len(y)):
                x = _channel(values, offsets, channels, r, ch)
                if energy:
                    maxima[r], ppv[r] = _energy_pool(x, t, stride, cutoff)
                else:
                    maxima[r], ppv[r] = _pool(x, t, stride, norm, corrected, cutoff)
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
    dims,
    templates,
    bounds,
    strides,
    flags,
    corrected,
    cutoffs,
    energy_raw=False,
):
    width = len(dims)
    out = np.empty((len(offsets) - 1, 2 * width))
    for r in range(len(out)):
        for j in range(width):
            t = templates[bounds[j] : bounds[j + 1]]
            x = _channel(values, offsets, channels, r, dims[j])
            if energy_raw and not flags[j]:
                out[r, j], out[r, width + j] = _energy_pool(
                    x, t, strides[j], cutoffs[j]
                )
            else:
                out[r, j], out[r, width + j] = _pool(
                    x, t, strides[j], flags[j], corrected, cutoffs[j]
                )
    return out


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
        _score(
            values,
            offsets,
            channels,
            candidates,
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
            QUALITY_MEASURES.get(self.measure, -1),
            self.exclude,
            self.priorities[indices],
            getattr(self, "variable", None),
            self.credit,
        )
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

    def __init__(
        self,
        design,
        points=11,
        n_shapelet_samples=10000,
        max_shapelets=None,
        random_state=0,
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
        )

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

    def _transform(self, X, y=None):
        response, feature, _ = _DESIGNS[self.design]
        if response == "distance":
            return augment(
                self, X, super()._transform(X), self.cutoffs_, ppv=feature == "ppv"
            )
        values, offsets = self._pack_collection(X)
        return _predict(
            values,
            offsets,
            self.n_channels_,
            self._transform_channels,
            self._transform_values,
            self._transform_offsets,
            self.dilations_,
            self.normalise_,
            response == "corrected",
            self.cutoffs_,
            CALIB_RULES.get(self.design) == "energy",
        )
