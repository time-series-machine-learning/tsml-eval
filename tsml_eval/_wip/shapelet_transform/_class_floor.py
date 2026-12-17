"""Keep the original Binary F dictionary and fill short classes after deduplication."""

import hashlib

import numpy as np

from ._batch_shapelet_transform import (
    BatchShapeletTransform,
    _dilate,
    _draw_candidates,
    _template,
)
from .occurrence import dictionary_digest
from ._shapelet_distance import _channel
from .pooling import PoolingTransform, _calibration, _PoolState, _predict

BASE = "STC-Rank-BinaryF"


class _Reserve(_PoolState):
    """Save draw metadata before slot reuse, without storing 10,000 feature pairs."""

    def allocate(self, capacity, cache_rows, y):
        super().allocate(capacity, cache_rows, y)
        self.candidates = np.empty((self.draws, 4), dtype=np.int64)
        self.scores = np.empty(self.draws)
        self.strides = np.empty(self.draws, dtype=np.int64)
        self.normalised = np.empty(self.draws, dtype=bool)
        self.threshold = np.empty(self.draws)
        self.ppv_won = np.empty(self.draws, dtype=bool)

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
        super().score(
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
        )
        ids = self.ids[slots]
        self.candidates[ids] = candidates[slots]
        self.scores[ids] = scores[slots]
        self.strides[ids] = strides[slots]
        self.normalised[ids] = flags[slots]
        self.threshold[ids] = self.cutoffs[slots]
        self.ppv_won[ids] = self.wins[slots]


def _additional(model, y, missing, rng, values, offsets):
    """Draw within deficit classes only, independently of the paired stream."""
    sources = []
    for label in np.flatnonzero(missing):
        members = rng.permutation(np.flatnonzero(y == label))
        sources.extend(np.resize(members, 2 * int(missing[label])))
    sources = np.asarray(sources, dtype=np.int64)
    n = len(sources)
    seed = int(rng.integers(2**31))
    bank = _Reserve(BASE, n, seed)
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
        model.points,
        bank.candidates,
        slots,
        sources,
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
    bank.record(0, slots, flags)
    bank.score(
        values,
        offsets,
        model.n_channels_,
        bank.candidates,
        slots,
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
    """Preserve all baseline columns and add distinct positive-scoring templates."""

    def __init__(
        self, points=11, n_shapelet_samples=10000, random_state=0, min_per_class=100
    ):
        self.min_per_class = min_per_class
        super().__init__(
            BASE,
            points=points,
            n_shapelet_samples=n_shapelet_samples,
            random_state=random_state,
        )

    def _fit_shapelets(self, X, y, cache_distance_vectors):
        bank = _Reserve(BASE, self.n_shapelet_samples, self.random_state)
        maxima = BatchShapeletTransform._fit_shapelets(
            self, X, y, cache_distance_vectors, pool=bank
        )
        meta = self.pool_stats_
        start = len(self.shapelets)
        counts = np.bincount([s[5] for s in self.shapelets], minlength=self.n_classes_)
        meta.update(
            min_per_class=self.min_per_class,
            original_counts=counts.tolist(),
            original_dictionary_sha256=dictionary_digest(self),
            original_thresholds_sha256=meta["thresholds_sha256"],
        )
        seen = {
            (s[3], stride, norm, s[-1].tobytes())
            for s, stride, norm in zip(self.shapelets, self.dilations_, self.normalise_)
        }
        additions = []

        def fill(reserve, offset):
            for j in np.argsort(-reserve.scores, kind="stable"):
                score = reserve.scores[j]
                case, length, pos, channel = map(int, reserve.candidates[j])
                label = int(encoded[case])
                if counts[label] >= self.min_per_class or not (score > 0):
                    continue
                stride, norm = reserve.strides[j], reserve.normalised[j]
                template, order = _template(
                    _channel(values, offsets, self.n_channels_, case, channel),
                    pos,
                    length,
                    stride,
                    norm,
                )
                key = (channel, stride, norm, template.tobytes())
                if key in seen:
                    continue
                seen.add(key)
                self.shapelets.append(
                    (score, length, pos, channel, case, label, -1, template)
                )
                self._sorted_indices.append(order)
                additions.append(
                    (offset + j, stride, norm, reserve.threshold[j], reserve.ppv_won[j])
                )
                counts[label] += 1

        encoded = np.searchsorted(self.classes_, y)
        values, offsets = self._pack_collection(X)
        fill(bank, 0)
        meta["counts_from_original_draws"] = counts.tolist()
        rng = np.random.default_rng([self.random_state, 6])
        extra = np.zeros(self.n_classes_, dtype=int)
        # Bound search on constant data or a finite, exhausted window space.
        for _ in range(8):
            missing = np.maximum(self.min_per_class - counts, 0)
            if not missing.any():
                break
            reserve = _additional(self, encoded, missing, rng, values, offsets)
            fill(reserve, self.n_shapelet_samples_)
            self.n_shapelet_samples_ += reserve.draws
            extra += 2 * missing
        if additions:
            ids, strides, norm, cutoffs, wins = zip(*additions)
            self.draw_ids_ = np.concatenate((self.draw_ids_, ids))
            self.dilations_ = np.concatenate((self.dilations_, strides))
            self.normalise_ = np.concatenate((self.normalise_, norm))
            self.cutoffs_ = np.concatenate((self.cutoffs_, cutoffs))
            self.ppv_wins_ = np.concatenate((self.ppv_wins_, wins))
            self._build_transform_inputs()
        meta.update(
            retained_per_class=counts.tolist(),
            extra_draws_per_class=extra.tolist(),
            total_draws=self.n_shapelet_samples_,
            shortfall_per_class=np.maximum(self.min_per_class - counts, 0).tolist(),
            thresholds_sha256=hashlib.sha256(self.cutoffs_).hexdigest(),
            ppv_wins_retained=int(self.ppv_wins_.sum()),
        )
        if cache_distance_vectors:
            if not additions:
                return np.column_stack((maxima, bank.training_ppv))
            more = _predict(
                values,
                offsets,
                self.n_channels_,
                self._transform_channels[start:],
                self._transform_values,
                self._transform_offsets[start:],
                self.dilations_[start:],
                self.normalise_[start:],
                False,
                self.cutoffs_[start:],
            )
            return np.column_stack(
                (
                    maxima,
                    more[:, : len(additions)],
                    bank.training_ppv,
                    more[:, len(additions) :],
                )
            )
