"""Shared interval feature transform for SharedDrCIF.

Computes the DrCIF attribute pool once over a fixed set of intervals on the
three DrCIF representations (base series, first order differences,
periodogram), producing a single feature matrix shared by all trees —
rather than DrCIF's per-tree random interval transforms.

Feature layout (documented for tests): for each representation, for each
interval: the 22 catch22 features per channel (channels concatenated), then
for each channel the summary statistics in _STAT_FUNCS order (plus the
quantile features for the "union35" pool).
"""

__maintainer__ = ["TonyBagnall"]
__all__ = ["SharedIntervalTransform", "dyadic_intervals", "drcif_random_intervals"]

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import hilbert as _analytic_signal
from sklearn.utils import check_random_state

from aeon.transformations.collection import PeriodogramTransformer
from aeon.transformations.collection.feature_based import Catch22
from aeon.transformations.collection.feature_based._catch22 import feature_names
from aeon.utils.numba.general import first_order_differences_3d
from aeon.utils.numba.stats import (
    row_iqr,
    row_mean,
    row_median,
    row_numba_max,
    row_numba_min,
    row_slope,
    row_std,
)

from tsml_eval._wip.classification._quantile_stats import (
    row_quantile_10,
    row_quantile_25,
    row_quantile_25_centred,
    row_quantile_75,
    row_quantile_75_centred,
    row_quantile_90,
)
from tsml_eval._wip.classification._pulsar_stats import (
    row_mean_crossing,
    row_prop_above_mean,
)

_STAT_FUNCS_29 = [
    row_mean,
    row_std,
    row_slope,
    row_median,
    row_iqr,
    row_numba_min,
    row_numba_max,
]
_STAT_FUNCS_35 = _STAT_FUNCS_29 + [
    row_quantile_10,
    row_quantile_25,
    row_quantile_75,
    row_quantile_90,
    row_quantile_25_centred,
    row_quantile_75_centred,
]
# Minimal pool: the 7 summary stats + PULSAR's two cheap order-aware stats
_STAT_FUNCS_MINIMAL = _STAT_FUNCS_29 + [row_mean_crossing, row_prop_above_mean]

# Minimal catch22 subset: the cheap, high-importance features from the 27-dataset
# importance assessment (all above/at uniform, low interval-scale cost). Drops the
# expensive low-value tail (rs_range/dfa/periodicity/transition_matrix/...).
MINIMAL_CATCH22 = [
    "FC_LocalSimple_mean3_stderr",  # forecast_error
    "CO_trev_1_num",  # trev
    "SP_Summaries_welch_rect_centroid",  # centroid_freq
    "CO_f1ecac",  # acf_timescale
    "CO_FirstMin_ac",  # acf_first_min
]

# Minimum interval length at which each catch22 feature is meaningful, keyed by
# the aeon full feature name. Below the threshold the feature is degenerate or
# truncated (e.g. dfa/rs need windows to 50, the AMI feature searches lags to
# 40, periodicity's ACF only reaches m/3), so it is skipped in banded mode. The
# 7 summary stats and 6 quantiles have no threshold (valid at any length).
CATCH22_LENGTH_THRESHOLDS = {
    "CO_trev_1_num": 5,
    "MD_hrv_classic_pnn40": 5,
    "FC_LocalSimple_mean3_stderr": 8,
    # histogram modes are cheap and, per the importance-by-length validation,
    # carry signal even on short intervals, so they are effectively always on
    "DN_HistogramMode_5": 3,
    "DN_HistogramMode_10": 3,
    "SB_BinaryStats_mean_longstretch1": 15,
    "SB_BinaryStats_diff_longstretch0": 15,
    "CO_f1ecac": 25,
    "CO_FirstMin_ac": 25,
    "CO_HistogramAMI_even_2_5": 30,
    "FC_LocalSimple_mean1_tauresrat": 30,
    "SB_MotifThree_quantile_hh": 30,
    "CO_Embed2_Dist_tau_d_expfit_meandiff": 30,
    "SB_TransitionMatrix_3ac_sumdiagcov": 35,
    "DN_OutlierInclude_p_001_mdrmd": 35,
    "DN_OutlierInclude_n_001_mdrmd": 35,
    "IN_AutoMutualInfoStats_40_gaussian_fmmi": 40,
    "SP_Summaries_welch_rect_area_5_1": 45,
    "SP_Summaries_welch_rect_centroid": 45,
    "SC_FluctAnal_2_rsrangefit_50_1_logi_prop_r1": 50,
    "SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1": 50,
    "PD_PeriodicityWang_th0_01": 50,
}


def dyadic_intervals(m, min_interval_length=3, max_depth=6):
    """QUANT-style dyadic interval grid with half-length shifts.

    Depth 0 is the full series; each depth halves the interval length and
    tiles the series, adding a half-shifted tiling for depths > 0. Stops when
    intervals would be shorter than min_interval_length or deeper than
    max_depth. Returns a list of (start, end) tuples, duplicates removed.
    """
    intervals = []
    seen = set()
    for d in range(max_depth + 1):
        w = m // (2**d)
        if w < min_interval_length:
            break
        starts = list(range(0, m - w + 1, w))
        if d > 0:
            h = w // 2
            starts += list(range(h, m - w + 1, w))
        for s in starts:
            if (s, s + w) not in seen:
                seen.add((s, s + w))
                intervals.append((s, s + w))
    return intervals


def drcif_random_intervals(
    m, n, rng, min_interval_length=3, max_interval_prop=0.5, dilation=False
):
    """Random intervals matching aeon RandomIntervals / DrCIF's generation rule.

    For each interval, with equal probability either the start or the end is
    drawn uniformly, then the length (point count) is drawn uniformly in
    ``[min_interval_length, min(available, max)]`` where ``max`` is
    ``max_interval_prop * m`` (DrCIF uses 0.5).

    If ``dilation`` is True, each interval also draws a random dilation ``d``
    scaled to its length, capped at ``d_max = (m - 1) // (L - 1)`` so the
    dilated span ``(L - 1) * d + 1`` always fits the series (a half-length
    interval maxes at d=2). The dilation is drawn from a geometrically decaying
    distribution favouring no/low dilation: P(d=1)=0.5, P(d=2)=0.25,
    P(d=3)=0.125, ..., with the tail mass beyond d_max accumulating on d_max.
    The interval keeps its ``L`` points but samples them at stride ``d``, i.e.
    ``[start:end:d]``, expanding the window. With dilation False, ``d`` is 1 and
    the draw sequence is identical to the non-dilated version.

    Returns a list of ``n`` (start, end, dilation) tuples; slicing
    ``series[start:end:dilation]`` yields the interval's points (duplicates
    allowed, as the shared forest tolerates repeated columns).
    """
    min_l = min_interval_length
    max_l = max(min_l, int(max_interval_prop * m))
    intervals = []
    for _ in range(n):
        if rng.random() < 0.5:
            start = rng.randint(0, m + 1 - min_l) if m > min_l else 0
            len_range = min(m + 1 - start, max_l)
            length = (
                rng.randint(0, len_range - min_l) + min_l
                if len_range > min_l
                else min_l
            )
            end = start + length
        else:
            end = (
                rng.randint(0, m + 1 - min_l) + min_l if m > min_l else min_l
            )
            len_range = min(end, max_l)
            length = (
                rng.randint(0, len_range - min_l) + min_l
                if len_range > min_l
                else min_l
            )
            start = end - length
        d = 1
        if dilation and length > 1:
            d_max = max(1, (m - 1) // (length - 1))
            # geometric decay: P(d)=0.5,0.25,0.125,... capped at d_max
            while d < d_max and rng.random() < 0.5:
                d += 1
            if d > 1:
                # reposition so the wider dilated span fits the series
                span = (length - 1) * d + 1
                start = rng.randint(0, m - span + 1)
                end = start + span
        intervals.append((start, end, d))
    return intervals


def dilated_intervals(
    m,
    n,
    rng,
    min_interval_length=3,
    max_interval_prop=0.5,
    max_dilation=16,
    min_dilation=2,
):
    """Random dilated intervals with PULSAR's power-of-two dilations.

    Each interval draws a dilation d uniformly from the powers of two 2, 4, ...,
    max_dilation that leave room for min_interval_length points, then a point count
    L uniformly from [min_interval_length, min(max_interval_prop * m, (m - 1) // d +
    1)], then a start so the span (L - 1) d + 1 fits. Returns (start, end, d)
    tuples with ``series[start:end:d]`` giving the L points; an empty list if no
    dilation of 2 or more fits.
    """
    min_l = min_interval_length
    dils = [
        2**k
        for k in range(1, int(np.log2(max(max_dilation, 1))) + 1)
        if 2**k >= min_dilation and (min_l - 1) * 2**k + 1 <= m
    ]
    if not dils:
        return []
    max_l = max(min_l, int(max_interval_prop * m))
    intervals = []
    for _ in range(n):
        d = dils[rng.randint(len(dils))]
        top = min(max_l, (m - 1) // d + 1)
        length = rng.randint(min_l, top + 1) if top > min_l else min_l
        span = (length - 1) * d + 1
        start = rng.randint(0, m - span + 1)
        intervals.append((start, start + span, d))
    return intervals


def located_dilated_intervals(
    m, n, rng, min_interval_length=3, max_interval_prop=0.5
):
    """Dilated intervals with the dilation drawn after the location.

    Each interval first takes a start, end and point count L by the DrCIF rule (as
    the contiguous intervals). A coin flip then anchors it at its start, spreading
    right, or at its end, spreading left (as DrCIF's own coin flip, so coverage is
    not skewed to one side), and a dilation is drawn uniformly from the integers 2
    to the largest that keeps all L points in the series from that anchor, with no
    cap. An interval with no room for a dilation of 2 stays contiguous. Returns
    (start, end, dilation) tuples.
    """
    intervals = []
    for start, end, _ in drcif_random_intervals(
        m, n, rng, min_interval_length, max_interval_prop, False
    ):
        length = end - start
        right = rng.random() < 0.5
        room = (m - 1 - start) if right else (end - 1)
        d_max = room // (length - 1) if length > 1 else 1
        if d_max >= 2:
            d = rng.randint(2, d_max + 1)
            span = (length - 1) * d + 1
            if right:
                end = start + span
            else:
                start = end - span
        else:
            d = 1
        intervals.append((start, end, d))
    return intervals


def uniform_position(m, length, dilation, rng, min_interval_length=3):
    """Place an interval of ``length`` points at stride ``dilation`` uniformly.

    The first point is drawn uniformly from ``-(span - 1)`` to ``m - 1`` (span is
    ``(length - 1) * dilation + 1``) and the points outside the series dropped, so
    for a given length and dilation every time point is covered with equal
    probability. Intervals left with fewer than ``min_interval_length`` points
    are pushed back inside against the nearer edge. Returns (start, end,
    dilation), with ``series[start:end:dilation]`` the points.
    """
    span = (length - 1) * dilation + 1
    s = rng.randint(-(span - 1), m)
    k0 = -(s // dilation) if s < 0 else 0  # first point index at or after 0
    k1 = min(length - 1, (m - 1 - s) // dilation)
    n = k1 - k0 + 1
    if n >= min_interval_length:
        start = s + k0 * dilation
    else:
        n = min(min_interval_length, length)
        start = 0 if s < 0 else m - ((n - 1) * dilation + 1)
    return (start, start + (n - 1) * dilation + 1, dilation)


def dyadic_partitions(m, min_interval_length=3, max_depth=4):
    """PULSAR-style fixed dyadic partitions, depths 1 to max_depth, no half shift.

    Depth d tiles the series with 2**d equal-width intervals (the last absorbs the
    remainder). Depth 0, the whole series, is left to ``whole_series``. Stops when
    intervals would be shorter than min_interval_length. Returns (start, end, 1).
    """
    intervals = []
    for d in range(1, max_depth + 1):
        k = 2**d
        if m // k < min_interval_length:
            break
        edges = [i * m // k for i in range(k)] + [m]
        intervals += [(edges[i], edges[i + 1], 1) for i in range(k)]
    return intervals


def rdst_fixed_intervals(m, n, rng, fixed_lengths=(9, 16, 32)):
    """RDST/WEASEL-style fixed-length intervals with log-uniform dilation.

    Instead of drawing a random length, each interval takes a point count from
    a small fixed set (``fixed_lengths``, chosen uniformly at random) and a
    dilation drawn LOG-UNIFORMLY in ``[1, d_max]`` where
    ``d_max = (m - 1) // (L - 1)`` — the RDST dilation distribution, spreading
    dilations across scales (1, 2, 4, 8, ...) rather than favouring d=1. This
    decouples the point count (feature quality) from the receptive field
    (dilation), as RDST and WEASEL-D do. The interval keeps its ``L`` points,
    sampled at stride ``d`` over a span of ``(L - 1) * d + 1``.

    Returns a list of ``n`` (start, end, dilation) tuples.
    """
    lengths = [L for L in fixed_lengths if 2 <= L <= m] or [min(max(fixed_lengths), m)]
    intervals = []
    for _ in range(n):
        length = int(rng.choice(lengths))
        d_max = max(1, (m - 1) // (length - 1))
        if d_max > 1:
            # log-uniform dilation: d = floor(2 ** U(0, log2(d_max)))
            d = int(np.floor(2 ** rng.uniform(0, np.log2(d_max))))
            d = max(1, min(d, d_max))
        else:
            d = 1
        span = (length - 1) * d + 1
        start = rng.randint(0, m - span + 1)
        intervals.append((start, start + span, d))
    return intervals


class SharedIntervalTransform:
    """Fixed-interval DrCIF feature pool transform, computed once and shared.

    Parameters
    ----------
    features : "drcif29" or "union35", default="drcif29"
        Per-interval attribute pool: the 29 DrCIF attributes (22 catch22 + 7
        summary stats), or those plus the six quantile features.
    interval_scheme : "dyadic" or "random", default="dyadic"
        "dyadic" uses the deterministic QUANT-style grid. "random" draws the
        same number of intervals per representation as the dyadic grid would
        contain, using DrCIF's interval generation rule (50/50 start/end
        anchor, length in [min, 0.5 * m]), seeded by random_state.
    min_interval_length : int, default=3
        Minimum interval length for both schemes.
    max_depth : int, default=6
        Maximum dyadic depth (also sets the interval count for "random").
    max_interval_prop : float, default=0.5
        Maximum interval length as a proportion of the series length, used by
        the "random" scheme (DrCIF's default is 0.5).
    banded : bool, default=False
        If True, each interval computes only the catch22 features whose length
        threshold (CATCH22_LENGTH_THRESHOLDS) it clears; summary and quantile
        stats are always computed. Longer intervals therefore contribute more
        catch22 columns than short ones, cutting cost and avoiding degenerate
        feature values on short intervals.
    dilation : bool, default=False
        Only used by the "random" scheme. If True, each interval draws a random
        dilation scaled to its length (stride sampling of its points, spanning
        up to the whole series), adding a multi-scale view at no extra feature
        cost. Length gating and feature counts use the interval's point count,
        not its dilated span.
    feature_thresholds : dict or None, default=None
        Override the per-feature length thresholds used when banded. If None,
        CATCH22_LENGTH_THRESHOLDS is used.
    random_state : int, RandomState instance or None, default=None
        Only used by the "random" interval scheme.

    Attributes
    ----------
    intervals_ : list of list of (start, end, dilation)
        The fixed interval set per representation; the interval's points are
        ``series[start:end:dilation]`` (dilation is 1 unless dilation is on).
    column_meta_ : list of tuple
        One entry per output column: (rep_index, interval_index, start, end,
        length, kind, name), where length is the interval's point count, kind
        is "catch22"/"summary"/"quantile" and name is the feature/stat name.
        Univariate layout; used for the importance-by-length validation.
    n_features_ : int
        Number of output columns.
    """

    def __init__(
        self,
        features="drcif29",
        interval_scheme="dyadic",
        min_interval_length=3,
        max_depth=6,
        max_interval_prop=0.5,
        banded=False,
        dilation=False,
        representations=("base", "diff1", "periodogram"),
        fixed_lengths=(9, 16, 32),
        feature_thresholds=None,
        whole_series=False,
        dilated_intervals=False,
        max_dilation=16,
        wide_dilated_intervals=False,
        dyadic_partitions=False,
        partition_depth=4,
        local_series=0,
        local_intervals=32,
        length_floor=None,
        uniform_positions=False,
        dilation_scheme="pulsar",
        exclude_features=(),
        interval_multiplier=1,
        random_state=None,
    ):
        self.interval_multiplier = interval_multiplier
        self.exclude_features = tuple(exclude_features)
        self.dilation_scheme = dilation_scheme
        self.length_floor = length_floor
        self.uniform_positions = uniform_positions
        self.local_series = local_series
        self.local_intervals = local_intervals
        self.whole_series = whole_series
        self.wide_dilated_intervals = wide_dilated_intervals
        self.dyadic_partitions = dyadic_partitions
        self.partition_depth = partition_depth
        self.dilated_intervals = dilated_intervals
        self.max_dilation = max_dilation
        if features not in ("drcif29", "union35", "minimal"):
            raise ValueError(f"Unknown features input: {features}")
        if interval_scheme not in ("dyadic", "random", "fixed"):
            raise ValueError(f"Unknown interval_scheme input: {interval_scheme}")
        valid_reps = (
            "base",
            "diff1",
            "diff2",
            "periodogram",
            "hilbert",
            "hlocal",
            "ar",
            "fftre",
            "fftim",
            "arres",
        )
        for rep in representations:
            if rep not in valid_reps:
                raise ValueError(
                    f"Unknown representation '{rep}', valid: {valid_reps}"
                )
        self.features = features
        self.interval_scheme = interval_scheme
        self.min_interval_length = min_interval_length
        self.max_depth = max_depth
        self.max_interval_prop = max_interval_prop
        self.banded = banded
        self.dilation = dilation
        self.representations = tuple(representations)
        self.fixed_lengths = tuple(fixed_lengths)
        self.feature_thresholds = (
            CATCH22_LENGTH_THRESHOLDS if feature_thresholds is None
            else feature_thresholds
        )
        self.random_state = random_state

        if features == "drcif29":
            self._stat_funcs = _STAT_FUNCS_29
            self._catch22_names = feature_names
        elif features == "union35":
            self._stat_funcs = _STAT_FUNCS_35
            self._catch22_names = feature_names
        else:  # "minimal": 5 cheap-high-value catch22 + 7 summary + 2 PULSAR stats
            self._stat_funcs = _STAT_FUNCS_MINIMAL
            self._catch22_names = MINIMAL_CATCH22
        if self.exclude_features:
            # feature ablation: drop named summary stats / catch22 features
            known = {f.__name__ for f in self._stat_funcs} | set(self._catch22_names)
            unknown = set(self.exclude_features) - known
            if unknown:
                raise ValueError(f"Unknown features to exclude: {sorted(unknown)}")
            self._stat_funcs = [
                f for f in self._stat_funcs if f.__name__ not in self.exclude_features
            ]
            self._catch22_names = [
                f for f in self._catch22_names if f not in self.exclude_features
            ]
        self._stat_names = [f.__name__ for f in self._stat_funcs]
        self._c22_cache = {}
        self._periodogram = (
            PeriodogramTransformer() if "periodogram" in self.representations
            else None
        )

    def _eligible_catch22(self, length):
        """catch22 feature names computable at this interval length."""
        if not self.banded:
            return self._catch22_names
        return [
            f for f in self._catch22_names if length >= self.feature_thresholds[f]
        ]

    def _catch22_for(self, eligible):
        """Cached Catch22 transformer for a given eligible-feature tuple."""
        key = tuple(eligible)
        tr = self._c22_cache.get(key)
        if tr is None:
            tr = Catch22(features=list(eligible), outlier_norm=True)
            self._c22_cache[key] = tr
        return tr

    def fit(self, X):
        """Fix the interval sets and column layout from the training shape."""
        self.local_specs_ = []
        reps = self._representations(X, fit_periodogram=True)
        rng = check_random_state(self.random_state)
        n_base = len(reps)
        if self.local_series > 0:
            # receptive fields: sample (window, dilation, statistic) triples per
            # base representation from PULSAR's grid, from their own generator
            rng_local = (
                np.random.RandomState((self.random_state + 104729) % (2**32))
                if isinstance(self.random_state, (int, np.integer))
                else check_random_state(self.random_state)
            )
            self.local_specs_ = sample_local_specs(
                [rep.shape[2] for rep in reps],
                self.local_series,
                rng_local,
                min_positions=2 * self.min_interval_length,
            )
            reps = reps + local_statistic_series(reps, self.local_specs_)
        rng_dilated = (
            np.random.RandomState((self.random_state + 7919) % (2**32))
            if isinstance(self.random_state, (int, np.integer))
            else check_random_state(self.random_state)
        )
        rng_wide = (
            np.random.RandomState((self.random_state + 15485863) % (2**32))
            if isinstance(self.random_state, (int, np.integer))
            else check_random_state(self.random_state)
        )
        n_channels = X.shape[1]

        self.intervals_ = []
        for r, rep in enumerate(reps):
            m = rep.shape[2]
            if r >= n_base:
                # a local-statistic series: fewer random intervals plus the whole
                # series (PULSAR pools every response map over the whole series)
                self.intervals_.append(
                    drcif_random_intervals(
                        m,
                        self.local_intervals,
                        rng_local,
                        self.min_interval_length,
                        self.max_interval_prop,
                        False,
                    )
                    + [(0, m, 1)]
                )
                continue
            dyadic = dyadic_intervals(m, self.min_interval_length, self.max_depth)
            # random and dilated interval count: the dyadic grid size, times
            # interval_multiplier (oversampling for supervised interval pruning)
            n_random = len(dyadic) * int(self.interval_multiplier)
            # shortest random/dilated interval: min_interval_length, or the length
            # floor capped at max_interval_prop of the representation so short
            # series keep their intervals; the count stays set by the dyadic grid
            min_len = self.min_interval_length
            if self.length_floor is not None:
                min_len = max(
                    min_len, min(self.length_floor, int(self.max_interval_prop * m))
                )
            if self.interval_scheme == "dyadic":
                # normalise to (start, end, dilation=1)
                self.intervals_.append([(s, e, 1) for s, e in dyadic])
            elif self.interval_scheme == "fixed":
                # RDST/WEASEL-style: fixed point-counts + log-uniform dilation,
                # count matched to the dyadic grid
                self.intervals_.append(
                    rdst_fixed_intervals(m, len(dyadic), rng, self.fixed_lengths)
                )
            else:
                # DrCIF's random interval model, matched in count to the dyadic
                # grid so the only variable versus the dyadic scheme is how
                # interval positions and lengths are chosen (plus dilation)
                self.intervals_.append(
                    drcif_random_intervals(
                        m,
                        n_random,
                        rng,
                        min_len,
                        self.max_interval_prop,
                        self.dilation,
                    )
                )
            if self.whole_series:
                # one extra interval over the whole representation, drawn after the
                # random ones so they are unchanged (random intervals stop at
                # max_interval_prop, so the whole series is otherwise never seen)
                self.intervals_[-1] = list(self.intervals_[-1]) + [(0, m, 1)]
            if self.dilated_intervals:
                # an extra set of dilated intervals, as many as the contiguous ones,
                # from a separate generator so the contiguous intervals are unchanged
                if self.dilation_scheme == "located":
                    extra = located_dilated_intervals(
                        m, n_random, rng_dilated, min_len, self.max_interval_prop
                    )
                else:
                    extra = dilated_intervals(
                        m,
                        n_random,
                        rng_dilated,
                        min_len,
                        self.max_interval_prop,
                        self.max_dilation,
                    )
                self.intervals_[-1] = list(self.intervals_[-1]) + extra
            if self.wide_dilated_intervals:
                # a further set with dilations above max_dilation (up to 8x), from
                # its own generator; empty for series too short for any of them
                self.intervals_[-1] = list(self.intervals_[-1]) + dilated_intervals(
                    m,
                    len(dyadic),
                    rng_wide,
                    self.min_interval_length,
                    self.max_interval_prop,
                    8 * self.max_dilation,
                    min_dilation=2 * self.max_dilation,
                )
            if self.dyadic_partitions:
                # fixed aligned partitions, as PULSAR pools over (no randomness)
                self.intervals_[-1] = list(self.intervals_[-1]) + dyadic_partitions(
                    m, self.min_interval_length, self.partition_depth
                )

        if self.uniform_positions:
            # keep each random/dilated interval's point count and dilation, redraw
            # its position so every time point is equally likely to be covered
            # (whole-series and local-statistic intervals are left alone)
            rng_pos = (
                np.random.RandomState((self.random_state + 31337) % (2**32))
                if isinstance(self.random_state, (int, np.integer))
                else check_random_state(self.random_state)
            )
            for r in range(n_base):
                m = reps[r].shape[2]
                self.intervals_[r] = [
                    iv
                    if (iv[0], iv[1]) == (0, m) and iv[2] == 1
                    else uniform_position(
                        m, len(range(*iv)), iv[2], rng_pos, self.min_interval_length
                    )
                    for iv in self.intervals_[r]
                ]

        # column layout (univariate mapping): catch22 (eligible) then stats,
        # per interval, per representation. length is the interval point count.
        self.column_meta_ = []
        for r, intervals in enumerate(self.intervals_):
            for iv, (s, e, d) in enumerate(intervals):
                length = len(range(s, e, d))
                for ch in range(n_channels):
                    for name in self._eligible_catch22(length):
                        self.column_meta_.append((r, iv, s, e, length, "catch22", name))
                for ch in range(n_channels):
                    for name in self._stat_names:
                        kind = "quantile" if "quantile" in name else "summary"
                        self.column_meta_.append((r, iv, s, e, length, kind, name))
        self.n_features_ = len(self.column_meta_)
        return self

    def restrict_intervals(self, keep):
        """Keep only the given intervals; returns the kept old column indices.

        ``keep`` is a set of (representation_index, interval_index) pairs. The
        interval lists and column layout are filtered in place (order kept), so
        transform only computes the kept intervals. The returned array gives, for
        each new column, its index in the old layout.
        """
        old_cols = np.array(
            [j for j, meta in enumerate(self.column_meta_) if (meta[0], meta[1]) in keep],
            dtype=np.intp,
        )
        new_index = {}
        for r, intervals in enumerate(self.intervals_):
            kept = [i for i in range(len(intervals)) if (r, i) in keep]
            for new_i, old_i in enumerate(kept):
                new_index[(r, old_i)] = new_i
            self.intervals_[r] = [intervals[i] for i in kept]
        self.column_meta_ = [
            (m[0], new_index[(m[0], m[1])]) + tuple(m[2:])
            for m in (self.column_meta_[j] for j in old_cols)
        ]
        self.n_features_ = len(self.column_meta_)
        return old_cols

    def transform(self, X):
        """Compute the shared feature matrix, float32, NaN/inf replaced by 0."""
        reps = self._representations(X, fit_periodogram=False)
        if getattr(self, "local_specs_", None):
            reps = reps + local_statistic_series(reps, self.local_specs_)

        cols = []
        for rep, intervals in zip(reps, self.intervals_):
            for s, e, d in intervals:
                # contiguous copy only needed for a dilated (strided) slice;
                # a contiguous slice (d==1) is passed as a view
                sl = rep[:, :, s:e:d]
                if d > 1:
                    sl = np.ascontiguousarray(sl)
                eligible = self._eligible_catch22(sl.shape[2])
                if eligible:
                    cols.append(self._catch22_for(eligible).fit_transform(sl))
                for ch in range(rep.shape[1]):
                    rows = np.ascontiguousarray(sl[:, ch, :])
                    for f in self._stat_funcs:
                        cols.append(f(rows).reshape(-1, 1))

        Xt = np.hstack(cols).astype(np.float32)
        return np.nan_to_num(Xt, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def _representations(self, X, fit_periodogram):
        X = np.asarray(X, dtype=np.float64)
        reps = []
        for name in self.representations:
            if name == "base":
                reps.append(X)
            elif name == "diff1":
                reps.append(first_order_differences_3d(X))
            elif name == "diff2":
                reps.append(
                    first_order_differences_3d(first_order_differences_3d(X))
                )
            elif name == "hilbert":
                reps.append(hilbert_transform_3d(X))
            elif name == "hlocal":
                reps.append(local_hilbert_3d(X))
            elif name == "ar":
                reps.append(ar_coefficients_3d(X))
            elif name == "arres":
                # one-step residuals of an AR model fitted to each series
                # (aeon ARForecaster defaults: Burg, order by AIC)
                from tsml_eval._wip.classification._ar_vendored import (
                    ar_residuals_3d,
                )

                reps.append(ar_residuals_3d(X))
            elif name == "fftre":
                # real part of the FFT (unpadded, m // 2 + 1 coefficients): unlike
                # the periodogram (|FFT|), the real and imaginary parts keep phase
                reps.append(np.ascontiguousarray(np.fft.rfft(X, axis=-1).real))
            elif name == "fftim":
                reps.append(np.ascontiguousarray(np.fft.rfft(X, axis=-1).imag))
            elif name == "periodogram":
                per = (
                    self._periodogram.fit_transform(X)
                    if fit_periodogram
                    else self._periodogram.transform(X)
                )
                reps.append(np.asarray(per))
        return reps


PULSAR_WINDOWS = (7, 9, 11)
PULSAR_STATISTICS = ("mean", "stdev", "slope", "min", "max", "iqr", "median")


def sample_local_specs(lengths, k, rng, min_positions=6, max_dilation=16):
    """Sample k PULSAR receptive fields per representation, without replacement.

    Candidates are PULSAR's (window, power-of-two dilation) configurations for each
    representation length, crossed with its seven local statistics, keeping those
    whose response map has at least min_positions positions. Returns a list of
    (representation_index, window, dilation, statistic) tuples.
    """
    from tsml_eval._wip.classification._pulsar import (
        _generate_interval_configurations,
    )

    specs = []
    for r, m in enumerate(lengths):
        candidates = [
            (r, w, d, stat)
            for w, d in _generate_interval_configurations(
                m, PULSAR_WINDOWS, max_dilation
            )
            if m - (w - 1) * d >= min_positions
            for stat in PULSAR_STATISTICS
        ]
        if not candidates:
            continue
        chosen = rng.choice(len(candidates), min(k, len(candidates)), replace=False)
        specs += [candidates[i] for i in sorted(chosen)]
    return specs


def local_statistic_series(reps, specs):
    """PULSAR response maps: one local statistic over a sliding dilated window.

    For each (representation_index, window, dilation, statistic) spec, the series
    of that statistic at every valid window position, per channel, using PULSAR's
    own code. Returns a list of 3D arrays (n_cases, n_channels, n_positions).
    """
    from tsml_eval._wip.classification._pulsar import _response_map

    out = []
    for r, w, d, stat in specs:
        rep = np.asarray(reps[r], dtype=np.float32)
        chans = [
            _response_map(np.ascontiguousarray(rep[:, c, :]), w, d, (stat,))
            for c in range(rep.shape[1])
        ]
        out.append(np.concatenate(chans, axis=1).astype(np.float64))
    return out


def hilbert_transform_3d(X):
    """-H(x) along the last axis: every frequency shifted by 90 degrees.

    The sign convention of KG-MTP, as in Faouzi and Bagnall, "Which input
    representations help time series classifiers, and why?" (MLJ, under review),
    where the Hilbert transform is the one added representation that improved all
    six algorithms studied.
    """
    return -np.imag(_analytic_signal(np.asarray(X, dtype=np.float64), axis=-1))


def local_hilbert_3d(X, half_width=16):
    """Local Hilbert filter: 2/(pi n) for odd |n| <= half_width, Hamming-windowed.

    A band-pass 90-degree shift without the whole-series kernel, applied to the
    edge-padded series so the output keeps the input length. The 33-tap filter of
    Faouzi and Bagnall beat the full transform for QUANT (+1.68 against +0.53 points
    over the raw series) and WEASEL 2.0; sign as hilbert_transform_3d.
    """
    X = np.asarray(X, dtype=np.float64)
    n = np.arange(-half_width, half_width + 1)
    kernel = np.zeros(n.size)
    odd = n % 2 != 0
    kernel[odd] = 2.0 / (np.pi * n[odd])
    kernel *= np.hamming(n.size)
    padded = np.pad(X, ((0, 0), (0, 0), (half_width, half_width)), mode="edge")
    # y[t] = sum_n kernel[n] x[t - n], a true convolution, then the -H sign
    windows = sliding_window_view(padded, n.size, axis=2)[:, :, : X.shape[2], :]
    return -(windows @ kernel[::-1])


def _pulsar_ar_order(X):
    """PULSAR's (and R-STSF's) AR order, 12 (m / 100) ** 0.25."""
    return int(12 * (X.shape[-1] / 100.0) ** 0.25)


def ar_coefficients_3d(X):
    """Per-case AR coefficients as a short series, as in PULSAR and R-STSF.

    Each case and channel is replaced by the coefficients of its own AR model
    (aeon's ARCoefficientTransformer, Burg), of order 12 (m / 100) ** 0.25, so a
    length-150 series becomes 13 values. Unlike the pooled AR residuals of FIRE2,
    the model is fitted to each case separately.
    """
    from aeon.transformations.collection import ARCoefficientTransformer

    return np.asarray(
        ARCoefficientTransformer(
            order=_pulsar_ar_order, replace_nan=True
        ).fit_transform(np.asarray(X, dtype=np.float64)),
        dtype=np.float64,
    )
