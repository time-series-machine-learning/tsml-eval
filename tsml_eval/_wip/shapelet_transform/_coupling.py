"""Sliding coupling series and global tangent-space covariance features (COVARIANCE.md)."""

import numpy as np
from numba import njit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.covariance import oas


def sample_coupling_spec(n_channels, ref_length, seed, max_pairs=None):
    """Sample distinct raw channel pairs and log-uniform window lengths once at fit.

    Returns (pairs, windows) as int64 arrays of shapes (P, 2) and (P,).
    For univariate inputs (n_channels < 2) both arrays are empty so univariate
    STRIDE is unchanged.
    """
    if n_channels < 2:
        return np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.int64)
    total_pairs = n_channels * (n_channels - 1) // 2
    cap = n_channels if max_pairs is None else int(max_pairs)
    n_pairs = min(max(0, cap), total_pairs)
    if n_pairs == 0:
        return np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.int64)
    # Dedicated stream so coupling specs stay independent of existing streams.
    rng = np.random.default_rng([int(seed), 9])
    if n_channels <= 512:
        a_idx, b_idx = np.triu_indices(n_channels, k=1)
        chosen = rng.choice(total_pairs, size=n_pairs, replace=False)
        pairs = np.column_stack((a_idx[chosen], b_idx[chosen])).astype(np.int64)
    else:
        seen = set()
        pair_list = []
        while len(pair_list) < n_pairs:
            a = int(rng.integers(n_channels))
            b = int(rng.integers(n_channels - 1))
            if b >= a:
                b += 1
            pair = (a, b) if a < b else (b, a)
            if pair not in seen:
                seen.add(pair)
                pair_list.append(pair)
        pairs = np.asarray(pair_list, dtype=np.int64)
    ref = max(2, int(ref_length))
    w_min = max(2, min(ref, max(8, ref // 64)))
    w_max = max(w_min, ref // 4)
    if w_min == w_max:
        windows = np.full(n_pairs, w_min, dtype=np.int64)
    else:
        log_w = rng.uniform(np.log(w_min), np.log(w_max), size=n_pairs)
        windows = np.clip(np.rint(np.exp(log_w)).astype(np.int64), w_min, w_max)
    return pairs, windows


@njit(cache=True)
def _sliding_coupling_case(x, pairs, windows, covariance_mode):
    """O(m) centred sliding correlation or covariance via shifted prefix sums."""
    p = pairs.shape[0]
    m = x.shape[1]
    out = np.zeros((p, m), dtype=np.float64)
    if p == 0 or m < 2:
        return out
    sa = np.empty(m + 1, dtype=np.float64)
    sb = np.empty(m + 1, dtype=np.float64)
    sa2 = np.empty(m + 1, dtype=np.float64)
    sb2 = np.empty(m + 1, dtype=np.float64)
    sab = np.empty(m + 1, dtype=np.float64)
    for idx in range(p):
        a = pairs[idx, 0]
        b = pairs[idx, 1]
        w = windows[idx]
        if w > m:
            w = m
        if w < 2:
            continue
        ma = 0.0
        mb = 0.0
        for t in range(m):
            ma += x[a, t]
            mb += x[b, t]
        ma /= m
        mb /= m
        # Scale-normalise in correlation mode for scale invariance (e.g. V vs uV)
        # and to avoid underflow/cancellation in the variance guard.
        inv_sa = 1.0
        inv_sb = 1.0
        if not covariance_mode:
            va = 0.0
            vb = 0.0
            for t in range(m):
                da = x[a, t] - ma
                db = x[b, t] - mb
                va += da * da
                vb += db * db
            if va <= 0.0 or vb <= 0.0:
                continue
            inv_sa = 1.0 / np.sqrt(va / m)
            inv_sb = 1.0 / np.sqrt(vb / m)
        sa[0] = 0.0
        sb[0] = 0.0
        sa2[0] = 0.0
        sb2[0] = 0.0
        sab[0] = 0.0
        for t in range(m):
            ua = (x[a, t] - ma) * inv_sa
            ub = (x[b, t] - mb) * inv_sb
            sa[t + 1] = sa[t] + ua
            sb[t + 1] = sb[t] + ub
            sa2[t + 1] = sa2[t] + ua * ua
            sb2[t + 1] = sb2[t] + ub * ub
            sab[t + 1] = sab[t] + ua * ub
        left = w // 2
        right = w - left
        for t in range(m):
            lo = t - left
            if lo < 0:
                lo = 0
            hi = t + right
            if hi > m:
                hi = m
            cnt = hi - lo
            if cnt < 2:
                out[idx, t] = 0.0
                continue
            sum_a = sa[hi] - sa[lo]
            sum_b = sb[hi] - sb[lo]
            sum_ab = sab[hi] - sab[lo]
            cov = sum_ab - (sum_a * sum_b) / cnt
            if covariance_mode:
                out[idx, t] = cov / cnt
            else:
                sum_a2 = sa2[hi] - sa2[lo]
                sum_b2 = sb2[hi] - sb2[lo]
                var_a = sum_a2 - (sum_a * sum_a) / cnt
                var_b = sum_b2 - (sum_b * sum_b) / cnt
                if var_a <= 1e-12 * cnt or var_b <= 1e-12 * cnt:
                    out[idx, t] = 0.0
                else:
                    val = cov / np.sqrt(var_a * var_b)
                    if val > 1.0:
                        val = 1.0
                    elif val < -1.0:
                        val = -1.0
                    out[idx, t] = val
    return out


def compute_coupling_series(X, pairs, windows, measure="correlation"):
    """Compute sliding coupling channels for every case in X (ndarray or list)."""
    if measure not in ("correlation", "covariance"):
        raise ValueError("measure must be 'correlation' or 'covariance'")
    pairs_arr = np.ascontiguousarray(pairs, dtype=np.int64)
    windows_arr = np.ascontiguousarray(windows, dtype=np.int64)
    cov_mode = measure == "covariance"
    out = [
        _sliding_coupling_case(
            np.ascontiguousarray(case, dtype=np.float64),
            pairs_arr,
            windows_arr,
            cov_mode,
        )
        for case in X
    ]
    return np.stack(out) if isinstance(X, np.ndarray) else out


def _case_spd_covariance(case):
    """OAS regularised channel covariance with strict SPD eigenvalue floor."""
    x = np.asarray(case, dtype=np.float64)
    c = x.shape[0]
    if x.shape[1] < 2:
        return np.eye(c, dtype=np.float64)
    cov, _ = oas(x.T, assume_centered=False)
    cov = np.asarray(cov, dtype=np.float64)
    if not np.isfinite(cov).all():
        cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
    cov = 0.5 * (cov + cov.T)
    scale = float(np.trace(cov)) / c
    if not np.isfinite(scale) or scale <= 1e-12:
        return np.eye(c, dtype=np.float64)
    w, v = np.linalg.eigh(cov)
    floor = 1e-6 * scale
    if w[0] < floor:
        w = np.maximum(w, floor)
        cov = (v * w) @ v.T
        cov = 0.5 * (cov + cov.T)
    return cov


class TangentSpaceFeatures(TransformerMixin, BaseEstimator):
    """Whole-case OAS covariance projected to the log-Euclidean tangent space.

    Fitted unsupervised on training cases only so test cases never leak into
    the reference mean. Uses closed-form log-Euclidean geometry (no iterative
    Karcher mean) so high-channel problems (e.g. C=77 KERAAL-RTK) stay fast.
    Univariate inputs produce an empty feature matrix (n, 0).
    """

    def __init__(self, metric="logeuclid"):
        self.metric = metric

    def _covariances(self, X):
        return np.stack([_case_spd_covariance(case) for case in X], axis=0)

    def _fit_from_covs(self, covs):
        from pyriemann.tangentspace import TangentSpace

        try:
            ts = TangentSpace(metric=self.metric).fit(covs)
            self.metric_used_ = self.metric
        except Exception:
            ts = TangentSpace(metric="logeuclid").fit(covs)
            self.metric_used_ = "logeuclid"
        self.ts_ = ts
        self.n_features_out_ = self.n_channels_ * (self.n_channels_ + 1) // 2
        return ts

    def fit(self, X, y=None):
        self.n_channels_ = X[0].shape[0]
        if self.n_channels_ < 2:
            self.ts_ = None
            self.metric_used_ = "none"
            self.n_features_out_ = 0
            return self
        self._fit_from_covs(self._covariances(X))
        return self

    def fit_transform(self, X, y=None):
        self.n_channels_ = X[0].shape[0]
        if self.n_channels_ < 2:
            self.ts_ = None
            self.metric_used_ = "none"
            self.n_features_out_ = 0
            return np.empty((len(X), 0), dtype=np.float64)
        covs = self._covariances(X)
        ts = self._fit_from_covs(covs)
        feats = np.asarray(ts.transform(covs), dtype=np.float64)
        return np.nan_to_num(feats, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    def transform(self, X):
        if self.ts_ is None:
            return np.empty((len(X), 0), dtype=np.float64)
        covs = self._covariances(X)
        feats = np.asarray(self.ts_.transform(covs), dtype=np.float64)
        return np.nan_to_num(feats, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
