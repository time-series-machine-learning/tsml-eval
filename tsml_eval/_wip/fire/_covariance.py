"""Interval channel-covariance module for FIRE: interval tangent-space features.

An interval version of the EEG tangent-space classifier (TS-LR). For each random
interval and a random subset of at most ``max_channels`` channels, every case's
window is summarised by its shrinkage (OAS) covariance matrix. The matrix is mapped
to the log-Euclidean tangent space: the matrix logarithm, minus the mean matrix
logarithm of the training cases for that interval, with the upper triangle
vectorised and the off-diagonal entries scaled by sqrt(2). Each interval gives
k(k+1)/2 features for k channels.

The module can run on any FIRE representation: "cov" uses the series itself and
"cov_<rep>" the representation <rep> (for example "cov_henv", the covariance of the
Hilbert envelopes, which is amplitude-envelope coupling in EEG terms).

A full-length interval is always included, so with no more than ``max_channels``
channels the module contains whole-series tangent-space features, as in TS-LR.

Univariate series have no channel covariance, so they are first lifted by a
time-delay embedding (the augmented covariance of AUG-TANG-SVM): channel j holds the
series shifted by j * lag, for j = 0..embed_dim-1. Their covariance is the local
autocovariance structure of the window.

With an ExtraTrees head the reference subtraction changes nothing (a constant shift
per feature); it is kept so linear heads can use the same features.
"""

__maintainer__ = ["TonyBagnall"]
__all__ = ["CovarianceModule", "oas_covariances", "delay_embed"]

import numpy as np

from tsml_eval._wip.fire._representations import make_representation

_SQRT2 = np.sqrt(2.0)


def delay_embed(X, embed_dim, lag=1):
    """Lift (n, 1, m) to (n, embed_dim, m - (embed_dim - 1) * lag) by delays."""
    n, _, m = X.shape
    span = (embed_dim - 1) * lag
    if m - span < 2:
        embed_dim = max(1, (m - 2) // max(lag, 1) + 1)
        span = (embed_dim - 1) * lag
    width = m - span
    return np.stack([X[:, 0, j * lag : j * lag + width] for j in range(embed_dim)], 1)


def oas_covariances(W):
    """OAS shrinkage covariances for windows W of shape (n, k, L), as sklearn's OAS."""
    n, k, L = W.shape
    Wc = W - W.mean(axis=2, keepdims=True)
    S = np.einsum("nil,njl->nij", Wc, Wc) / L
    mu = np.trace(S, axis1=1, axis2=2) / k
    alpha = np.mean(S**2, axis=(1, 2))
    num = alpha + mu**2
    den = (L + 1) * (alpha - mu**2 / k)
    with np.errstate(divide="ignore", invalid="ignore"):
        shrink = np.where(den > 0, np.minimum(num / den, 1.0), 1.0)
    eye = np.eye(k)
    return (1 - shrink)[:, None, None] * S + (shrink * mu)[:, None, None] * eye


def _logm_spd(C, floor=1e-10):
    """Matrix logarithm of a batch of symmetric positive semi-definite matrices."""
    w, V = np.linalg.eigh(C)
    top = np.maximum(w[:, -1:], 0.0)
    w = np.maximum(w, floor * np.maximum(top, 1e-300) + 1e-300)
    return np.einsum("nij,nj,nkj->nik", V, np.log(w), V)


class CovarianceModule:
    """Random intervals x channel subsets -> log-Euclidean tangent vectors.

    Parameters
    ----------
    n_intervals : int
        Random intervals, plus one full-length interval.
    max_channels : int, default=8
        Channels per interval; all channels are used when there are no more.
    embed_dim, embed_lag : int, default=8 and 1
        Time-delay embedding for univariate input.
    representation : str, default="base"
        FIRE representation the covariances are computed on.
    min_interval_length : int or None
        Shortest interval; None uses 2 * k points for k channels so the covariance
        is estimated from at least twice as many points as dimensions.
    max_interval_prop : float
        Longest random interval as a proportion of the series length.
    """

    def __init__(
        self,
        n_intervals,
        representation="base",
        max_channels=8,
        embed_dim=8,
        embed_lag=1,
        min_interval_length=None,
        max_interval_prop=0.5,
    ):
        self.n_intervals = n_intervals
        self.representation = representation
        self.name = "cov" if representation == "base" else f"cov_{representation}"
        self._rep = make_representation(representation)
        self.max_channels = max_channels
        self.embed_dim = embed_dim
        self.embed_lag = embed_lag
        self.min_interval_length = min_interval_length
        self.max_interval_prop = max_interval_prop

    def _lift(self, X):
        X = self._rep.transform(np.asarray(X, dtype=np.float64))
        if X.shape[1] == 1:
            return delay_embed(X, self.embed_dim, self.embed_lag)
        return X

    def fit(self, X, rng):
        """Draw intervals and channel subsets, fix the references; return features."""
        self._rep.fit(X, rng)
        Z = self._lift(X)
        _, c, m = Z.shape
        k = min(c, self.max_channels)
        lo = 2 * k if self.min_interval_length is None else self.min_interval_length
        lo = min(max(lo, 2), m)
        hi = max(lo, int(self.max_interval_prop * m))
        self.intervals_ = [(0, m, np.arange(c) if c <= k else np.sort(rng.choice(c, k, replace=False)))]
        for _ in range(self.n_intervals):
            length = int(rng.integers(lo, hi + 1))
            start = int(rng.integers(0, m - length + 1))
            chans = np.arange(c) if c <= k else np.sort(rng.choice(c, k, replace=False))
            self.intervals_.append((start, start + length, chans))
        logs = [self._logs(Z, iv) for iv in self.intervals_]
        self.references_ = [L.mean(axis=0) for L in logs]
        return self._vectorise(logs)

    def _logs(self, Z, interval):
        a, b, chans = interval
        return _logm_spd(oas_covariances(Z[:, chans, a:b]))

    def _vectorise(self, logs):
        blocks = []
        for L, ref in zip(logs, self.references_):
            T = L - ref
            k = T.shape[1]
            iu = np.triu_indices(k)
            scale = np.where(iu[0] == iu[1], 1.0, _SQRT2)
            blocks.append(T[:, iu[0], iu[1]] * scale)
        return np.ascontiguousarray(np.hstack(blocks))

    def features(self, X):
        Z = self._lift(X)
        return self._vectorise([self._logs(Z, iv) for iv in self.intervals_])
