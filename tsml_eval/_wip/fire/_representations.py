"""Series representations for FIRE.

Every representation maps a collection ``(n_cases, n_channels, n_timepoints)`` to
another 3D collection, possibly of a different length, on which intervals are drawn.
Only ``resid`` learns anything from the training data (its AR model); the others are
fixed transforms of each series.

Short names, used to configure FIRE:

- ``base``: the series itself.
- ``diff1``: first differences.
- ``pgram``: periodogram, as DrCIF computes it: the series padded to the next power
  of two, magnitude of the FFT, first half.
- ``henv``: Hilbert envelope, the magnitude of the analytic signal of the series with
  its mean removed.
- ``hfreq``: Hilbert instantaneous frequency, the differenced unwrapped phase of the
  same analytic signal, in cycles per sample.
- ``resid``: one-step residuals of a single AR model per channel, fitted once to the
  concatenated training series of that channel (one long series) with Burg's method
  and the order chosen by AIC.
"""

__maintainer__ = ["TonyBagnall"]
__all__ = ["REPRESENTATIONS", "make_representation"]

import numpy as np
from numba import njit
from scipy.signal import hilbert

from tsml_eval._wip.fire._ar import _fit_ar


class _Representation:
    """A fixed transform; subclasses override ``_transform``."""

    def fit(self, X, rng=None):
        return self

    def transform(self, X):
        return np.ascontiguousarray(self._transform(np.asarray(X, dtype=np.float64)))

    def fit_transform(self, X, rng=None):
        return self.fit(X, rng).transform(X)


class Base(_Representation):
    def _transform(self, X):
        return X


class Diff1(_Representation):
    def _transform(self, X):
        return np.diff(X, axis=2)


class Periodogram(_Representation):
    def _transform(self, X):
        m = X.shape[2]
        size = 1 << int(np.ceil(np.log2(max(m, 2))))
        return np.abs(np.fft.fft(X, n=size, axis=2))[:, :, : size // 2]


def _analytic(X):
    return hilbert(X - X.mean(axis=2, keepdims=True), axis=2)


class HilbertEnvelope(_Representation):
    def _transform(self, X):
        return np.abs(_analytic(X))


class HilbertFrequency(_Representation):
    def _transform(self, X):
        phase = np.unwrap(np.angle(_analytic(X)), axis=2)
        return np.diff(phase, axis=2) / (2 * np.pi)


@njit(cache=True)
def _ar_residuals(X, intercept, coef):
    """One-step residuals x_t - c - sum_i phi_i x_{t-i} for t >= p, per case."""
    n, m = X.shape
    p = coef.shape[0]
    out = np.empty((n, m - p))
    for i in range(n):
        for t in range(p, m):
            pred = intercept
            for k in range(p):
                pred += coef[k] * X[i, t - 1 - k]
            out[i, t - p] = X[i, t] - pred
    return out


class ARResiduals(_Representation):
    """Residuals of one AR model per channel fitted to the concatenated train series.

    Parameters
    ----------
    max_p : int or None, default=None
        Largest order considered by AIC. None uses ARForecaster's default,
        ``10 log10(N)`` for N concatenated points, capped here at a quarter of the
        series length so every case keeps at least three quarters of its points.
    max_fit_points : int, default=1_000_000
        If the concatenated training series is longer, the AR model is fitted to a
        random subset of whole cases holding about this many points.
    """

    def __init__(self, max_p=None, max_fit_points=1_000_000):
        self.max_p = max_p
        self.max_fit_points = max_fit_points

    def fit(self, X, rng=None):
        X = np.asarray(X, dtype=np.float64)
        n, c, m = X.shape
        rng = np.random.default_rng(rng)
        cases = np.arange(n)
        if n * m > self.max_fit_points:
            keep = max(1, self.max_fit_points // m)
            cases = np.sort(rng.choice(n, size=keep, replace=False))
        cap = max(1, m // 4)
        self.models_ = []
        for ch in range(c):
            y = np.ascontiguousarray(X[cases, ch, :].ravel())
            N = y.shape[0]
            max_p = int(np.floor(10 * np.log10(N))) if self.max_p is None else self.max_p
            max_p = max(1, min(max_p, cap, N - 1))
            order, intercept, coef, _, _ = _fit_ar(y, -1, max_p, 0, 0)
            self.models_.append((float(intercept), np.ascontiguousarray(coef)))
        # one common length across channels: drop the largest order from every case
        self.p_ = max(len(coef) for _, coef in self.models_)
        return self

    def _transform(self, X):
        n, c, m = X.shape
        out = np.empty((n, c, m - self.p_))
        for ch, (intercept, coef) in enumerate(self.models_):
            r = _ar_residuals(np.ascontiguousarray(X[:, ch, :]), intercept, coef)
            out[:, ch, :] = r[:, r.shape[1] - (m - self.p_) :]
        return out


REPRESENTATIONS = {
    "base": Base,
    "diff1": Diff1,
    "pgram": Periodogram,
    "henv": HilbertEnvelope,
    "hfreq": HilbertFrequency,
    "resid": ARResiduals,
}


def make_representation(name):
    """Return a new, unfitted representation from its short name."""
    if name not in REPRESENTATIONS:
        raise ValueError(f"Unknown representation {name!r}, valid: {list(REPRESENTATIONS)}")
    return REPRESENTATIONS[name]()
