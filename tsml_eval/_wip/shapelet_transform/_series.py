"""Fill missing values and extend short cases, as the STRIDER experiments did."""

__all__ = ["fill_missing", "pad_short"]

import numpy as np


def fill_missing(X):
    """Interpolate over missing values within each channel of each case.

    Values before the first or after the last observed one take that value, and a
    channel with nothing observed becomes zero. X is returned as it is when nothing is
    missing, and is never changed.
    """
    rows = [i for i, case in enumerate(X) if np.isnan(case).any()]
    if not rows:
        return X
    X = X.copy() if isinstance(X, np.ndarray) else list(X)
    for i in rows:
        X[i] = X[i].copy()
        for series in X[i]:
            missing = np.isnan(series)
            if missing.any():
                seen = np.flatnonzero(~missing)
                series[missing] = (
                    np.interp(np.flatnonzero(missing), seen, series[seen])
                    if seen.size
                    else 0.0
                )
    return X


def pad_short(X, length):
    """Repeat the last value of cases shorter than the shortest training case."""
    if min(case.shape[1] for case in X) >= length:
        return X
    return [
        np.pad(case, ((0, 0), (0, max(0, length - case.shape[1]))), mode="edge")
        for case in X
    ]
