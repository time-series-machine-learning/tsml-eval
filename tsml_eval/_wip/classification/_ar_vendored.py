"""AR fitting copied from aeon's ARForecaster, for AR residual representations.

Copied unchanged from aeon branch ajb/ar-forecaster at commit 495ee9b46
(aeon/forecasting/utils/_ar.py whole, and ``_ic``/``_fit_ar`` from
aeon/forecasting/stats/_ar.py), because the clusters run released aeon. Delete and
import from aeon once ARForecaster is released. ``ar_residuals_3d`` is new.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def autocovariance(y, max_lag):
    """Sample autocovariance of a series for lags ``0..max_lag``.

    Uses the standard (biased) estimator, with the mean of the whole series and
    divisor ``n`` at every lag. Unlike estimators with a separate mean or divisor
    per lag, this guarantees a positive semi-definite autocovariance matrix, so
    the Levinson-Durbin recursion on it gives a stationary AR model.

    Parameters
    ----------
    y : np.ndarray
        One dimensional time series of length ``n``.
    max_lag : int
        Largest lag, ``0 <= max_lag < n``.

    Returns
    -------
    np.ndarray
        Array of shape ``(max_lag + 1,)``, the autocovariance at lags
        ``0, 1, ..., max_lag``.
    """
    n = y.shape[0]
    # Shift the origin first so a constant series centres to exactly zero.
    x = y - np.float64(y[0])
    x -= np.mean(x)
    r = np.zeros(max_lag + 1)
    for k in range(max_lag + 1):
        s = 0.0
        for t in range(k, n):
            s += x[t] * x[t - k]
        r[k] = s / n
    return r


@njit(cache=True)
def levinson_durbin(r, order):
    r"""Solve the Yule-Walker equations for every order up to ``order``.

    Parameters
    ----------
    r : np.ndarray
        Autocovariance at lags ``0..order`` or more.
    order : int
        Largest AR order.

    Returns
    -------
    coefs : np.ndarray
        Array of shape ``(order + 1, order)``. Row ``k`` holds the AR(k)
        coefficients :math:`\phi_1, \dots, \phi_k` in its first ``k`` entries,
        and zeros after them.
    sigma2 : np.ndarray
        Array of shape ``(order + 1,)``, the innovation variance of each order.
    pacf : np.ndarray
        Array of shape ``(order + 1,)``, the partial autocorrelations, with
        ``pacf[0] = 1``.
    """
    coefs = np.zeros((order + 1, order))
    sigma2 = np.zeros(order + 1)
    pacf = np.zeros(order + 1)
    pacf[0] = 1.0
    sigma2[0] = r[0]
    for k in range(1, order + 1):
        if sigma2[k - 1] <= 0.0:
            # Perfectly predictable at order k - 1: higher orders add nothing.
            for j in range(k - 1):
                coefs[k, j] = coefs[k - 1, j]
            continue
        acc = r[k]
        for j in range(1, k):
            acc -= coefs[k - 1, j - 1] * r[k - j]
        phi_kk = acc / sigma2[k - 1]
        for j in range(1, k):
            coefs[k, j - 1] = coefs[k - 1, j - 1] - phi_kk * coefs[k - 1, k - j - 1]
        coefs[k, k - 1] = phi_kk
        pacf[k] = phi_kk
        sigma2[k] = sigma2[k - 1] * (1.0 - phi_kk * phi_kk)
    return coefs, sigma2, pacf


@njit(cache=True)
def yule_walker(y, order):
    """Yule-Walker estimates of the AR coefficients for every order up to ``order``.

    The series is demeaned and the Levinson-Durbin recursion is run on its sample
    autocovariance (:func:`autocovariance`). This is the maximum likelihood form
    of the Yule-Walker estimator (divisor ``n`` at every lag), as in R's ``ar.yw``
    and ``statsmodels`` ``yule_walker(method="mle")``.

    Parameters
    ----------
    y : np.ndarray
        One dimensional time series of length ``n``.
    order : int
        Largest AR order, ``0 <= order < n``.

    Returns
    -------
    coefs, sigma2, pacf : np.ndarray
        As returned by :func:`levinson_durbin`.
    """
    return levinson_durbin(autocovariance(y, order), order)


@njit(cache=True)
def burg(y, order):
    r"""Burg estimates of the AR coefficients for every order up to ``order``.

    Burg's method chooses each partial autocorrelation to minimise the sum of
    the squared forward and backward prediction errors. The fitted model is
    stationary. The series is demeaned first. The coefficients match
    ``statsmodels`` ``burg`` and R's ``ar.burg`` away from the stationarity boundary.
    At the boundary, the reflection coefficient is kept in ``(-1, 1)`` and the
    fit is carried forward to higher orders.

    The innovation variance is updated as
    :math:`\sigma^2_k = \sigma^2_{k-1}(1 - \kappa_k^2)` from
    :math:`\sigma^2_0 = \sum_t (y_t - \bar{y})^2 / n`, where :math:`\kappa_k`
    is the order k partial autocorrelation. This is R's default
    (``var.method = 1``). It keeps every order on the same scale, so the
    variances can be compared by AIC. ``statsmodels`` instead divides the order
    k error sum by ``n - k``, which favours larger orders.

    Parameters
    ----------
    y : np.ndarray
        One dimensional time series of length ``n``.
    order : int
        Largest AR order, ``0 <= order < n``.

    Returns
    -------
    coefs : np.ndarray
        Array of shape ``(order + 1, order)``. Row ``k`` holds the AR(k)
        coefficients in its first ``k`` entries.
    sigma2 : np.ndarray
        Array of shape ``(order + 1,)``, the innovation variance of each order.
    pacf : np.ndarray
        Array of shape ``(order + 1,)``, the partial autocorrelations (reflection
        coefficients), with ``pacf[0] = 1``.
    """
    n = y.shape[0]
    # After stage m, f[i] and b[i] hold the order m forward error at time
    # i + m and backward error at time i, for i < n - m.
    f = np.empty(n)  # forward prediction errors
    b = np.empty(n)  # backward prediction errors
    offset = np.float64(y[0])
    for t in range(n):
        f[t] = y[t] - offset
    mean = np.mean(f)
    ss = 0.0
    for t in range(n):
        v = f[t] - mean
        f[t] = v
        b[t] = v
        ss += v * v
    coefs = np.zeros((order + 1, order))
    sigma2 = np.zeros(order + 1)
    pacf = np.zeros(order + 1)
    pacf[0] = 1.0
    sigma2[0] = ss / n
    length = n
    reflection_limit = 1.0 - np.finfo(np.float64).eps
    for m in range(1, order + 1):
        num = 0.0
        den = 0.0
        for i in range(length - 1):
            fi = f[i + 1]
            bi = b[i]
            num += fi * bi
            den += fi * fi + bi * bi
        k = 2.0 * num / den if den > 0.0 else 0.0
        at_boundary = abs(k) >= reflection_limit
        if at_boundary:
            k = np.copysign(reflection_limit, k)
        pacf[m] = k
        for j in range(1, m):
            coefs[m, j - 1] = coefs[m - 1, j - 1] - k * coefs[m - 1, m - j - 1]
        coefs[m, m - 1] = k
        sigma2[m] = sigma2[m - 1] * (1.0 - k * k)
        if at_boundary:
            # The residuals after a numerically exact fit are dominated by round-off.
            for higher in range(m + 1, order + 1):
                coefs[higher, :m] = coefs[m, :m]
                sigma2[higher] = sigma2[m]
            break
        length -= 1
        if m < order:
            for i in range(length):
                fi = f[i + 1]
                bi = b[i]
                f[i] = fi - k * bi
                b[i] = bi - k * fi
    return coefs, sigma2, pacf


@njit(cache=True, fastmath=True)
def ar_ols(y, order, start):
    r"""Least squares AR estimates, with intercept, for every order up to ``order``.

    For each ``k = 0..order``, regresses :math:`y_t` on
    :math:`1, y_{t-1}, \dots, y_{t-k}` for ``t = start, ..., n - 1``. This is the
    conditional sum of squares estimate. All orders use the same observations,
    so their residual sums of squares are comparable.

    The models are nested, so a single Cholesky factorisation of the
    cross-product matrix of ``[1, y_{t-1}, ..., y_{t-order}, y_t]`` gives the
    residual sum of squares and coefficients of every order. The series is
    centred first to improve the conditioning of the cross products. A
    regressor that is (numerically) a linear combination of earlier ones gets a
    zero coefficient.

    Parameters
    ----------
    y : np.ndarray
        One dimensional time series of length ``n``.
    order : int
        Largest AR order, ``order >= 0``.
    start : int
        First fitted time index, ``order <= start < n``.

    Returns
    -------
    coefs : np.ndarray
        Array of shape ``(order + 1, order)``. Row ``k`` holds the AR(k)
        coefficients in its first ``k`` entries.
    intercepts : np.ndarray
        Array of shape ``(order + 1,)``, the intercept :math:`c` of each order,
        on the scale of ``y``.
    rss : np.ndarray
        Array of shape ``(order + 1,)``, the residual sum of squares of each order
        over the ``n - start`` fitted observations.
    """
    n = y.shape[0]
    mean = np.mean(y)
    x = y - mean
    m = order + 2  # intercept, lags 1..order, then the target
    # G[a, b] = sum_t x[t - a] x[t - b] and T[a] = sum_t x[t - a] over
    # t = start..n-1, for lags a, b in 0..order. Lagging both series by one
    # moves the window back one step, so
    # G[a + 1, b + 1] = G[a, b] + x[start-1-a] x[start-1-b] - x[n-1-a] x[n-1-b],
    # and only the lag 0 row needs a full pass over the data.
    G = np.zeros((order + 1, order + 1))
    T = np.zeros(order + 1)
    s0 = 0.0
    for t in range(start, n):
        s0 += x[t]
    T[0] = s0
    for b in range(order + 1):
        acc = 0.0
        for t in range(start, n):
            acc += x[t] * x[t - b]
        G[0, b] = acc
    for a in range(order):
        T[a + 1] = T[a] + x[start - 1 - a] - x[n - 1 - a]
        for b in range(a, order):
            G[a + 1, b + 1] = (
                G[a, b]
                + x[start - 1 - a] * x[start - 1 - b]
                - x[n - 1 - a] * x[n - 1 - b]
            )
    # Cross products of [1, x[t-1], ..., x[t-order], x[t]] (upper triangle).
    A = np.zeros((m, m))
    A[0, 0] = n - start
    A[0, m - 1] = T[0]
    for i in range(1, m - 1):
        A[0, i] = T[i]
        A[i, m - 1] = G[0, i]
        for j in range(i, m - 1):
            A[i, j] = G[i, j]
    A[m - 1, m - 1] = G[0, 0]
    # Upper Cholesky factor R, with R.T @ R = A.
    R = np.zeros((m, m))
    for i in range(m):
        d = A[i, i]
        for k in range(i):
            d -= R[k, i] * R[k, i]
        if i < m - 1 and d <= 1e-12 * A[i, i]:
            continue  # redundant regressor: leave its row of R at zero
        if d < 0.0:
            d = 0.0
        R[i, i] = np.sqrt(d)
        if R[i, i] == 0.0:
            continue
        for j in range(i + 1, m):
            s = A[i, j]
            for k in range(i):
                s -= R[k, i] * R[k, j]
            R[i, j] = s / R[i, i]
    # RSS of the model with the first q regressors is the sum of the squared
    # entries of the target column below row q.
    last = m - 1
    rss = np.zeros(order + 1)
    tail = R[last, last] * R[last, last]
    for q in range(order + 1, 0, -1):
        rss[q - 1] = tail
        tail += R[q - 1, last] * R[q - 1, last]
    coefs = np.zeros((order + 1, order))
    intercepts = np.zeros(order + 1)
    beta = np.zeros(order + 1)
    for k in range(order + 1):
        # Solve R[:k+1, :k+1] beta = R[:k+1, last] by back-substitution.
        for i in range(k, -1, -1):
            if R[i, i] == 0.0:
                beta[i] = 0.0
                continue
            s = R[i, last]
            for j in range(i + 1, k + 1):
                s -= R[i, j] * beta[j]
            beta[i] = s / R[i, i]
        total = 0.0
        for j in range(k):
            coefs[k, j] = beta[j + 1]
            total += beta[j + 1]
        intercepts[k] = beta[0] + mean * (1.0 - total)
    return coefs, intercepts, rss


@njit(cache=True, fastmath=True)
def ar_forecast(y, intercept, coef, h):
    r"""Forecast ``h`` steps ahead from the end of ``y`` with an AR model.

    Parameters
    ----------
    y : np.ndarray
        One dimensional time series with at least ``len(coef)`` values.
    intercept : float
        The intercept :math:`c`.
    coef : np.ndarray
        The coefficients :math:`\phi_1, \dots, \phi_p`.
    h : int
        Number of steps to forecast, ``h >= 1``.

    Returns
    -------
    np.ndarray
        Array of shape ``(h,)``, the forecasts for steps ``1..h``.
    """
    p = coef.shape[0]
    n = y.shape[0]
    buf = np.empty(p + h)
    for j in range(p):
        buf[j] = y[n - p + j]
    for i in range(h):
        v = intercept
        for j in range(p):
            v += coef[j] * buf[p + i - 1 - j]
        buf[p + i] = v
    return buf[p:].copy()


@njit(cache=True)
def _ic(n_eff, sigma2, p, criterion):
    """Information criterion of an AR(p) model; criterion 0 AIC, 1 BIC, 2 AICc."""
    if sigma2 < 1e-300:
        sigma2 = 1e-300
    k = p + 1
    fit = n_eff * np.log(sigma2)
    if criterion == 1:
        return fit + k * np.log(n_eff)
    aic = fit + 2.0 * k
    if criterion == 2:
        if n_eff - k - 1 <= 0:
            return np.inf
        return aic + 2.0 * k * (k + 1) / (n_eff - k - 1)
    return aic


@njit(cache=True)
def _fit_ar(y, p, max_p, method, criterion):
    """Fit an AR model of order ``p``, or select the order if ``p < 0``.

    ``method`` is 0 for Burg, 1 for Yule-Walker and 2 for least squares.
    ``criterion`` selects the order: 0 for AIC, 1 for BIC and 2 for AICc.
    Returns ``(order, intercept, coef, sigma2, aic)``.
    """
    n = y.shape[0]
    if method == 2:
        coefs, intercepts, rss = ar_ols(y, max_p, max_p)
        rows = n - max_p
        order = max_p
        if p < 0:
            # Start from order 0, whose criterion is always finite.
            order = 0
            best = _ic(rows, rss[0] / rows, 0, criterion)
            for k in range(1, max_p + 1):
                a = _ic(rows, rss[k] / rows, k, criterion)
                if a < best:
                    best = a
                    order = k
            if order < max_p:
                # Refit the selected order on all the observations it can use.
                coefs, intercepts, rss = ar_ols(y, order, order)
                rows = n - order
        sigma2 = rss[order] / rows
        return (
            order,
            intercepts[order],
            coefs[order, :order].copy(),
            sigma2,
            _ic(rows, sigma2, order, 0),
        )
    if method == 0:
        coefs, sigma2s, _ = burg(y, max_p)
    else:
        coefs, sigma2s, _ = yule_walker(y, max_p)
    order = max_p
    if p < 0:
        order = 0
        best = _ic(n, sigma2s[0], 0, criterion)
        for k in range(1, max_p + 1):
            a = _ic(n, sigma2s[k], k, criterion)
            if a < best:
                best = a
                order = k
    coef = coefs[order, :order].copy()
    intercept = np.mean(y) * (1.0 - np.sum(coef))
    return order, intercept, coef, sigma2s[order], _ic(n, sigma2s[order], order, 0)


@njit(cache=True)
def _residuals_1d(y):
    """In-sample one-step AR residuals; Burg, order by AIC, as ARForecaster."""
    n = y.shape[0]
    max_p = min(n - 1, int(np.floor(10 * np.log10(n))))
    max_p = max(0, max_p)
    order, intercept, coef, _, _ = _fit_ar(y, -1, max_p, 0, 0)
    out = np.zeros(n)
    for t in range(order, n):
        v = intercept
        for j in range(order):
            v += coef[j] * y[t - 1 - j]
        out[t] = y[t] - v
    return out


def ar_residuals_3d(X):
    """AR(p) one-step residuals per series, ARForecaster's defaults (Burg, AIC).

    Each case and channel is fitted separately; the first p values, which have no
    prediction, are 0, so the output keeps the input shape.
    """
    X = np.asarray(X, dtype=np.float64)
    out = np.empty_like(X)
    for i in range(X.shape[0]):
        for c in range(X.shape[1]):
            out[i, c] = _residuals_1d(np.ascontiguousarray(X[i, c]))
    return out
