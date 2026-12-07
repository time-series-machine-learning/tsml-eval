# FIRE redesign

Started 7 Dec 2026. FIRE is rebuilt from the base up. The July FIRE in
`_wip/classification/_fire.py` and `_wip/regression/_fire_regressor.py` stays unchanged
as a baseline: it ties DrCIF and QUANT on 111 UCR problems (0.8635 vs 0.8637 and
0.8678) and PULSAR beats it 87 to 22. Every component below is built for both
classification and regression, univariate and multivariate.

## Architecture

FIRE is an ensemble of representation modules. Each module is

    representation -> interval generation -> feature pool -> base estimator

and owns all four parts, so each can be chosen per representation. Each module's
estimator is bagged, its out-of-bag predictions give a train estimate, and the
modules are combined with CAWPE weights computed from those estimates.

## What we try (Tony, 7 Dec)

1. A different feature pool on each representation, then ensemble the modules with
   CAWPE weights.
2. New representations: the Hilbert transform; residuals, starting with the residuals
   from ARForecaster; then a specialised multivariate representation based on the
   channel covariances.
3. Explore different features for each representation.
4. Explore different classifiers for each representation, particularly randomised
   rotation forest. Improving the usability of RotF is a related side project.
5. Estimate accuracy for the weights with bagging.

## Order of work

One change at a time, each run against the July FIRE and the review's baselines.

1. Module ensemble on the July representations (series, first differences,
   periodogram), each with its own bagged ExtraTrees, OOB estimate and CAWPE weight.
   Isolates item 1 (with item 5) from everything else.
2. Add the Hilbert and AR-residual representations (item 2).
3. Per-representation feature pools (item 3).
4. Per-representation estimators, including rotation forest (item 4).
5. The channel-covariance representation for multivariate data (item 2).

## Notes for the build

- **Hilbert:** `scipy.signal.hilbert` gives the analytic signal. Candidate
  representations: the envelope (its absolute value) and the instantaneous frequency
  (the differenced unwrapped phase).
- **ARForecaster:** it is on Tony's aeon branch `ajb/ar-forecaster` (Burg, Yule-Walker
  and least squares, with AIC, AICc and BIC order selection), not in aeon main or the
  Iridis environment. The cluster cannot pip install, so the numba AR estimators are
  vendored here until the branch is merged.
- **Rotation forest:** aeon's RotationForestClassifier and RotationForestRegressor
  already produce out-of-bag train estimates (`_base_rotation_forest`).
- **CAWPE for regression:** the HC2 regression WIP (`_wip/hc2_regression`) sets each
  weight to `mean_squared_error(...) ** 4`, which gives the worst component the most
  weight. FIRE has to invert it, for example `(1 / MSE) ** alpha`.
- **CAWPE alpha:** in HC2, alpha=4 gives near-equal weight shares (22.6 to 28.9%;
  see the HC2 improvement project), so alpha is worth sweeping here.
- **Regression heads:** never average in an unbounded linear head unguarded; see
  `FIRERegressorClipped` and the PULSAR TSER failure in the interval review.
- **Multivariate data:** the July transform computes every interval on every channel.
  Channel sampling per interval (as in CIF, DrCIF and PULSAR) is the alternative to
  test, per module.

## Open decisions

- AR residuals: fit one AR model per series (whitened residuals), or one model on the
  pooled training cases, so residuals keep how each case departs from the shared
  dynamics? Order: fixed, or chosen by AIC?
- Channel covariance: rolling-window covariance (or correlation) series for each
  channel pair, sampled when there are many channels? Or something else?
- "Randomised rotation forest": aeon's RotF with randomised groups, or random-rotation
  ensembles (a random orthogonal rotation per tree)?
