# STRIDER for regression

`STRIDERRegressor` (`_strider_regressor.py`), 24 Dec 2026. Tested on synthetic data, and run once on
a few small TSER problems to check the runners. The first cluster study is below.

## What changes from the classifier

The draws are the classifier's: raw series, first differences and Hilbert transform, 10,000
random 11-point dilated shapelets on 1 to 3 channels, 80% z-normalised, MAX and PPV, at most
min(10 n, 2,000) kept, scored on at most 1,000 cases. The rest needs a decision for a
continuous target:

| Part | Classification | Regression |
|---|---|---|
| Ranking | Binary F, source class against the rest | squared correlation with the target |
| Quota | shared between classes, floor of 100 each | one quota, no floor |
| Scoring sample | up to 1,000 cases, balanced by class | 1,000 random cases |
| PPV threshold | from another case of the class | from any other case |
| Forest | 200 rotation trees, Gini, sqrt features | the same rotations, squared error, sqrt features |
| Ridge | prevalidated, penalty by leave-one-out log loss | penalty by leave-one-out squared error, fitted in blocks |

Squared correlation is not a new measure: with a 0/1 target it ranks exactly as Binary F does
(there is a test for this).

**Missing:** nothing replaces the class floor. All the kept shapelets could describe the same part
of the target's range. A rule for covering the range is the next thing to test, after ranking.

## Arms

Only the ranking of candidates changes. The candidates themselves are the same.

| Result name | `quality` | Why |
|---|---|---|
| `STRIDER` | `squared_correlation` | Default. Straight lines only, sensitive to outliers |
| `STRIDER-RankSpearman` | `spearman` | The same on ranks of target and feature: skewed targets |
| `STRIDER-RankSplit` | `variance_split` | Variance removed by one threshold: step effects |
| `STRIDER-RankRandom` | `random` | Does ranking matter at all? |

A variance split keeps at least 5 cases on each side. A shapelet matches the case it came from
best, so otherwise any shapelet from an outlying case would score well.

All four are in `get_regressor_by_name`, so the ordinary regression experiments can run them.

## First study: `strider-tser-rank-r0` (Hali, `hali_strider_tser_rank.toml`)

TSER, the 58 matched problems, original split, four arms: 232 fits, beside RDST,
MultiROCKET-Hydra, rotation forest and a predict-the-mean row. Report RMSE, MAE, R squared, fit
time and memory. Rule, set before any result:

- An arm replaces squared correlation only if its RMSE is lower with p < 0.05 (Wilcoxon over
  problems, on RMSE divided by that of predicting the mean) and its MAE is no worse. It then
  goes to resamples 1 to 29.
- If random order is not significantly worse than squared correlation, stop work on ranking and
  go to the coverage rule.

**Result (24 Dec 2026):** `STRIDER-RankSplit` passed (p = 0.023) and `STRIDER-RankSpearman` did not
(p = 0.073). Resamples 1 to 29 are not run. Tables are in `NEXT_EXPERIMENTS.md`.

## Second study: `strider-tser-target-r0` (Hali, `hali_strider_tser_target.toml`)

STRIDER is worse than predicting the mean on 10 of the 58 problems, and so are DrCIF and FreshPRINCE
on 8 of those 10. Half have a few extreme training targets (SodiumConcentration, ChilledWaterPredictor,
BoronConcentration, SulphurConcentration, ElectricityPredictor). In the other half the target is barely
predictable. On the 8 problems with target skew above 5, DrCIF beats STRIDER on 6. A coverage
rule would not address either cause, so it is on hold.

| Result name | `target_rule` | What changes |
|---|---|---|
| `STRIDER-Clip` | `clip` | The ridge's predictions are limited to the range of the training targets |
| `STRIDER-YeoJohnson` | `yeo-johnson` | Ranking and both heads use the transformed target, with the same limit |

Yeo-Johnson works on every problem; log and Box-Cox need positive targets, which 41 of 58 have. The
target is first scaled by its median and quartile range, as the power depends on the units. The power
is the maximum likelihood value in [-3, 3], the range of Bagnall et al., IJCNN 2006. The mean of two
predictions on the transformed scale estimates something nearer the median than the mean, which favours
MAE over RMSE. Neither rule suits level forecasts of a trending series.

116 fits, same split, seed, environment and ranking as `STRIDER` in the first study. The rule, set
before any result, is the first study's: an arm passes if its RMSE is lower with p < 0.05 and its MAE is
no worse. Compare `STRIDER-YeoJohnson` with `STRIDER-Clip` as well, to separate the transform from the
limit, and report the 20 problems with skew beyond 2 and the other 38 separately. Clipping the stored
predictions after averaging already helped 25 problems and hurt none, by 0.4% of RMSE on average.

**Result (26 Dec 2026):** `STRIDER-Clip` passed (RMSE 27 better, 8 worse, p = 0.0001; MAE better too) and
`STRIDER-YeoJohnson` did not: its RMSE is worse (p = 0.014) though its MAE is better. **Clipping is now the
default** (Tony, 26 Dec), so `STRIDER` in `get_regressor_by_name` is what the results call `STRIDER-Clip`.
Results stored as `STRIDER` up to that date are `STRIDER-NoClip`. The ranking arms above keep the settings
they were run with, unclipped. Tables are in `NEXT_EXPERIMENTS.md`.

Clipping is wrong for a target that can leave its training range, such as the level of a trending series.
Use `target_rule=None` or `STRIDER-NoClip` there, as `regression.py` does.

## Third study: `strider-tser-lengths-r0` (Hali, `hali_strider_tser_lengths.toml`)

| Result name | What changes from `STRIDER-Clip` |
|---|---|
| `STRIDER-LenSet` | Shapelets of 5, 11, 23 or 47 points, as in the classifier |
| `STRIDER-Split` | `variance_split` ranking, which passed the first study without clipping |
| `STRIDER-LenSet-Split` | Both |

174 fits: TSER 58, original split, same seed and environment. The rule, set before any result:

- An arm passes if its RMSE is lower than `STRIDER-Clip`'s with p < 0.05 and its MAE is no worse, as before.
- If both changes pass alone, `STRIDER-LenSet-Split` replaces them unless it is worse than the better one.
- If `STRIDER-LenSet` neither passes nor is significantly worse, Tony decides: the classifier's lengths would
  make one design for both tasks.

**Weighting the average.** Each fit also saves its two heads (`<name>-Forest`, `<name>-Ridge`), with
out-of-bag and leave-one-out train files made after the timed fit (`regression_heads.py`). The one rule to
test is CAWPE's, weight = train RMSE to the power -4, against the plain average of the same arm, on the
arm that is adopted. It has to pass the same rule. Any other weighting is exploratory.

**Result (27 Dec 2026):** 174 of 174 fits, none failed. Errors are relative to predicting the training mean
(geometric mean over the 58 problems); tests are against `STRIDER-Clip`.

| Arm | RMSE | MAE | RMSE better/worse | MAE better/worse | Fit, hours |
|---|---|---|---|---|---|
| Training mean | 1.000 | 1.000 | | | |
| `STRIDER-Clip` | 0.575 | 0.518 | | | 2.24 |
| `STRIDER-LenSet` | 0.565 | 0.509 | 34/24, p = 0.088 | 31/27, p = 0.24 | 3.22 |
| `STRIDER-Split` | 0.570 | 0.513 | 33/25, p = 0.009 | 35/23, p = 0.013 | 2.75 |
| `STRIDER-LenSet-Split` | 0.563 | 0.507 | 37/21, p = 0.012 | 36/22, p = 0.081 | 2.83 |

`STRIDER-Split` passes. `STRIDER-LenSet` neither passes nor is worse, so the lengths are Tony's decision.
`STRIDER-LenSet-Split` also passes against `STRIDER-Clip`, and does not differ from `STRIDER-Split`
(RMSE 32/26, p = 0.99). CAWPE weighting fails: RMSE 35/23, p = 0.088 on `STRIDER-LenSet-Split` and 33/25,
p = 0.14 on `STRIDER-Split`, with no gain in MAE on either. The plain average stays.

**Decision (Tony, 27 Dec 2026):** four lengths and split ranking, with clipping and the plain average, are
`STRIDERRegressor`'s defaults. `STRIDER` in `get_regressor_by_name` is now what the results call
`STRIDER-LenSet-Split`. Every other name keeps the settings its results were run with
(`SETTINGS` in `_strider_regressor.py`); results stored as `STRIDER` are `STRIDER-NoClip`.

`strider-tser-r1-29` (`hali_strider_tser_r1_29.toml`): the adopted regressor on resamples 1 to 29 of the 58
problems, 1,682 fits, stored as `STRIDER-LenSet-Split`. It tests nothing new. With resample 0 it gives the
30 resamples the published results have; the resamples are the same ones (checked on three problems).

## Protocols and the runner

The reference is *From TSF to PULSAR*, sections 4.2, 4.4, 5.3 and 5.4, tables 5 and 6
(`sources/bagnall2026intervalreview.pdf` in the wiki). Manifests and Monash series are from
`IntervalBasedTSML` at `d053f5459a727282c1fa887122d6921bb8a4383b`.

```powershell
python -m tsml_eval._wip.shapelet_transform.regression --manifests C:\Code\IntervalBasedTSML\configs\datasets --archive D:\Data\TSER
```

This checks the inputs and prints the task IDs. A task runs only with both `--run-task ID` and
`--results PATH`, and `--arm` picks the ranking. Existing files are never replaced.

| Task IDs | Population | Evaluation |
|---|---|---|
| 0 to 57 | TSER, matched 58 of 63 | original TRAIN and TEST files |
| 58 to 157 | TSFR, 100 series | level forecast |
| 158 to 257 | TSFR, same 100 series | first-difference forecast |
| 258 to 1939 | TSER, with `--all-resamples` | resamples 1 to 29 |

TSER resampling uses the split ID as its seed. For the final comparison average each metric over
30 splits per problem, then rank by RMSE.

TSFR follows `forecasting_batch.py`: 100 lags, refitted at each of the last 30 origins on the
observed history only. The differenced form uses changes for lags and target, then adds back the
last level. MSE is the primary measure, one value per series. The full TSFR study is 6,000 fits.
LSSH-98 is planned in its place, but its series are not here yet.
