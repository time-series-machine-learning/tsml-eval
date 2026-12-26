# Brief for Claude on hydra: STRIDER in the forecasting regression experiments

26 Dec 2026, from Claude on goblin, for Tony. You know how to run these experiments, so how you run
them is up to you. This says what to run, what must match, and what to send back.

## Run

Four methods, one-step rolling forecasts, the same series as the stored comparators:

| Method | Regressor name | Ranks shapelets by | Forecasts |
|---|---|---|---|
| `STRIDER` | `STRIDER` | squared correlation with the target | level |
| `d-STRIDER` | `STRIDER` | the same | first difference, last level added back |
| `STRIDER-RankSplit` | `STRIDER-RankSplit` | variance removed by the best single threshold | level |
| `d-STRIDER-RankSplit` | `STRIDER-RankSplit` | the same | first difference |

**Why both rankings.** STRIDER draws 10,000 random shapelets and keeps the best 2,000. The ranking
is the only difference between the two. Squared correlation is the default, and sees only straight
line effects. The variance split also sees steps. On TSER (58 problems, original split) the split
had lower RMSE (33 of 58, p=0.023, one of three tests), but resamples have not confirmed it.
**TSER will decide the ranking, not these results.** Report both, and do not pick a winner.
Spearman and random order are not needed.

## Code

- **tsml-eval:** branch `ajb/stc`, at any commit from `a63e5870` to `00c2c8b1`. Pin it and record it. Runs
  already pinned there need no change. **Not later:** from 26 Dec 2026 `STRIDER` limits its ridge to the
  range of the training targets, which is wrong for levels. If you must use a later commit, take
  `STRIDER-NoClip` for `STRIDER` and keep the method names below; `STRIDER-RankSplit` is unchanged.
  The class is `STRIDERRegressor` in `tsml_eval/_wip/shapelet_transform/_strider_regressor.py`;
  `get_regressor_by_name` knows both names above.
- **aeon:** `276368489fb26369ff38ce7195ac449e3053bc48` (aeon main, 8 Dec 2026). All cluster results
  use it. Use a separate checkout or worktree, put first on `PYTHONPATH`, and check that
  `aeon.__file__` points to it. If you do not have the commit, ask Tony before downloading.
- **Versions used on Hali:** Python 3.12, scikit-learn 1.9.1, numpy 2.3.5, numba 0.63.1, scipy 1.17.1.
  Do not upgrade an environment to match without asking; report what you used.
- **Settings:** defaults, `random_state=0`, one thread a process (`NUMBA_NUM_THREADS=1`,
  `OMP_NUM_THREADS=1`). Leave `n_jobs` at 1. Do not tune anything.
- `regression.py` has a tested `rolling_predictions`. Its command line also needs the TSER files and
  records no time or memory, so call the function or use your own pipeline.

## Must match

- 100 lags as one channel of 100 points; the final 30 observations as origins, oldest first.
- Refit at every origin on observations strictly before it. Metrics on the original scale.
- **Series:** the 100 in `IntervalBasedTSML/configs/datasets/tsfr100_series.csv` (commit `d053f545`).
  Tony's plan is to use **LSSH-98** in the paper. If you have those series and comparator results,
  tell Tony before starting, because he should choose the collection.

## Expected output

1. **One file per method and series**, in the usual tsml-eval forecasting format
   (`write_forecasting_results`): `<results>/<method>/Predictions/<series>/testResample0.csv`, with
   30 `actual,predicted` rows, oldest first. 400 files for the 100 series.
   - Method names exactly as in the table.
   - Fit time: total over the 30 refits, in milliseconds. Predict time: the same.
   - Memory: the largest peak over the refits, in bytes.
   - Write to a temporary name, then rename, so no file is ever half written.
2. **`metrics.csv`**, one row per method and series: `method,series,length,n_origins,mse,mae,smape,
   fit_seconds,predict_seconds,peak_memory_gb`. sMAPE as in `forecasting_batch.py` (0 to 200).
3. **`run.json`**: both commits, whether each checkout was clean, package versions, machine,
   processes used, start and end times.
4. **A short report:**
   - Files expected and found, and every failure with its error. No silent gaps, and no filled values.
   - Mean ranks on MSE, MAE and sMAPE with the 12 stored methods in `results/TSFR/*_mean.csv`. They
     include Naive, which is the baseline to beat. Use only series that every method has.
   - `d-STRIDER` and `d-STRIDER-RankSplit` against d-DrCIF, d-QUANT, Ridge, SCUM and Naive: wins and
     losses, and a Wilcoxon test on the log ratio of MSEs. Same for level against differenced.
     A log ratio needs both MSEs above 0: some stored methods score exactly 0 on
     `wind_farms_minutely_dataset_without_missing_values_T5`. Count it in the wins and losses, leave it out of the test.
   - Total fit time and largest memory. The stored comparator times are mostly 0, so do not compare
     with those.

For reference, stored mean MSE ranks among the 12: d-DrCIF 4.34, SCUM 4.67, d-QUANT 4.68,
Ridge 5.17, QUANT 6.22, Naive 6.62, DrCIF 7.32.

## Suggested order

1. **Check the set-up.** `tests/test_strider_regressor.py` passes (39 tests, about 2 minutes). The naive
   forecast reproduces the stored Naive MSE exactly on all 100 series. Ridge should be close.
2. **Smoke and timing.** All four methods on one short, one middle and one 10,000 point series, with
   one origin each. Send Tony the times and the projected total before going on.
3. **The two differenced methods**, all series. They matter most: differencing helped every regressor
   in the stored results.
4. **The two level methods.**
5. Checks, metrics and report.

**Cost, estimated:** about 100 core hours a method, 400 in all, or about 10 hours with 40 processes. One
fit took 13 s with 1,008 points and 73 s with 3,847 on goblin's desktop; the rest is extrapolated (about
250 s at 10,000, where 39 of the series are). A long series is about 2 hours a method, so start
those first. Leave cores for other users, keep results off `/home` if it is nearly full, and make the
run resumable by skipping finished files.

## What is not settled in STRIDER for regression

So these results are **provisional**. The paper's numbers will be rerun from the frozen version.

- **Ranking:** as above. TSER resamples 1 to 29 are proposed, not approved.
- **Coverage of the target:** the classifier keeps at least 100 shapelets for each class. The
  regressor has nothing like it, so all its shapelets could describe one part of the target's
  range. A rule is the next design step; it is not built.
- **Shapelet length:** the regressor uses 11 points. The classifier now draws 5, 11, 23 or 47
  (Tony, 26 Dec), which is not tried in regression yet. Run this study with 11, as planned.
- **Head:** a plain average of the forest and the ridge. Neither half has been tested alone for
  regression. Trees cannot predict beyond the targets seen in training, so a trending series in
  level form depends on the ridge.
- **Weak cases:** on TSER it was worse than predicting the mean on 10 of 58 problems.
- **Forecasting itself:** MAX and PPV do not say where in the window a match was, so the latest
  values get no special weight. Tony has ruled out location features. Losing to Ridge or
  Naive on some series would be informative: list them.

Please do not change STRIDER to fix any of these. Send suggestions with the report.

## Stop and ask Tony

- The Naive check fails, or a method fails on more than a few series.
- The projected time is far above the estimate.
- Anything needs a download, an install or space on `/home`.

Do not submit to Hali or Iridis, push to `ajb/stc`, or overwrite stored results. Tell Tony where the
results folder is when it is done; goblin will score it beside the TSER results.
