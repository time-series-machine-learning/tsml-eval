# STRIDER 1.0: the final version, and the rerun

27 December 2026. Tony closed the design stage. The final code is the tag `strider-1.0`; the branch the runs
use is `ajb/strider-final`, which must not move. The paper calls the method STRIDER, without a number.

- `STRIDERClassifier` (`_strider_classifier.py`) and `STRIDERRegressor` (`_strider_regressor.py`). Both are
  called `STRIDER` by the experiment code.
- Same models as the experiment names behind the stored results: `STC-C3-Lean-S1000-K2000-LenSet` (UCR),
  `-MCR3-LenSet` (multivariate) and `STRIDER-LenSet-Split` (regression).
- Added at the freeze: missing values are interpolated within a channel, and cases to predict that are shorter
  than every training case are extended with their last value. The old experiment code did both before calling
  the model; the class did not (5 and 1 of the Multiverse 66). `tests/test_series.py` checks that the
  probabilities are the same, bit for bit.
- The standard experiment code now records fit time and memory when it also writes train files.

## The rerun

| Collection | Problems and splits | Fits | Config | Core hours before |
|---|---|---|---|---|
| UCR 142 (112 and extra 30) | resamples 0 to 29 | 4,260 | `hali_strider_final_ucr.toml` | 21 |
| Multiverse 66 | original split | 66 | `iridis6_strider_final_mv66_r0.toml` | 4 |
| Multiverse, 43 without subject overlap | resamples 1 to 29 | 1,247 | `iridis6_strider_final_mv43_r1_29.toml` | |
| TSER 58 | resamples 0 to 29 | 1,740 | `hali_strider_final_tser.toml` | 3 a split |
| MONSTER 28 | 5 supplied folds | 140 | `monster.py`, as in `MONSTER.md` | 9.5 GPU hours for fold 0 |
| EEG core 90 (optional, to see if it adds anything) | original split | 90 | `iridis6_strider_final_eeg90_r0.toml` | about 6 |

TSER has 63 problems. The 58 leave out the three BIDMC32, NewsTitleSentiment and PPGDalia_eq. **Correction, 28 Dec:**
this file said the published regressors had not finished those five. They have: aeon serves all 30 resamples of
all 19 regressors on them. STRIDER is being run on the five (`hali_strider_final_tser5.toml`, 150 fits), and the
paper should then use all 63. RDST and MR-Hydra are being run on the large Multiverse problems they have no stored
result for (`hali_mv_missing_rdst.toml`, `hali_mv_missing_mrhydra.toml`), to compare on 65 problems, not 62. On TSER both
have only 45 of 63 original splits; the other 18 each (`hali_tser_missing_rdst.toml`, `hali_tser_missing_mrhydra.toml`)
start by themselves when the five TSER problems finish. Many of those are small, so size is not why they are missing.

## What it should show (written before any result)

A sanity check, not another experiment. **No result here changes the design.**

- UCR, Multiverse and TSER have stored results from the same model. Expect the same predictions on almost every
  case: the linear algebra of the ridge differs slightly between machines, nothing else should.
- Look into any file whose accuracy differs from the stored one by more than one case in a hundred, or by more
  than two cases on small test sets; for TSER, RMSE by more than 1%. Explain it before using the results.
- MONSTER runs on a GPU, whose forest differs from the CPU's as with another seed. Compare it with the
  first GPU run (`7065f681`), which used the same settings.
- EEG has only been run with 11-point shapelets, so there is nothing to match.
- Report the new files in the paper, for every collection, so that one version is behind every number.

## Progress

- 27 December, first 30 files from Hali (10 UCR, 20 TSER, original split): all identical to the stored
  predictions, to the last digit.
- **The first ten fits of each Hali job include compiling the code** (15 seconds for UCR, about 27 for TSER), as
  they started together in a new checkout. Repeat those 20 fits at the end before using their times.

### 28 December: Hali finished

Both runs completed with no failures, and all 10,260 files were copied to `D:/Results/STRIDER-final` and match Hali by checksum.

- **UCR, 4,260 fits: every stored prediction and probability is reproduced exactly.** The means do not change: accuracy 87.64,
  balanced accuracy 85.68, log loss 0.386 on the 142; 88.83 / 87.15 / 0.354 on the 112; 83.20 / 80.19 / 0.504 on the extra 30.
- **TSER, 1,740 fits: the original split is reproduced exactly on all 58.** Resamples 1 to 29 are new.
- **Do not use the new fit times.** UCR takes 0.95 h for one split against 0.61 h before with the same models: about 2.4 s more
  on every small fit, and about 1.45 times on large fits and on prediction. The 2.4 s fits the lack of a warm-up: the older runner
  loaded the compiled code before the clock started, the standard one does not. The 1.45 has not been explained; the nodes are shared.
  Hydra's control took 0.73 h and the older Hali run of the original split 0.69 h. Times for the paper need a separate run: `HYDRA_TIMING.md`.

TSER, 58 problems, mean of 30 resamples, against the 19 published regressors. p is Wilcoxon on log ratios, Holm over the 19.

| Published | Mean rank RMSE | STRIDER wins | RMSE ratio | p | Mean rank MAE | STRIDER wins | MAE ratio | p |
|---|---|---|---|---|---|---|---|---|
| STRIDER | 4.02 | | | | 5.26 | | | |
| DrCIF | 4.47 | 36 | 0.932 | 0.032 | 4.95 | 32 | 0.940 | 0.56 |
| FreshPRINCE | 4.93 | 33 | 0.975 | 0.15 | 5.07 | 27 | 1.011 | 0.69 |
| Rotation forest | 6.24 | 40 | 0.891 | 0.007 | 6.02 | 33 | 0.915 | 0.56 |
| InceptionTime | 6.95 | 42 | 0.863 | 0.018 | 7.34 | 36 | 0.904 | 0.56 |

Resamples 1 to 29 alone, which played no part in the design, give the same picture (rank 3.97 on RMSE, DrCIF p = 0.032).
STRIDER is worse than predicting the training mean on 11 of the 58, original split.

## HC2 and HC2.1 over 30 Multiverse resamples (28 Dec, set up, not submitted)

The ensembles weight each component by its train accuracy, and the stored components have
no train files for resamples 1 to 29. So far HC2.1 on the Multiverse is on the original
split only (65 problems).

- Config: `iridis6_hc2_components_mv40.toml`. Arsenal, DrCIF-500, TDE and STC on 40 problems,
  resamples 0 to 29, 4,800 fits, from the code and environment of the final STRIDER runs.
- STC is included because HC2 has to be rebuilt from the same three other components.
- The 40 are the sound 43 less AustraliaRainfall_disc, EigenWorms and Skoda. On those a
  component lacks some or all of the resamples, and TDE takes 137 and 42 hours a fit on
  AustraliaRainfall_disc and Skoda.
- Cost, from the stored original split: about 2,050 core hours, the longest fit about 7.
- Checks when it is back: all 9,600 files; test labels equal to STRIDER's; test predictions
  compared with the stored test files, which older code produced; HC2 compared with the
  stored HC2.
- Then HC2.1 against HC2 on the 40 problems, both rebuilt with prior correction 0.5. It
  goes in the paper whatever it shows, beside the original splits and not pooled with them.

## TSER: which problems are resampled (Tony, 29 Dec)

Report the original split on all 63 problems, and 30 resamples only on those that pass the screen used for the Multiverse.

- **Rule:** scale each regressor's RMSE by its mean over resamples 1 to 29, average over the 19 published regressors, and leave
  a problem out if its original split is more than three standard deviations above the mean of its resamples. STRIDER is not used.
- **Out, 8:** BIDMC32HR, BIDMC32RR, BIDMC32SpO2, BeijingPM10Quality_nmv, BeijingPM25Quality_nmv, BenzeneConcentration_nmv,
  IEEEPPG and PPGDalia_eq, all 13 deviations or more. The next is LiveFuelMoistureContent at 2.7, so the threshold hardly matters.
- **Ranks of 20 on the other 55 (30 splits):** RMSE STRIDER 3.69, DrCIF 4.20, FreshPRINCE 4.91; MAE DrCIF 4.71, FreshPRINCE and
  STRIDER 5.02. On all 63 original splits: RMSE STRIDER 5.48, FreshPRINCE 5.79, DrCIF 5.89; MAE DrCIF and FreshPRINCE 6.14,
  STRIDER 6.19.
- The first place on MAE over 63 problems and 30 splits (5.10) came from the leaking problems. Do not use it.

## Multiverse results in on 29 Dec (evening)

**STRIDER on the `_eq` files of six problems: complete, 122 fits**, `D:/Results/STRIDER-final/Multiverse-eq-Iridis6-20261229`, checksums
OK, same labels as before. Balanced accuracy on the original split, original files to `_eq`: AsphaltObstaclesCoordinates 79.27 to
85.88, AsphaltRegularityCoordinates 98.54 to 99.08, CharacterTrajectories 98.71 to 98.82, CounterMovementJump 90.99 to 92.11,
JapaneseVowels 97.99 to 99.26, SpokenArabicDigits 98.82 to 98.86. Mean over 66: 76.04 to 76.19. Against HC2 29/30, p=0.98.

**HC2.1 against HC2 over 30 resamples**, both built from orc's components (`D:/Results/HC2-Components-Multiverse-Iridis6-20261229`,
8,400 files, checksums OK), prior correction 0.5, `analysis/hc21_mv_resamples.py`. 34 of the 43 sound problems: six wait for the
filled run, and Skoda, EigenWorms and AustraliaRainfall_disc are not in either run.

| 34 problems, 30 resamples | Accuracy | Balanced accuracy | Log loss | Bal v HC2 (better/worse) |
|---|---|---|---|---|
| HC2.1 | 76.09 | 73.73 | 0.609 | 25/6, p=0.0003 |
| STRIDER | 75.36 | 72.66 | 0.629 | 19/14, p=0.27 |
| HC2 | 74.39 | 71.48 | 0.636 | |
| MR-Hydra | 74.41 | 71.32 | 8.838 | 12/22, p=0.21 |
| RDST | 73.12 | 68.91 | 9.283 | 9/24, p=0.018 |
| STC | 70.80 | 67.24 | 0.755 | 5/29, p<0.001 |
| Majority | 38.36 | 28.94 | | |

HC2.1 v HC2: accuracy 22/9 (p=0.005), log loss 24/10 (p=0.007). DuckDuckGeese gains 25.6; without it the mean gain is 1.54, not
2.25. Median 0.88. EthanolConcentration loses 7.1. p values not corrected. On the original split of the same 34: 15/11, p=0.23.

## Sign-off list (29 Dec, evening). Tony signs off results Wed 30 or Thu 31 Dec; arXiv version this week

In the paper and ShapeletBasedTSML, both committed locally and not pushed: hydra timings (939ff664, 612/612; predictions match the
stored ones), STRIDER on `_eq`, HC2.1 over 30 resamples of 34 problems, TSER on 63 (r0) and 55 (30 splits), MONSTER on 26.
Made by `D:/Results/STRIDER-final/paper-tables/update_20261229{,b}.py`, `tools/make_tables.py` and `tools/make_figures.py`.

One core on hydra, fit then predict, in minutes: UCR 142 STRIDER 31.8 + 6.2, RDST 22.4 + 24.1, MR-Hydra 36.1 + 43.0. Multiverse 62
STRIDER 77 + 9, RDST 308 + 100, MR-Hydra 195 + 35.

Waiting: (1) 44 RDST and MR-Hydra fits, Iridis 6; (2) HC2 components on six more problems, Iridis 6 (34 to 40); (3) Shapeleter timing on
hydra, asked for by orc with Tony's approval; (4) balanced accuracy of Quant, Hydra and extra trees on MONSTER from orc's reruns.
Only (1) holds up a table. Writing left: abstract, main findings, conclusions, code link, and Section 5.4's cost by stage
(measure it or cut it). Repo: `benchmark.py` must read `_eq` and `_nmv` files.
