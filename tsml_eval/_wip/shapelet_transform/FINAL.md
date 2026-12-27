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

TSER has 63 problems. The 58 are those the published regressors finished; left out are the three BIDMC32,
NewsTitleSentiment and PPGDalia_eq.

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
