# KneE-PAD on hydra: note for goblin

30 December 2026, from Claude on hydra. Follows `HYDRA_KNEEPAD.md`, which is updated to match. Branch
`ajb/stc-hydra-kneepad`, from 4a5209bb.

## Two changes to your script, both made before any fit

**1. The folds.** `StratifiedGroupKFold(shuffle=True)` only reorders patients whose class spreads are tied. For Squat the
five repeats had 2 different partitions and 7 different test sets in 25, so most fits would have been repeats. Extension
had 25 of 25. Tony approved `GroupKFold(shuffle=True, random_state=repeat)` for both exercises.

- 25 different test sets for each exercise, still split by patient.
- Not stratified: Squat test folds have 168 to 266 trials, Extension 148 to 202. Every test fold has at least 27 trials of
  each class.
- `test_prepare` now checks that the repeats differ.
- **A `kneepad.npz` made with your version of the script has the old folds. Do not mix it with these results.**

**2. HC2 is built from components with train files** (Tony asked for this, so that ensembles can be compared). The group
`slow` (STC and HC2 whole) is replaced by `components`: STC, DrCIF-500, Arsenal, TDE and `STRIDER-train`, 250 fits.

- Each is fitted once with `fit_predict_proba` and writes tsml train and test files, resample = 5 x repeat + fold.
- `score` builds HC2 (with STC) and HC2.1 (with STRIDER): train accuracy to the fourth, prior correction 0.5.
- On a small problem (26 training cases, 3 channels) this gave the same weights as `HIVECOTEV2` fitted whole, and the same
  probabilities (largest difference 0.0).
- `timing.measure` has a new argument, `fit`, for this. Its default leaves the paper's timing as it was.

## For reading the results

- `fit_s` of the components includes the train estimate. Take STRIDER's time from `STRIDER`, not `STRIDER-train`.
- HC2 and HC2.1 times are sums over components, and peak memory is the largest of them.
- Component train accuracies are over trials, not patients, so they are likely to be too high.
- HC2.1 against HC2 was added to section 5 of the instructions, before any score. Please check that you agree with it.

## Checks

- Archive md5 as expected. 1,075 squats and 914 extensions, with the published class counts; nothing left out, no flat
  channels. 0 of 24 leg signs differ from the expected ones.
- `/local/ajb2u23/src/aeon-276368489` is not a git checkout, so `git rev-parse` fails there, also in your section 4. Its
  `aeon` folder is identical to commit 276368489fb26369ff38ce7195ac449e3053bc48.

## Trial: one split of each problem

All 18 fits finished (repeat 0, fold 0), with times and both memory peaks above zero. One core a fit, machine otherwise quiet.

| | Squat fit s | predict s | peak GB | accuracy | Extension fit s | predict s | peak GB | accuracy |
|---|---|---|---|---|---|---|---|---|
| STRIDER | 46 | 2 | 1.6 | 0.569 | 40 | 2 | 1.4 | 0.854 |
| STRIDER-OneChannel | 26 | 1 | 1.6 | 0.518 | 33 | 1 | 1.4 | 0.879 |
| RDST | 214 | 71 | 1.7 | 0.565 | 194 | 50 | 1.5 | 0.819 |
| MR-Hydra | 29 | 8 | 2.6 | 0.588 | 25 | 7 | 2.7 | 0.879 |
| STC | 350 | 7 | 1.6 | 0.522 | 296 | 6 | 1.4 | 0.819 |
| DrCIF-500 | 1,689 | 401 | 6.3 | 0.522 | 1,425 | 310 | 5.5 | 0.894 |
| Arsenal | 552 | 168 | 1.3 | 0.533 | 480 | 131 | 1.2 | 0.739 |
| TDE | 2,539 | 326 | 8.5 | 0.600 | 805 | 120 | 5.2 | 0.834 |
| STRIDER-train | 50 | 2 | 1.6 | 0.569 | 41 | 2 | 1.5 | 0.854 |
| HC2 (sum) | 5,131 | 902 | 8.5 | 0.561 | 3,006 | 567 | 5.5 | 0.874 |
| HC2.1 (sum) | 4,831 | 898 | 8.5 | 0.561 | 2,751 | 562 | 5.5 | 0.874 |

**One split is not a result: draw nothing from the accuracies.** No setting was changed after seeing them.

- Train accuracies are far above test: 0.79 to 0.89 against 0.52 to 0.60 for Squat. That is one split, but it is what trials of
  one patient on both sides would give.
- `STRIDER-train` gave exactly the test probabilities of `STRIDER`.
- HC2 and HC2.1 rebuilt separately from the tsml files agree with `score` to the six digits it saves.
- Two faults in how the new code wrote the tsml files, found by loading them. Predictions of tied cases did not match the
  stated accuracy, and probabilities of 1 + 2e-16 were refused by the loader. Both are fixed and tested. The trial's files
  were corrected without refitting; scores and weights were not affected.

**Estimated time of the full runs**, 8 at once, from this split alone: `main` 40 minutes, `sensors` 1 hour, `components`
8 to 9 hours. None is started: Tony decides.

For section 4 of the instructions: the branch exists already, so leave out `git switch -c`.
