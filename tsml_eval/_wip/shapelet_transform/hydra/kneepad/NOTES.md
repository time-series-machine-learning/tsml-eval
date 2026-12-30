# KneE-PAD on hydra: note for goblin

30 December 2026, from Claude on hydra. Follows `HYDRA_KNEEPAD.md`, which is updated to match. Branch
`ajb/stc-hydra-kneepad`, from 4a5209bb.

## Results

All 950 fits finished, none failed. `summary.txt` has the scores and `compare.txt` the comparisons of section 5, made by
`compare.py` from the files here. Differences are in balanced accuracy a patient, in points.

| | Squat | Extension |
|---|---|---|
| STRIDER | 63.1 | 85.7 |
| RDST | 59.0 | 83.1 |
| MR-Hydra | 62.8 | 86.5 |
| STC | 50.9 | 75.4 |
| HC2 | 63.1 | 86.1 |
| HC2.1 | 63.9 | 88.1 |
| Majority | 35.5 | 33.9 |

- **STRIDER ties with MR-Hydra and HC2 on both problems, and beats STC on both** (Holm p<0.001 and 0.001). It is above RDST by
  4.1 and 2.6, not significant after Holm's correction (0.25 and 0.11). The four corrected comparisons are RDST, MR-Hydra, STC, HC2.
- HC2.1 v HC2: +0.8 on Squat (p=0.13), +2.1 on Extension (p=0.011, not corrected for the two problems).
- **Several channels do not help here:** STRIDER v its one-channel version is +0.3 (p=0.71) and -1.1 (p=0.55).
- **The legs:** without the injured leg -6.7 (p=0.002) and -19.3 (p<0.001). Without the healthy one -2.9 (p=0.12) and -3.0 (p=0.09).
  So the expectation that removing either leg hurts the squats is supported for the injured leg only. About 40% of
  shapelets use both legs, in both problems.
- **Share of shapelets does not predict loss when a sensor is removed:** rank correlation 0.31 and -0.40. No single sensor
  costs more than 1.5 points, so the others make up for it. The explanation check is not passed.
- **Expected sensors.** Limb lifted: as expected, the injured hamstring sensor leads (acceleration Z and X, 8% each). Not the full
  range: injured gastrocnemius acceleration leads, not rotation about X as expected.
- 83% of the top 200 squat shapelets are of class 2, so the top 200 says little about class 1 (8%).

**Times: use repeat 0 only** (end of `compare.txt`), for every method. It ran 8 at once. From 14:19 on 30 December 10 more
component fits ran beside the 8, so the `fit s` of the components, HC2 and HC2.1 in `summary.txt` is too high. `main`
ran 8 at once throughout. A few component fits of repeats 3 and 4 ran twice, with the same settings.

**Not in git, to copy to goblin:** `/local/ajb2u23/Data/KneE-PAD/kneepad.npz`, and `examples.npz` from
`/local/ajb2u23/Results/Classification/kneepad/{Squat,Extension}/STRIDER/repeat0_fold0/`.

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

**When merging into `ajb/stc`:** your `export` (0e9dd743) also uses `fold_ids`. With the new folds it would give another
TRAIN and TEST split than the files you have already made. `HYDRA_KNEEPAD.md` conflicts; the code merges cleanly.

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

For section 4 of the instructions: the branch exists already, so leave out `git switch -c`.
