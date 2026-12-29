# STRIDER on MONSTER

**29 Dec 2026, Tony: S2Agri-17 and S2Agri-34 are dropped from the paper. We report 26 datasets, and 18 outside the Multiverse.**
Nothing else is subsampled. The two S2Agri-10pc sets stay, and STRIDER uses all their training cases. The paper states the
omission and gives our one million case scores for the two (accuracy 94.88 and 94.20, fifth of eight on both). No rare class
sampling in the paper. Five folds, published results for the others, WISDM fold 3 left out for all (two published results missing):

| 26 datasets | Accuracy | Rank | Better/worse, p | Balanced | Log loss | Rank |
|---|---|---|---|---|---|---|
| STRIDER | 81.17 | 2.69 | | 75.73 | 0.539 | 2.15 |
| Quant | 80.28 | 3.23 | 13/13, 0.41 | not published | 0.583 | 2.35 |
| ConvTran | 78.71 | 3.54 | 17/9, 0.25 | 73.80 | 1.001 | 3.46 |
| HInceptionTime | 75.49 | 4.12 | 20/6, 0.002 | 70.15 | 1.721 | 5.04 |
| Majority | 36.72 | | | 23.37 | 1.805 | |

On the 18: STRIDER 79.78, Quant 79.25 (8/10), ConvTran 77.00 (10/8); Quant has the better log loss rank (2.33 v 2.50).
The rest of this file is older and still says 28.

26 Dec 2026. 28 datasets, 5 supplied folds each, on Iridis. `monster.py` runs it.

## What runs

- `STRIDERClassifier` (`_strider_classifier.py`), defaults: shapelets of 5, 11, 23 or 47 points,
  1 to 3 channels, forest and ridge averaged. It gives the same predictions, bit for bit, as
  `STC-C3-Lean-S1000-K2000-LenSet` and `-MCR3-LenSet`, the names behind the stored results.
- `--device cuda` puts the transform and the forest on the GPU. The ridge stays on the CPU and uses
  `--jobs` threads, so ask for CPU cores as well.
- The seed is the fold number. No train estimates, as HC2 is not run here.

## Rules

- Report the folds as the authors supply them. Do not resample.
- `S2Agri-17` and `S2Agri-34` are fitted on 1,000,000 cases in class proportions and predicted on the
  whole test fold. Tony approved a subsample; **the size is Claude's suggestion, not yet agreed**.
  Every other dataset uses all its training cases.
- A dataset with missing values stops with an error. Do not fill them in: report it.
- Do not change settings between datasets. If one runs out of memory or time, report it.

## Output

`<results>/STRIDER/Predictions/<dataset>/testResample<k>.csv` in the usual format, and
`<results>/STRIDER/Runs/<dataset>/fold<k>.json` with accuracy, balanced accuracy, log loss, times for
each part, memory and GPU memory. Above a million test cases (the four S2Agri sets) the
predictions are a small `.npz`. A fold with a `.json` is skipped, so a stopped job can be resubmitted.

## Stages

1. **Check** (CPU, no fitting), all 28: shapes, classes, missing values and split sizes.
   `python -m tsml_eval._wip.shapelet_transform.monster <data> <results> <datasets> --check`
2. **Fold 0**, one job for each dataset, smallest first. Leave out `S2Agri-17` and `S2Agri-34`.
   `python -m tsml_eval._wip.shapelet_transform.monster <data> <results> WISDM --folds 0 --jobs 24 --device cuda`
   Watch the first S2Agri-10pc fold: about 4.7 million training cases, so the features alone take
   roughly 75 GB, on the GPU and again in main memory.
3. **Folds 1 to 4**, and the two large sets, once Tony has seen the times from stage 2.

## Results (27 December 2026, partial: 131 of 140 folds, none failed)

Fold 0, all 28 datasets, against the per-fold results the MONSTER authors publish
(`monster_final_results.xlsx`). p is a Wilcoxon test on accuracy or log loss, Holm corrected over 7.

| Method | Accuracy | Rank | Better/worse | p | Log loss | Rank | p |
|---|---|---|---|---|---|---|---|
| STRIDER | 82.50 | 3.00 | | | 0.509 | 2.32 | |
| Quant | 81.48 | 3.43 | 15/13 | 0.39 | 0.539 | 2.50 | 0.21 |
| ConvTran | 79.87 | 3.68 | 17/11 | 0.20 | 0.876 | 3.29 | 0.025 |
| HInceptionTime | 77.90 | 4.29 | 20/8 | 0.004 | 1.616 | 4.91 | <0.001 |
| TempCNN | 72.68 | 4.75 | 21/7 | <0.001 | 3.224 | 6.96 | <0.001 |
| Hydra | 78.74 | 5.29 | 23/5 | <0.001 | 1.198 | 4.96 | <0.001 |
| Extra trees | 72.23 | 5.68 | 22/6 | 0.002 | 0.826 | 4.04 | 0.005 |
| FCN | 68.87 | 5.89 | 22/6 | <0.001 | 3.638 | 7.02 | <0.001 |

Means over all five folds on the 25 finished datasets give the same picture. STRIDER's fits on fold 0 took
9.5 hours in all on an H200, at most 3.4 hours, 265 GB of memory and 106 GB on the GPU.

- The published file calls five datasets by other names: `S2Agri-19` and `-44` are our `-17` and `-34`, and
  `Tiselac2` is `Tiselac`. The S2Agri matches agree with its other sheet (within 0.7 points, but one method
  by 8 on a fold); `Tiselac2` differs by up to 3.5 points, so confirm it is the same version.
- `S2Agri-17` and `S2Agri-34` use 1,000,000 training cases of 47 million.
- Weakest: Traffic (64.9 against 75.7), DREAMERA (45.3, where the majority class is 60.7 and the best
  method 53.1), WhaleSounds, Pedestrian and CornellWhaleChallenge.

## Comparators

Only the seven methods in the MONSTER paper: Hydra, Quant, extra trees, FCN, TempCNN, ConvTran and
HInceptionTime (Tony, 27 December 2026). **Orc is rerunning them on our copies of the 28 datasets**, fold 0 first, with
the paper's settings, into `MONSTER-Baselines`. That will also give balanced accuracy and memory, which the published
file lacks for three of them. Check the reruns against the published scores before using either.
No MR-Hydra: `monster.py --classifier MR-Hydra` exists but is not used.

## Not covered

- Checkpoints. A fold that is stopped starts again. Add them only if stage 2 shows long fits.
