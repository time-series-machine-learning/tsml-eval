# STRIDER on MONSTER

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

## MR-Hydra on the same folds (Tony, approved 27 December 2026)

`monster.py --classifier MR-Hydra` runs aeon's `MultiRocketHydraClassifier` with its defaults and writes the
same files under `<results>/MR-Hydra`. It runs on the CPU only, so use CPU nodes. It starts when STRIDER's
last folds have finished.

The ridge holds about 50,000 float64 features a case, and copies them: allow about three times
`cases x 50,000 x 8` bytes. That is 60 GB for 50,000 cases, 180 GB for 150,000 (Pedestrian, DREAMERA) and
270 GB for MosquitoSound. `LenDB`, `Traffic` and the four S2Agri sets would need over a terabyte, so leave
them out: 22 datasets, 110 folds. Do not cut their training cases to make them fit.
It needs scikit-learn 1.9 or later: older versions use an SVD that overflows on data this size.

## Not covered

- Comparators other than MR-Hydra.
- Checkpoints. A fold that is stopped starts again. Add them only if stage 2 shows long fits.
