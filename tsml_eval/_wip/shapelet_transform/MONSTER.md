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

## Not covered

- Comparators. MR-Hydra, at least, needs results on the same folds.
- Checkpoints. A fold that is stopped starts again. Add them only if stage 2 shows long fits.
