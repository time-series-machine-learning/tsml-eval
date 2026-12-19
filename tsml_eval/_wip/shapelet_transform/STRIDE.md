# STRIDE 0.1 (checkpoint C2-STRIDE-0.1)

19 Dec 2026. STRIDE is the working title of the shapelet transform classifier
developed here. Version 0.1 is the reference system until the 30-resample run
finishes; later changes (multi-channel shapelets, then sampling) are measured
against it. Plain "C2" already names STC-C2 (C1 with the Gini sqrt Rotation
Forest), so this checkpoint is C2-STRIDE-0.1.

## Definition

- **Code name and results.** `STC-C3` in `compare.py` and `_quality_study.py`.
  Results on Hali in `~/Results/STC/C3-UCR-r0-29` and
  `~/Results/STC/C3-Multiverse-r0-29` (30 resamples, train and test files).
  Each task also writes STC-C3-Class (the class-subset forest in the vote) and
  STC-C3-PreVal (the ridge alone).
- **Pins.** tsml-eval `ccc1e12a` (worktree `~/Code/tsml-eval-stc-c3`, branch
  `ajb/stc-c3`), aeon `276368489`, single-threaded.
- **Transform (C1).** `ClassFloorTransform`: the Hilbert envelope appended as
  extra channels; 10,000 draws of 11-point dilated shapelets (RDST dilation,
  80% z-normalised); dot-product response pooled as MAX and PPV, with the PPV
  cutoff from a same-class reference case; scored by the better of the two
  one-vs-rest Binary F values; per-class quotas with a floor of 100 shapelets
  per class, topped up from extra draws. Two features per shapelet (MAX, PPV).
  See CLASS_FLOOR.md and BINARYF_RDST.md.
- **Head.** Straight vote (mean probability) of SimpleRotationForest (200
  trees, groups of 3, half the cases per tree, Gini on sqrt features) and the
  prevalidated ridge (leave-one-out probabilities). The train estimate is the
  same mean of the forest's out-of-bag and the ridge's leave-one-out
  probabilities, so it costs nothing extra.
- **HC2.1** is HIVE-COTE 2 with STRIDE in place of STC (Arsenal, DrCIF-500,
  TDE, prior correction 0.5), built from results files.

## Results so far (to be replaced when the 30 resamples finish)

Balanced accuracy, paired on the same problems and resamples.

- UCR, split 0, 126 problems: STRIDE 83.54, RDST 82.14 (p=0.008), MR-Hydra
  83.42, HC2 84.27 (p=0.001 better than STRIDE).
- Multiverse, 42 problems, about 8 resamples each: STRIDE 79.14, RDST 76.96
  (p=0.14), level with prior-corrected HC2 (-0.26, n.s.).
- HC2.1 vs HC2 rebuilt from the same components, split 0: +0.59 on UCR
  (p=0.014) and on Multiverse (p=0.039), with better log loss.
- Cost on UCR (Hali, single thread): fit 1.7 h over 126 problems against 0.15 h
  for RDST and 6.9 h for Shapeleter; median fit memory 36 MB against 193 MB and
  302 MB.

## Next

1. Multi-channel shapelets: three channels (STC-C3-MC3, queued), then a random
   number of channels per shapelet. See MULTICHANNEL.md.
2. Sampling strategy: steps 2-4 of BANDIT_SAMPLING.md were never run.
