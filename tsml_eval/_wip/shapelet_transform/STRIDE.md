# STRIDER (STRIDE 0.1 to 0.3 below)

**STRIDER**: **S**hapelet **T**ransform with **R**andom **I**nformative **D**ilated
shapelets, **E**nsembling **R**idge and rotation forest.

**Name (Tony, 24 Dec 2026):** just STRIDER, no number, and it uses 1 to 3 channels per
shapelet. It gets a version number only if it changes again. Versions 0.1 to 0.3 keep the name
STRIDE.

**Lengths (Tony, 26 Dec 2026):** STRIDER draws shapelets of 5, 11, 23 or 47 points, in place of 11
only. The name does not change. Call the older results "STRIDER, 11 points" where it matters.

**Classes:** `STRIDERClassifier` (`STRIDER` in `get_classifier_by_name`) has these settings built in,
with `n_jobs` and `device`. `STRIDERRegressor` draws the same four lengths, ranks shapelets by the variance
one split removes, and limits the ridge to the range of the training targets (27 Dec 2026,
`REGRESSION.md`). It has `n_jobs` but no `device`. The long experiment names below keep their meaning.

`STC-C3-Lean-S1000-K2000-MCR3-LenSet` in the experiment code, and `STC-C3-Lean-S1000-K2000-LenSet` on
univariate problems, which is the same model there. Without `-LenSet` they are the 11-point
version. Notes
before 24 Dec say "STRIDER 1.0" (STRIDE 0.4 before that) for that one-channel version: on the
Multiverse and EEG, call it "STRIDER, one channel". Code, configs, results folders, branches
and commits keep their names.

- Raw series, first differences and the negated Hilbert transform (not its envelope, as older notes say);
  10,000 random draws of
  dilated shapelets, 80% z-normalised. 5, 11, 23 or 47 points with equal chance, of the lengths
  that fit the shortest training case.
- Candidates scored by Binary F on at most 1,000 training cases, shared between classes.
- At most min(10 n, 2,000) shapelets, with a floor of 100 per class. The larger maximum,
  the 1 to 3 channels and the lengths are the only changes from 0.3. MAX and PPV features.
- Each shapelet spans 1 to 3 channels, the number drawn uniformly, all from the same
  representation.
- Head: the mean of SimpleRotationForest (200 trees) and the prevalidated ridge.

Results (accuracy / balanced accuracy / log loss): UCR 142, 30 resamples, 87.64 / 85.68 /
0.386; Multiverse core 66, original split, 79.30 / 76.04 / 0.523.

With 11 points: UCR 142, 30 resamples, 87.55 / 85.60 / 0.391; Multiverse core 66, original split, 78.90 / 75.63 / 0.527; the 43 Multiverse problems
without subject overlap, 30 resamples, 78.39 / 74.86 / 0.564; EEG core 90, original split,
52.55 / 50.61 / 0.965. Comparisons, time and memory are in NEXT_EXPERIMENTS.md. What was tried
and dropped is in DROPPED.md.

## STRIDE 0.1 (checkpoint C3-STRIDE-0.1)

19 Dec 2026. STRIDE is the working title of the shapelet transform classifier
developed here. Version 0.1 is the reference system until the 30-resample run
finishes; later changes (multi-channel shapelets, then sampling) are measured
against it. It is checkpoint 3 (STC-C3 in code), named C3-STRIDE-0.1.

## Previous: STRIDE 0.3 (22 Dec 2026)

`STC-C3-Lean-S1000` in code (`bbef5aa5`). Adopted by Tony on 22 Dec. Version 0.2 below with
two changes, both for speed and memory:

- **Low-memory code.** Float32 features and forest, the ridge fitted in blocks, bigger
  scoring batches. The same model as 0.2 up to rounding (same dictionary on all 142
  UCR problems).
- **Candidates scored on at most 1,000 training cases,** one sample per fit, shared equally
  between classes; places a small class cannot fill go to the others. Candidates are still
  drawn from every case, and the kept shapelets' features and both classifiers use every
  case. Only problems with more than 1,000 training cases change (10 of UCR 142).

Everything else is as in 0.2: raw, first differences and Hilbert; 10,000 draws; at most
min(10 n, 1,000) shapelets with a floor of 100 per class; MAX and PPV; 200 trees and the
ridge, averaged.

UCR 142, resample 0, against 0.2 on one Iridis node: accuracy 86.31 against 86.30 (p=0.65),
balanced accuracy 84.17 against 84.16, log loss 0.415 for both, fit 24.0 against 33.3
minutes, largest memory 588 against 1,798 MB. On the 10 problems with more than 1,000 cases,
accuracy 88.27 against 88.30 and fit 8.6 against 12.4 minutes. Scoring on 500 cases was
faster (20.0 minutes) but 0.2 lower on those 10 (p=0.32), so Tony chose 1,000. Resample 0
only.

## Previous: STRIDE 0.2 (22 Dec 2026)

Version 0.1 below with first differences as a third representation beside raw and Hilbert,
still 10,000 draws and 200 trees: `STC-C3-Diff-Hilbert` in code, on the fast kernels
(`1e1ebca7`). UCR 142, 30 resamples, against 0.1: accuracy +0.24 (98/40, p<0.001), balanced
accuracy +0.25, log loss -0.005 (both p<0.001), same fit time and memory. Adopted by Tony on
22 Dec. Not yet run on the Multiverse at more than split 0. See NEXT_EXPERIMENTS.md.

## Definition (0.1)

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

## Results (complete, 20 Dec 2026)

Balanced accuracy, means over problems of per-problem means, paired on the same
problems and resamples; p from Wilcoxon signed-rank. `analysis/ready_report.py final`
and `hc21`. Majority (1/k): 29.76 UCR, 31.04 Multiverse.

| | UCR (126, 30 resamples) | Multiverse (42, 30 resamples) |
|---|---|---|
| STRIDE | 84.63, log loss 0.405 | 79.67, log loss 0.463 |
| STRIDE-Class | +0.02 (p=0.09) | +0.04 (p=0.60) |
| PreVal ridge alone | -0.37 (p=0.001) | +0.11 (p=0.30), log loss 0.92 |
| C2 | -1.53 (p<0.001) | -2.19 (p<0.001) |
| Shapeleter | -0.42 (p=0.13; Shapeleter wins 75/47) | univariate only |
| RDST | -1.33 (p=0.004; resamples 0-2) | -2.48 (p=0.066) |
| MR-Hydra | -0.12 (p=0.52; resamples 0-3) | -0.88 (p=0.22) |
| HC2 (stored) | | -1.98 (p=0.097) |
| aeon STC | -4.08 (p<0.001; 23 resamples) | -5.67 (p<0.001) |

Reference rows give the reference minus STRIDE. STRIDE's log loss is far lower than
RDST's, MR-Hydra's and Shapeleter's (all p<0.001).

- On UCR, STRIDE's lead over Shapeleter comes from FloodModeling1-3; without them
  Shapeleter leads by 0.28 (p=0.032). Problem size does not explain where Shapeleter
  wins (Spearman -0.07).
- HC2.1 (HC2 with STRIDE in place of aeon STC, prior correction 0.5) against HC2
  rebuilt the same way: UCR +0.53 over resamples 0-22 (77/42, p<0.001), Multiverse
  +0.59 at resample 0 (25/8, p=0.039), better log loss on both. HC2.1 is 85.98 on UCR,
  +1.59 over MR-Hydra and +2.80 over RDST at resamples 0-2.
- Cost on UCR (Hali, single thread, resample 0): fit 1.7 h over 126 problems against
  0.15 h for RDST and 6.9 h for Shapeleter; median fit memory 36 MB against 193 MB and
  302 MB.

## Next

See NEXT_EXPERIMENTS.md. Three fixed channels (STC-C3-MC3) gave no gain. Study A (more
draws, random channel counts) runs on Iridis 6; Study B (guided sampling, steps 2-4 of
BANDIT_SAMPLING.md re-based on STC-C3) is specified.
