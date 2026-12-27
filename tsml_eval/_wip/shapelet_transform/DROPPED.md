# What we tried and dropped

24 December 2026. Every idea tested on the way to STRIDER that did not earn a place, with
the result that ended it. What STRIDER is now: `STRIDE.md`. Full designs: the file named in
each section.

**How to read the numbers**

- Changes are variant minus control, in percentage points; log loss changes are raw, and
  lower is better. "46/37" is problems better/worse. p is a Wilcoxon signed-rank test over
  problems, not corrected for the number of tests.
- UCR (univariate) and the Multiverse (multivariate) are never pooled. The sets grew: 129
  then 126 then all 142 UCR problems, and 48 then 42 then 66 Multiverse problems. "Sound 43"
  is the Multiverse problems with no sign of subject overlap when resampled.
- **Most of these are one split.** On split 0, changing only the forest's seed moves the UCR
  mean by about 0.15. A dropped idea is one that showed no gain worth its cost, not one
  proved to have no effect.
- Each comparison is against the system of its day, so changes cannot be added up.

## Summary

| Idea | Balanced accuracy | Why dropped |
|---|---|---|
| **Transfer learning** | | |
| Shapelets from other problems | +0.08 all cases (p=0.07) | Random walks do as well |
| Pretrained UniShape | -2.25 v STRIDER (p<0.001) | Far behind, though pretrained on UCR |
| **Searching better** | | |
| 40,000 draws | -0.40 UCR (p=0.024) | Hurts UCR; slower |
| Guided sampling, five policies | -0.48 to +0.37 | No policy beats uniform |
| Uniform choice of source case | -0.29 UCR, +0.77 Multiverse | No significant gain |
| Stopping early (STOP) | +0.06 UCR, -0.25 Multiverse | Saves too little now |
| More draws with more channels | -0.06 Multiverse (p=0.50) | 1.7 times the cost |
| **Ranking shapelets** | | |
| Multiclass F | -1.26 UCR (p<0.001) | Worse with three or more classes |
| Information gain, AUC, mutual information | -0.24 to +0.13 UCR | Same as Binary F |
| Credit to the best class | -0.61 UCR (p=0.11) | Starves the hard classes |
| Random filling of the class floor | -0.13 UCR (p=0.76) | No gain; worse on small Multiverse problems |
| Pruning similar shapelets (alpha) | -0.17 to +0.28 | The rule hardly ever acts |
| **Features and matching** | | |
| Normalise by information gain | +0.08 UCR, -0.96 Multiverse | No gain for twice the scoring |
| Other PPV thresholds | -0.69 to +0.51 | No gain |
| Location of the best match | -0.42 accuracy UCR | No consistent gain; blurs the method |
| **Several channels** | | |
| Always three channels | -0.22 (p=0.51) | 2.7 times the cost |
| 1 to 8 channels | -0.19, sound 43 (p=0.038) | Worse than 1 to 3 |
| 1 to 3 channels with 20,000 draws | -0.66 v 1 to 3 (p=0.70) | The gains do not add |
| Shapelets across representations | -0.02 UCR (p=0.83) | No gain |
| Shapelets on coupling series | +0.23 (p=0.49) | Log loss no better |
| 2D patches in the correlation matrix | -0.18 and +0.31 EEG (p=0.65, 0.73) | No better than a random channel order |
| **Classifier** | | |
| ExtraTrees | -0.69 UCR (p=0.003) | Worse on both collections |
| Other base trees in rotation forest | -0.26 to -0.85 UCR | Worse; one was kept for speed |
| Changes to the forest's sampling | -0.64 to +0.49 | No gain |
| Bigger ensembles of classifiers | no gain | Two members are enough |
| 500 trees | +0.01 UCR (p=0.50) | 1.6 times the cost |
| **Choosing settings per problem** | right 55 to 59% of the time | A better default beats choosing |

## 1. Transfer learning

Dropped by Tony, 24 December. Design: `SHAPELET_POOL.md` on `ajb/stc-shapelet-pool-half-random`.

**Idea.** A shared pool of shapelets from other problems, as a first step to a foundation
model for shapelets. If good shapes are universal, a problem with few training cases should
gain most.

**Test.** UCR 142. The candidates of STRIDER (one channel) were replaced draw by draw, keeping
everything else. Each problem also ran with only 10 and 5 training cases per class. A problem never saw
shapes from its own family of problems. Random walks, which hold no data at all, were the control.

Balanced accuracy, mean over resamples 0 to 4:

| Candidate shapes | All cases | 10 per class | 5 per class |
|---|---|---|---|
| Half own, half other problems | 85.45 | 79.97 | 75.80 |
| Own (STRIDER) | 85.37 | 79.63 | 75.36 |
| All from other problems | 85.32 | 79.88 | 75.56 |
| All random walks | 85.18 | 79.68 | 75.54 |

- Borrowed shapes beat random walks only with all the cases, by 0.14 (p=0.008). With 5 per class,
  where transfer should help most, the gain is 0.02 (p=0.62).
- Mixing borrowed shapes with the problem's own did help small training sets: +0.34 and +0.44
  (both p<0.001). The question was whether the borrowing or just the variety did it.

So a last arm mixed half own with half random walks. Split 0, the only complete one:

| Difference in balanced accuracy | All cases | 10 per class | 5 per class |
|---|---|---|---|
| Borrowed half minus random walk half | +0.07 (p=0.78) | +0.30 (p=0.10) | +0.02 (p=0.61) |
| Random walk half minus STRIDER | +0.18 (p=0.10) | +0.05 (p=0.11) | +0.37 (p=0.020) |

**Why dropped.** The gain seems to come from variety, not from the borrowed shapes. The rule set
beforehand asked for five splits; Tony stopped after one, so this is a decision to stop, not a
finished test. The run is paused at 440 of 2,130 fits and can be resumed.

**Pretrained models agree.** UniShape is pretrained on the UCR and UEA training splits, then
tuned on each problem. UCR 142, split 0: 82.15 against STRIDER's 84.40 (47/86, p<0.001), log
loss 0.685 against 0.411. VQShape, frozen with a linear classifier, has 68.49. These are not
tests of transfer alone: the networks differ from STRIDER in every other way too.

**Left over.** Random walk shapes alone come within 0.2 of a problem's own. STRIDER depends on
its features and classifier much more than on where its shapes come from. That is worth a
line in the paper.

## 2. Searching better

### More draws
`NEXT_EXPERIMENTS.md`, Study A. Shapeleter searches harder and leads on some problems, so we
tried 20,000 and 40,000 draws instead of 10,000, keeping the same number of shapelets. UCR 126,
split 0: -0.22 (p=0.28) and -0.40 (p=0.024), and no better where Shapeleter leads. Multiverse 42:
+1.62 (p=0.071) and +0.78 (p=0.36), at 1.8 and 3.3 times the time. Picking harder from more
candidates probably overfits the training scores. Keeping more shapelets from the same draws did
work: that is the present limit of 2,000.

### Guided sampling
Study B, code on `ajb/stc-guided`. Steer draws away from places already visited (hard and soft
versions), or from channels and regions that gave poor shapelets. 125 UCR and 41 Multiverse
problems, split 0. The best was soft coverage on the Multiverse, +0.37 (p=0.053), but only +0.23
against the standard sampler (p=0.83). On UCR every policy was lower, down to
-0.32 for avoiding poor regions (p=0.058).
Nothing was hidden on large problems. **Reason:** uniform sampling repeats itself on only about 3% of
draws on UCR and 1% on the Multiverse, so there is almost no waste to remove. Reinforcement
learning was to follow if these simple versions worked, and was never built.

### Other ways to draw candidates
- Source cases at random instead of in turn: -0.29 UCR (p=0.26), +0.77 Multiverse (p=0.15).
- Letting small problems keep 1,000 shapelets: -0.17 on 42 small UCR problems (p=0.77), log loss
  worse (p=0.02).
- Dilations that are powers of two: +0.17 accuracy on 75 UCR problems (p=0.22), 0.86 times the
  time. Uniform dilations: -0.49 (p=0.22). An early pipeline (`SAMPLING.md`).

### Stopping early (STOP)
Study C. Stop drawing when the ridge's leave-one-out log loss stops improving. Abandoned by Tony,
23 December. With STRIDE 0.1 it worked on UCR (126 problems, 30 resamples: +0.06, p=0.09, 0.72 times
the time), though log loss was slightly worse (p=0.02), but not on the Multiverse (-0.25, p=0.37,
0.87 times the time). Then the transform got several times faster, so there was less to save: at
most 19% of the fit on UCR and 6% on the Multiverse. On 8 of 10 problems
tried, the transform took longer with the checks than without. The version for STRIDER is only in a git stash on goblin.

Raising the maximum draws with the number of channels gave -0.06 (p=0.50) at 1.73 times the
cost, and +0.18 (p=0.63) at 1.25 times when combined with stopping.

## 3. Ranking shapelets

### Other quality measures
`QUALITY.md`, and "Quality measure" in `NEXT_EXPERIMENTS.md`. Tested twice. Change in balanced
accuracy against Binary F, split 0:

| Measure | First system, UCR 129 | First system, Multiverse 42 | STRIDER, UCR 142 |
|---|---|---|---|
| Mutual information | | | +0.13 (p=0.45) |
| Information gain | -0.09 (p=0.50) | +0.09 (p=0.94) | +0.01 (p=0.98) |
| Information gain, source case left out | -0.21 (p=0.30) | +0.67 (p=0.39) | |
| AUC | -0.24 (p=0.25) | -0.18 (p=0.20) | |
| Multiclass F | -1.26 (p<0.001) | -0.06 (p=0.79) | -0.09 (p=0.43) |
| Random order | -0.91 (p=0.022) | -1.96 (p=0.035) | -0.68 (p=0.004) |

Every one-class-against-the-rest measure ties. Multiclass F was clearly worse in the first
system, but not in STRIDER. Ranking matters, but is worth less than a point on UCR, so no
measure has much room. Not tested: Mood's median, which is mutual information with one split at
the median, and Kruskal-Wallis, which for two groups ranks as AUC does. No measure so far looks
at overlap between shapelets already kept; that test was proposed and not built.

### Credit to the best class
`BEST_CLASS.md`. Let a shapelet count for the class it separates best, not the class it came from.
On the 26 UCR problems with ten or more classes: -0.61 (9/17, p=0.11), log loss worse (p=0.038); six
Multiverse problems: -0.16. 68% of the shapelets moved to another class, so easy classes
took the places and hard ones were left short. A version for groups of classes was rejected
before running, because pure noise scores highly on it.

### Random filling of the class floor
`CLASS_FLOOR.md`. Fill each class to 100, and the dictionary to 1,000, at random instead of by
rank. UCR 118: -0.13 (p=0.76); Multiverse 32: -0.53 (p=0.37). Useful as a control: past the best
shapelets, having enough for each class matters more than how the rest are ranked.

### Pruning similar shapelets
- **RDST's alpha rule**, which refuses a shapelet too close to one already kept. Balanced accuracy
  with rotation forest: UCR -0.13 and +0.09, Multiverse -0.17 and +0.28 (alpha 0.5 and 1.0, none
  significant). With ridge alone, +0.2 on the Multiverse (p<0.04). It removes a median of 6% of
  candidates on UCR and 0.1% on the Multiverse, and saves no time. Dropped by Tony, 18 December.
- **Refusing overlapping shapelets** from one series, as the old STC does: UCR -0.64 (p=0.12) with
  worse log loss (p<0.001); Multiverse +0.34 (p=0.35). Overlap is now allowed.

## 4. Features and matching

### Choosing normalisation by information gain
`ADAPTIVE.md`. Score each shapelet raw and z-normalised and keep the better, instead of
normalising 80% at random. UCR 129: +0.08 (p=0.48); Multiverse 48: -0.96 (p=0.39), accuracy -1.87
(p=0.058). Normalising everything is clearly worse: -2.41 UCR and -5.37 Multiverse (p<0.001
and p=0.001).

### Other thresholds and responses
`CALIBRATION.md`, `POOLING.md`. PPV's threshold comes from one other series of the class. Taking it
from all training windows, or correcting for the energy of the window: no significant change on
either collection (UCR -0.20 to -0.04, Multiverse -0.69 to +0.51). Minimum distance with a count or
PPV instead of the maximum dot product also ties (UCR -0.49, p=0.52; Multiverse +0.43, p=0.50). The dot product was
kept because it is simpler and gives both features in one pass.

### Location of the best match
`DILATION.md`. RDST's third feature. In an early pipeline: accuracy -0.42 on UCR (resamples 1 to 7),
+0.48 on the Multiverse (split 0). Later we asked whether the gap to Shapeleter is about location.
Mostly not: interval methods and rotation forest on the raw series do not gain on the problems
where STRIDE trails. A few aligned problems do need it (ChlorineConcentration,
MelbournePedestrian, Crop). Tony: one kind of feature only.

## 5. Several channels at once (Multiverse)

What was kept is 1 to 3 channels per shapelet: +0.92 on the original splits of the 66 (p=0.004), and
+0.30 (p=0.094) with better log loss (p=0.005) on the sound 43.

- **Always three channels, or three for half the shapelets** (`MULTICHANNEL.md`): -0.22 (p=0.51) and
  -0.10 (p=0.73), at 2.7 and 1.8 times the time. A mix of counts works where a fixed count does not.
- **1 to 8 channels.** First system: +0.93 against one channel (p=0.47), less than 1 to 3.
  With STRIDER, against 1 to 3: original splits of the 66 -0.66 (20/23, p=0.25); sound 43, 30
  resamples, **-0.19 (9/23, p=0.038)** at 1.13 times the time. Final: all 1,290 fits checked.
- **1 to 3 channels with 20,000 draws**: -0.66 against 1 to 3 alone (p=0.70), 3.3 times the time of
  the base system.
- **Shapelets across raw, differences and Hilbert at one position.** UCR 142, split 0: -0.02
  (p=0.83). Not tried on the Multiverse.

### Covariance
`COVARIANCE.md`. Two versions on STRIDE 0.1, 42 problems, split 0.
- **Shapelets on coupling series** (sliding correlation of two channels): +0.23 (21/14, p=0.49), log
  loss +0.012 (p=0.10). It solved the synthetic problem it was built for (97.5% against
  46.3%) but not the archive. Two weaknesses: 80% were z-normalised, which removes how strong the
  coupling is, and each used one pair of channels.
- **Whole-series covariance features in the ridge:** +1.22, but all from one problem
  (KINECAL-QSEO); +0.03 without it. Log loss was better (32 of 42, p=0.003). Set aside
  because it is a covariance classifier, not a shapelet.

- **2D patches in the correlation matrix** (24 Dec, on STRIDER, EEG core 90, split 0): 3 x 3 patches
  matched as a 2D convolution, MAX and PPV, added to STRIDER's features. Balanced accuracy -0.18
  with channels in the supplied order (p=0.65) and +0.31 with related channels placed together
  (p=0.73), for 1.2 times the fit time. Neither beat a random channel order. Not run on the Multiverse.

### Shifts between channels
Dropped by Tony on 24 Dec without being built. Bostrom's thesis version, which let each channel
match at any shift, did worse than none.

## 6. The classifier

The present one, a simplified rotation forest averaged with the prevalidated ridge, gained 1.19
on UCR over the forest alone (p<0.001). Around it, on split 0 (`ROTATION_FOREST.md`,
`ROTF_PROFILE.md`):

| Change, against the forest of the day | UCR | Multiverse |
|---|---|---|
| ExtraTrees, 500 trees, first system | -0.69 (p=0.003) | -1.20 (p=0.035) |
| ExtraTrees, checkpoint 1 | -0.51 (p=0.008) | -0.78 (p=0.30) |
| Rotation forest, random splits, square root of features | -0.85 (p<0.001) | -0.52 (p=0.33) |
| Rotation forest, random splits, 10% of features | -0.42 (p=0.010) | -0.09 (p=0.61) |
| Rotation forest, entropy, square root of features | -0.40 (p=0.006) | +0.01 (p=0.67) |
| Rotation forest, Gini, square root of features | -0.26 (p=0.033) | +0.36 (p=0.76) |
| PCA rows: half of all cases | -0.16 (p=0.10) | -0.63 (p=0.24) |
| PCA rows: matched in number, any class | -0.07 (p=0.60) | +0.49 (p=0.24) |
| PCA rows: must cover the shapelets' classes | -0.10 (p=0.35) | -0.64 (p=0.18) |
| Simplified forest, a subset of classes per group | +0.17 (p=0.27) | -0.34 (p=0.36) |
| Simplified forest, a sample per group | +0.03 (p=0.68) | -0.06 (p=0.84) |
| Simplified forest, one sample per tree and classes per group | -0.02 (p=0.69) | -0.34 (p=0.68) |

- Square root of features with Gini was still adopted: about ten times faster on UCR, and the
  ridge makes up the loss.
- Class subsets looked useful for the forest alone (+0.12 over 30 resamples, p<0.001) but add
  only +0.02 and +0.04 once the ridge is there (not significant).
- **More members:** linear SVM, RBF SVM, a small neural network, ridge with Platt scaling, and
  weighting by training accuracy. None added to the pair. The RBF SVM's probabilities turn upside
  down on training sets of about 20 cases (0% on Rock and ERing). Training estimates are too
  optimistic to weight by.
- **500 trees:** +0.01 (p=0.50), 1.6 times the time.
- **Sharpening the forest's probabilities** helped HC2 slightly on UCR, not on the Multiverse. The
  ridge made it unnecessary.

## 7. Choosing settings per problem

Use the ridge's free leave-one-out log loss to pick between two versions for each problem. On 126
UCR problems it picked the more accurate one 55 to 59% of the time. It protects against a bad
option but gets less from a good one: first differences everywhere gave +0.36 accuracy, chosen
per problem +0.20. So changes are adopted for every problem or not at all.

## 8. Speed ideas that gave nothing

- Larger scoring tiles: no faster (256 to 2,048).
- Keeping the features of shapelets added by the class floor: closed, it costs memory.
- Scoring on 500 cases instead of 1,000: faster (20 against 24 minutes) with no significant loss, but
  0.2 lower accuracy on the ten largest problems. Tony chose 1,000.
- Keeping up to 4,000 shapelets: the same balanced accuracy as 2,000, for more memory.
- Cutting the first system's shapelets to the number aeon's STC keeps: +0.27 on UCR 142 (p=0.43), but
  worse log loss (p=0.012), and it needed a second search to set the number (`MATCHED_WIDTH.md`).

## 9. HC2 on EEG

Replacing STC by STRIDER improves HC2 on UCR (+0.57, p<0.001) and on the Multiverse at split 0 (+0.89,
p=0.01, one channel), but not on the EEG core 90 (without TDE): -0.39 (p=0.69) and worse log loss (+0.019,
p<0.001). STRIDER alone is 1.95 behind HC2 there (p<0.001).

## What the failures have in common

1. **Finding better shapelets hardly helps.** Guiding, more draws, other measures, pruning and
   borrowing all tie. Even random walks come close. Random draws with a cheap ranking are enough.
2. **The gains came from what is computed and how it is classified:** first differences, raw
   as well as z-normalised matching, enough shapelets per class, and the ridge beside the forest.
3. **Gains on one split shrink.** 1 to 3 channels gave +1.49 on the first split tested and +0.50
   over the next 29. Several ideas here looked good only until they were repeated.
4. **A component must be tested where it will be used.** Class subsets gained alone and vanished
   beside the ridge.

## Kept without clear evidence

**Update, 26 Dec:** the ablation on the final system is done (NEXT_EXPERIMENTS.md, "Ablation, result").
On UCR, log loss supports Hilbert, first differences and the class floor. On the Multiverse none of the
three is shown to help. Mixed lengths (5, 11, 23, 47) pass on UCR by a small margin, split 0 only.
The notes below are from before it.

Checked while writing this. These are in STRIDER, but our tests do not show that they help, so the
paper needs an ablation on the final system before claiming that they do.

- **Hilbert transform:** +0.16 UCR (p=0.45), +0.22 Multiverse (p=0.79) when added, split 0.
- **Floor of 100 shapelets per class:** +0.29 on the 51 UCR problems it changes (p=0.26), +0.05 on
  ten Multiverse problems.
- **Fixed length of 11 points.** Lengths that vary were better in the early system: +1.14 on UCR
  129 (p=0.036), +3.16 on 44 Multiverse problems (p=0.058). That was with every shapelet
  z-normalised and distance as the only feature. It has not been tested in STRIDER.
- **First differences on the Multiverse:** a clear gain on UCR (+0.25, p<0.001), but -0.36 accuracy
  on the Multiverse 66 (p=0.31).

## Forecasting (27 December 2026)

Tony dropped forecasting after hydra's run on LSSH-98: one step ahead, 100 lags, the last 30 points as
origins, 98 series. `STRIDERRegressor` with 11 points and no clipping. Regression stays, on TSER.

- The best form, `d-STRIDER` (forecasts the change), ranks 5th of 13 on MSE and 8th on MAE beside the 12
  stored methods. With split ranking its MSE is 1.34 times d-DrCIF's (27/71, p<0.001), and higher than
  Ridge's on 63 of 98 (p=0.02). It beats Naive (52/46, p=0.045).
- It loses most on hourly traffic and electricity and on wind farms. A likely reason, not tested: a
  forecast depends on where in the window something happens, and STRIDER has no location features.
- Split ranking beat correlation here too (60/38 on `d-STRIDER`, p=0.024).
- Predictions: `D:/Results/STC/STRIDER-LSSH98-hydra`; reports and code on `ajb/stc-hydra`.

## Not failures: untested or still open

Mixed shapelet lengths (split 0 done), the regression rankings (split 0 done), a selection that avoids redundant shapelets (not built),
32-bit scoring (not built) and the GPU version (built, never timed).

## Where the evidence is

Results are under `D:/Results/STC` on goblin or, for finished studies moved on 24 December,
only in `C:/STC-archive` on orc (list: `D:/STC-sync/archive-to-orc/folders.txt`). The archive holds
Study A and B, stopping over 30 resamples, 500 trees, the bigger dictionary, the ensemble of
classifiers, the covariance study and the early dilation runs.

The code for each variant is on `ajb/stc`, except guided sampling (`ajb/stc-guided`), the
shapelet pool (`ajb/stc-shapelet-pool-half-random`), the pretrained models (`ajb/stc-shape-fms`), 1 to 8
channels with STRIDER (`ajb/stc-strider-mcr8`) and stopping with STRIDER (a stash on goblin).

For sections 3 to 6, the split 0 changes in the first systems were recomputed on 24 December from the
stored predictions, with test labels matched. The rest are from `NEXT_EXPERIMENTS.md`.
