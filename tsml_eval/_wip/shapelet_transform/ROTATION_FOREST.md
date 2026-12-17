# Rotation Forest PCA sampling in supervised STC

## Decision, 17 December 2026

Keep **B (MatchedRotF)** for the stripped-down Rotation Forest study.
Draw PCA rows uniformly from all training cases while varying the row
count per group. On split 0, excluding the three Pig datasets, B gained
0.045 percentage points over original RotF across 168 datasets and 0.021
on the 32 with at least ten classes. Taking half of all rows every time
lost 0.315 points overall. The experimental B still replays the original
class draw to recover its sample size and RNG schedule. A simpler version
that draws the size directly needs its own test.

Prioritise **shapelet selection** as the working explanation for the
multiclass gap. Neither matching PCA sample sizes nor guaranteeing source
class representation closed it. These tests do not isolate selection
from other transform differences.

The Binary F baseline and classifier comparisons still use the default
dictionary budget of min(10 × training cases, 1,000), with at least one
slot per class. Only Uniform1000 and Cyclic1000 bypass the size-dependent
limit in the sampling study. On the 50 small datasets, raising the budget
alone lost 0.40 points on split 0 and increased median paired runtime by
67%. Only two of the 32 many-class datasets were affected. PickupGestureWiimoteZ_eq
rose from 76% to 82% and ShakeGestureWiimoteZ_eq stayed at 98%. On the
other 30, RDST still led by 2.19 points averaged over resamples 1–7.

## Motivation

On split zero, replacing Rotation Forest with scaled RidgeClassifierCV on
the same Binary F features produced the following accuracies. All 35
datasets have at least 10 classes. Verify template, threshold, candidate
and label hashes against the original HALI outputs before comparing.

| Shortest training length | Datasets | STC RotF | STC ridge | RDST ridge |
| --- | ---: | ---: | ---: | ---: |
| Below 500 | 22 | 78.12 | 79.59 | 81.15 |
| At least 500 | 13 | 79.15 | 76.23 | 78.09 |
| Combined | 35 | 78.50 | 78.35 | 80.02 |

Ridge gained on 14 of 22 shorter datasets and one of 13 longer datasets.
The comparable RDST leads of 1.56 and 1.86 points with ridge on both
transforms motivate testing the classifier. The length cutoff was chosen
during exploratory analysis. It does not establish a causal role for length.

## Experiment

Use split 0 of the 129 UCR and 42 Multiverse datasets listed in the
CaseRotF configs. Run the original round-robin STC-Rank-BinaryF transform
with its original width rule, MAX and PPV. Keep 200 trees, groups of three,
the default case fraction and the same seed. All trees fit the full
rotated training data. Only PCA sampling changes. Leave aeon unchanged.

| Arm | PCA rows per group |
| --- | --- |
| Original, archived | Pick a uniform number of classes from 1 to K and select that many without replacement. Take half their cases. |
| CaseRotF | Draw half of all training cases without replacement. Ignore labels. |
| MatchedRotF (B) | Replay the original draw for its size, then take that many cases uniformly from all rows. |
| SourceRotF (D) | Start with CaseRotF. Make the minimum number of substitutions needed to represent every source class in the group. |

D uses the labels of the shapelets behind both MAX and PPV columns, after
constant columns are filtered. It requires representation of the class,
not the individual source case. If there are more required classes than
available slots, increase the sample to one row per required class.

B preserves the original group and tree RNG schedule. D preserves the
CaseRotF schedule. Both controls replay any random fallback for a degenerate
reference sample, using a separate RNG for alternative draws. CaseRotF
and original use the same forest seed and groups but consume different
numbers of random draws before tree construction. B and D carry diagnostic
overhead. CaseRotF tests fixed-size sampling. The inherited aeon fit
still prepares the class partitions once, unused by CaseRotF.

## Comparisons

Use the verified BinaryF-{UCR,Multiverse}-r0-29 split-zero files alongside
CaseRotF-{UCR,Multiverse}-r0. Before analysis verify ordered test labels,
class maps, dictionary, proposals and thresholds match. Compare CaseRotF to
original for the operational change, B to original for the class subset
effect at matched row counts, and D to CaseRotF for source coverage.
Report accuracy, paired wins/ties/losses, forest fit time (fit_s minus
fit_transform_s), total runtime and peak memory. Separate binary, 3–9 and
10+ classes. On binary datasets the original algorithm picks a single class
for half the PCA groups in expectation. Binary performance can change.

## ExtraTrees comparison

Use hali_extra_ucr.toml and hali_extra_mv.toml on the same original
Binary F transform and split-zero datasets. STC-BinaryF-ExtraTrees uses
500 entropy trees, square-root feature sampling and no bootstrap, following
the tsml-eval RIST and random-interval ExtraTrees configurations. Keep the
STC estimator seed derivation and a single worker. The archived Rotation
Forest uses 200 trees, so interpret this as a comparison of configurations.

Before comparing results check ordered test labels, class encodings,
proposals, dictionary and threshold hashes. Summarise the change from
Rotation Forest separately by collection, length and class count,
including elapsed fit and predict times and peak worker memory.
