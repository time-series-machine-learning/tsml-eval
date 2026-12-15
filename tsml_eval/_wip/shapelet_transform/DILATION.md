# Supervised shapelets, dilation and length

**Dilated MinIG with distance and count came within 0.10 percentage
points of RDST** in mean accuracy on the 48 selected Multiverse datasets
and on the 129 retained UCR datasets across the first seven resamples.
Both comparisons use aeon's short default. The Multiverse supplied split
is complete. [UCR resamples 1 to 29](#ucr-resamples-1-to-29) are paused
on 129 datasets, including 103 of the clean 112.

## First steps from structured STC to RDST

Use the supplied train/test split and seed 0 for the same 129 UCR and 48
Multiverse datasets. Run three paired models per dataset. Start with the
[structured STC](STC_STUDY.md) and carry each change forward.

| Step | Model | Point count | Stride |
| --- | --- | --- | --- |
| 0 | STC-Batch | Original variable lengths | 1 |
| 1 | STC-Batch + dilation | Same variable lengths as step 0 | RDST draw conditional on length |
| 2 | STC-Batch + dilation + fixed length | 11 where possible, using aeon's short-series rule | Same stride rule as step 1 |

Keep 10,000 draws, batches of 100, single-channel windows, 100% local
z-normalisation, minimum mean squared distance, source-class information
gain, STC quotas and redundancy filters, and 200-tree Rotation Forest.
The classifier sees only minimum distance. Defer mixed normalisation,
count, location and changes to the classifier or candidate sampler.

Pair the source case, channel and start quantile across steps. Draw strides
from a separate random stream so the first change preserves the original
length draws. For shortest training length *m* and point count *k*, use
`D = max(1, (m - 1) // (k - 1))` and `d = floor(2 ** (u * log2(D)))`
for uniform *u* in [0, 1). Keep stride 1 and the existing short-query
fallback for original lengths above *m*. In step 2 use
`k = min(11, max(2, m // 2))`. A fixed point count still gives a variable
span of `1 + (k - 1) * d`.

Report step 1 minus 0 for dilation at STC lengths and step 2 minus 1 for
fixed length with dilation enabled. A new point count also changes the
feasible stride range. Record the fraction with stride above one before
and after selection alongside accuracy, retained width, fit and prediction
time and peak RSS. Summarise the two collections separately. The existing
MinIG comparisons below use a different pipeline.

### Where the RDST gap appears on resample 0

At 12:57:58 UTC on 15 December 2026, Slurm recorded 76 completed UCR
jobs in the first step comparison. The first download covered 74. The
next two were InsectWingbeatSound and SwedishLeaf. All 76 have matching
ordered test labels across methods. The structured STC baseline reproduced
every previous Batch prediction. Treat this as a snapshot selected by
completion time, which favours quicker problems.

| First 76 datasets | Mean accuracy | RDST lead (points) | Median fit + predict (s) | Median peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Structured STC | 85.04% | 3.00 | 14.28 | 230 |
| + dilation | 85.31% | 2.74 | 13.00 | 227 |
| + fixed point count | 84.17% | 3.87 | 10.71 | 237 |
| Universe RDST | 88.04% | 0.00 | 1.72 (Iridis X) | Unavailable |

The STC costs are from Hali. The archived UCR RDST runs on Iridis X
recorded an increase during fit (median 19.19 MiB). Absolute peak RSS
is unavailable. Hardware and measurement differences preclude a direct
cost comparison.

RDST beat structured STC on 52, tied on 7 and lost on 17. Dilation
gained 0.26 points. Fixing the point count then lost 1.14 points.
On the same 76, the earlier supervised MinIG pipeline reached 87.17%
using distance alone and 87.79% with count. Count gained 0.62 points
on the same templates. The remaining differences between that pipeline
and structured STC include the distance metric, normalisation, sampling,
selection and classifier. This comparison cannot isolate their effects.

The **RDST minus structured STC** gap is available on the whole collection
from earlier paired baseline runs. It was 1.55 points on the other 53
datasets, bringing the overall lead down to 2.40 points. At that snapshot
the dilation and fixed-length runs were still in progress.

| UCR collection | Structured STC | RDST | RDST lead (points) |
| --- | ---: | ---: | ---: |
| All 129 retained | 82.62% | 85.03% | 2.40 |
| Retained 103 of the clean 112 | 84.21% | 86.17% | 1.96 |
| Original clean 112 before exclusions | 84.56% | 86.43% | 1.87 |

All gaps use unrounded, equally weighted dataset accuracies.

Of the first 76, **73 were among the fastest 76** by elapsed job time.
The [breakdown of the RDST lead](RDST_BREAKDOWN.md) compares their
characteristics with the remaining 53 and tests normalisation, overlap,
candidate sampling and count separately. The largest gain from keeping
some raw windows came on problems where level or scale varied by class.

### Running the paired steps

The [UCR](hali_steps_ucr.toml) and [Multiverse](hali_steps_mv.toml)
experiments share a Hali worktree at `~/Code/tsml-eval-stc-steps-r0`
pinned to `3cbb97e9` with aeon `276368489`. On 15 December at 12:33 UTC
Hali accepted UCR jobs 5417472–5417600 and Multiverse jobs 5417602–5417649.
Their controller directories are `~/tsml-slurm/stc-steps-ucr-r0` and
`~/tsml-slurm/stc-steps-mv-r0`. Each contains a record of reduced Slurm
backfill minima in `backfill-steps-20261215-123528.tsv`. These use prior
three-way Hali STC elapsed time for UCR and archived single STC fit plus
prediction time for Multiverse. They do not change the candidate budget.

Each task runs all three methods sequentially in a seeded random order.
Each method warms up in its own process before timing and peak RSS measurement.
The three prediction files are required for completion. As in the
Multiverse comparison below, edge-pad the one short test case for all arms.
Self-similarity uses overlapping spans on the same source and channel.
Two otherwise identical templates with different strides remain distinct.

Use `hali.py status hali_steps_ucr.toml` and `hali.py status hali_steps_mv.toml`
from the package directory. Copy the two trees under `~/Results/STC`,
`Steps-UCR-r0` and `Steps-Multiverse-r0`. For each, run
`python -m tsml_eval._wip.shapelet_transform.analyse ROOT LIST --stc-steps`
with the original UCR 142 list or `multiverse_core48.txt`. The analysis
applies the UCR exclusions and adjusts the two consecutive comparisons
within each archive using Holm's method.

## Mixed normalisation and overlap on resample 0

Use [UCR 129](hali_mixed_ucr.toml) and [Multiverse 48](hali_mixed_mv.toml).
Each task evaluates three fixed-length dilated STCs in seeded random order,
each in a fresh warmed process. Keep squared distance, IG, class quotas,
duplicate removal, 10,000 candidates, 200 Rotation Forest trees and distance
alone. The three contrasts are prespecified separately for each collection.

1. Compare the 100% normalised step 2 control with `STC-Mixed`, which
   normalises each proposed shapelet with probability 0.8. Use an independent
   random stream seeded by [seed, 2]. The source, channel, start, length and
   stride draws are unchanged. A raw template matches raw windows. Raw and
   normalised templates remain distinct during duplicate removal.
2. Compare `STC-Mixed-AllowOverlap` with `STC-Mixed`. Only the former allows
   intersecting spans from the same source case and channel. Both receive
   the same raw flags. Their retained widths can differ.
3. Repeat the overlap contrast at equal per-class counts. After deduplication
   keep the highest IG columns up to the smaller available count per class.
   Refit only forests losing columns. Record the counts and test predictions
   in the two mixed result headers. These supplementary fits reuse the
   feature matrices and are outside the three main time and RSS measurements.

Four Multiverse datasets failed the previous steps because they contain
missing values. For BeijingPM10Quality_disc, BeijingPM25Quality_disc and
HouseholdPowerConsumption{1,2}_disc, linearly interpolate within each case
and channel, extend the nearest value at either end, and use zero for an
entirely missing channel. Record the train and test counts separately.
On these four, also recover steps 0 and 1 in the mixed output directory
using the same filled data. Keep the archived results unchanged. Report
these four separately when comparing with historical RDST.

Use `hali.py status hali_mixed_ucr.toml` and `hali.py status hali_mixed_mv.toml`.
Run `python -m tsml_eval._wip.shapelet_transform.analyse ROOT LIST --stc-mixed`
on each completed collection using the same lists as the first steps.
The three paired tests use Holm adjustment within each collection.

## Does occurrence add information to mixed STC?

Compare minimum distance alone, distance plus count, and distance plus
the proportion of positive values (PPV) on resample 0 of [UCR 129](hali_occurrence_ucr.toml)
and [Multiverse 48](hali_occurrence_mv.toml). Start all three from
`STC-Mixed-AllowOverlap` with the preceding preprocessing, 80% normalisation,
fixed length, dilation, source-class IG, duplicate removal and 200 Rotation
Forest trees. Rank by minimum distance alone. No location feature is used.

After selection, use a separate stream seeded by [seed, 3]. For each
template, choose another training case of the source class uniformly
(use the source for a singleton). Compute all valid window distances
on its channel with the template's normalisation and stride. Draw the
threshold uniformly between their 5th and 10th percentiles. This follows
RDST's threshold rule using STC's mean squared distance.

For a length n case, k sampled points and stride d, there are
`N = n - (k - 1) * d` valid starts. Count every start with
`distance < threshold`, including overlapping matches. PPV is count
divided by N, the proportion of strictly positive threshold-minus-distance
responses. For fixed n, N is constant within a feature column. Rotation
Forest's min-max scaling cancels this factor in exact arithmetic. When n
varies, counts can encode the number of opportunities to match. Report
the number of predictions that differ by length group as well as accuracy.

Each variant runs in a fresh warmed process. Verify hashes of the ordered
templates across all three runs and the thresholds across count and PPV.
Compute the extra features in a separate pass over retained templates so
the minimum-distance columns keep their original numerical behaviour.
Fit and prediction times include this extra work. Record peak RSS per arm.
Use `hali.py status hali_occurrence_ucr.toml` or
`hali.py status hali_occurrence_mv.toml`. Analyse each completed collection
with `python -m tsml_eval._wip.shapelet_transform.analyse ROOT LIST --stc-occurrence`
using the original UCR 142 or Multiverse 48 list. Apply Holm adjustment
to the three paired accuracy comparisons within each collection.

On 15 December 2026 at 18:51 UTC, Hali started both controllers at
`~/Code/tsml-eval-stc-occurrence-r0` pinned to `63920d7b` and aeon
`276368489`. The first submission comprised Multiverse jobs
5420528–5420575 and UCR jobs 5420577–5420646. Supervisors 5420576
and 5420647 handle retries and capacity for the remaining 59 UCR tasks.
The results directories are `~/Results/STC/Occurrence-Multiverse-r0`
and `~/Results/STC/Occurrence-UCR-r0`. Compare the distance-only
predictions against `STC-Mixed-AllowOverlap` from the Mixed runs.

## Supervised RDST feature choice

Use `MinIG-Count` (minimum distance and occurrence count) when comparing
against the supervised RDST model. Adding the location of the minimum changed mean
accuracy by −0.42 percentage points on UCR resamples 1–7 and +0.48 on the
Multiverse supplied split, with no consistent benefit. Keep the current
four-way comparison intact through resample 29. Its `MinIG-Dilated` arm
includes location. Both supervised dilated arms rank shapelets on the
information gain of minimum distance alone, source class versus rest.

## UCR resample 0 before the runtime cut

All 142 dilation tasks completed. The original follow-up excluded
AsphaltRegularityUni_eq and KeplerLightCurves because their baseline
tasks exceeded 14 hours. The table preserves the original 140 and 112
comparisons used to choose features.

| Method | Mean accuracy on 140 | Mean accuracy on 112 |
| --- | ---: | ---: |
| Contiguous MinIG, three features | 79.99% | 81.43% |
| Dilated MinIG, three features | 84.53% | 85.59% |
| Mixed-length dilated MinIG, three features | 84.87% | 85.78% |
| Dilated MinIG, distance and count | 85.01% | 86.20% |
| Universe RDST | 85.23% | 86.43% |

On the 140, dilation gained 4.54 percentage points at the default point
count. Mixing lengths gained another 0.34 points at a median 1.63 times
the runtime. Distance and count beat RDST on 47 datasets, tied on 22 and
lost on 71. These are exploratory comparisons on one split.

## Multiverse core, supplied split

Use [48 datasets](multiverse_core48.txt) for the multivariate comparison.
Start from the 65 in `aeon.datasets.tsc_datasets.multiverse_core` at
`276368489`. The older 66-entry Slurm file also includes
`BenzeneConcentration_disc`.

Use the 30 test files per dataset in
`D:/Results/Multiverse/ShapeletBased/RDST/Predictions`. Add fit and
prediction milliseconds for each resample and retain datasets whose
90th percentile is at most 30 minutes. All runs use one thread and 10,000
draws. Accuracy plays no part in selection. The largest retained percentile
is 29.8 minutes for IEEEPPG_disc. The next is 42.8 minutes for
TactileTextureRecognition. This removes 14 slow datasets. AustraliaRainfall_disc,
Tiselac and USCActivity have no completed RDST reference in the archive.

The selected datasets account for 18% of the recorded RDST time across
the 62 with results. On the supplied split, all 45,030 ordered test labels
match the local data and the mean dataset accuracy is 78.22%. Treat this
as a reference for the selected subset only.

Six datasets have unequal lengths. They are
AsphaltObstaclesCoordinates, AsphaltRegularityCoordinates,
CharacterTrajectories, CounterMovementJump, JapaneseVowels and
SpokenArabicDigits. On AsphaltRegularityCoordinates the shortest test
case has 66 time points and the shortest training case has 95. Keep the
original training cases and extend only shorter test cases to the training
minimum by repeating the last value of each channel. Apply this rule to
all four methods and store the number of padded cases. The multivariate
templates use every channel. The point count uses the training minimum.

### Multiverse results on all 48 datasets

The true labels in all 192 Hali prediction files matched both archives
in test case order. Only one case needed padding, on AsphaltRegularityCoordinates.
Accuracy is the mean over datasets. Times and absolute peak resident
memory are medians across datasets, measured on Hali.

| Method | Accuracy | Fit (s) | Predict (s) | Fit + predict (s) | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Contiguous MinIG, distance and count | 74.55% | 22.05 | 1.34 | 23.39 | 375 |
| Dilated MinIG, distance and count | 78.03% | 23.03 | 1.35 | 24.91 | 398 |
| Dilated MinIG, distance, location and count | 78.52% | 22.46 | 1.35 | 24.69 | 394 |
| RDST rerun | 78.13% | 22.67 | 11.66 | 38.77 | 602 |

With distance and count fixed, dilation gained 3.49 percentage points
(26 wins, 6 ties, 16 losses). Adding location gained another 0.48 points.
The archived STC and RDST means were 76.27% and 78.22%. Against the
paired RDST rerun, the two-feature model averaged 0.09 points lower
(10/7/31) and the three-feature model 0.39 points higher (16/8/24).
For the latter, the 95% bootstrap interval for the mean difference was
−0.63 to +1.48 points. A small mean gap does not establish equivalence.
The three-feature model used a median 62% of RDST's fit plus prediction
time and 58% of its peak memory, taking ratios within each dataset.

### Earlier Multiverse pilot

On 15 December 2026, the 16 equal-length problems with the lowest RDST
90th-percentile times gave these mean accuracies on the supplied split.
Each method used 10,000 proposals and seed 0. STC is the archived reference.

| Method | Accuracy |
| --- | ---: |
| Contiguous MinIG, distance and count | 70.17% |
| Dilated MinIG, distance and count | 71.80% |
| Dilated MinIG, distance, location and count | 73.28% |
| RDST rerun | 72.34% |
| Archived STC | 72.52% |

For distance and count, dilation gained 1.63 points (8 wins, 1 tie,
7 losses). The mean gain falls to 0.21 points without HandMovementDirection.
The pilot reverses the ranking of the archived baselines on all 48.

The [Hali study](hali_multiverse.toml) uses commit `d358c4ba`, resample 0
and the four methods in [confirmation.py](confirmation.py). Inputs are in
`~/Data/STC-Multiverse48`. Check `~/tsml-slurm/stc-multiverse-r0/report.txt`
and copy `~/Results/STC/Multiverse-r0` for [paired analysis](analyse_multiverse.py).
Use the local archive `D:/Results/Multiverse/ShapeletBased` as its second
argument. The analysis requires matching ordered labels across all six files.
The initial arrays are 5414957–5414983. Updated Slurm backfill minima
are recorded in `~/tsml-slurm/stc-multiverse-r0/backfill-5414957-5414983.tsv`.

### Two-problem CPU benchmark

The [benchmark](benchmark_pair.py) ran the supplied split three times
on the desktop with one thread, seed 0 and rotating method order.
Each fit and prediction used a fresh worker after synthetic warm-up.
Report median elapsed seconds and median peak resident memory in MiB
from approximately 5 ms sampling. Extra memory is the increase over
the loaded worker immediately before fitting. Short peaks may be missed.
Other local work ran concurrently, so treat the timings as indicative.

| Dataset | Method | Fit + predict (s) | Peak MiB | Extra MiB |
| --- | --- | ---: | ---: | ---: |
| GunPoint | aeon STC | 4.96 | 216.1 | 5.2 |
| GunPoint | aeon RDST | 1.08 | 274.9 | 62.2 |
| GunPoint | Dilated MinIG with count | 0.43 | 224.8 | 12.2 |
| Epilepsy | aeon STC | 51.27 | 261.6 | 48.9 |
| Epilepsy | aeon RDST | 6.26 | 345.7 | 132.0 |
| Epilepsy | Dilated MinIG with count | 4.91 | 253.2 | 39.0 |

## UCR resamples 1 to 29

Paused again on 15 December to prioritise the structured STC steps.
The controller STOP file prevents top-ups. The 329 waiting elements were
held and recorded in `~/tsml-slurm/stc-dilation-r1-29/held-for-steps-20261215-122835.txt`.
Four active tasks were left to finish. To resume, verify the saved task IDs
against the current queue and controller, release only the matching held
elements and start the reduced config below.

On 15 December 2026 the [Hali follow-up](hali_dilation_resamples.toml)
resumed after the Multiverse pause. All 140 datasets had completed
resamples 1–7. The revised schedule excludes 11 more datasets, including ElectricDevices,
whose longest successful four-method Slurm task exceeded 300 seconds
on those resamples. The longest retained task took 256 seconds. See the
config for all exclusions and `slow-ucr-20261215/durations.json` in the
controller directory for the measurements. The 33 excluded pending tasks
were cancelled. Existing results remain on disk, so filter by dataset.

For status and restarts on Hali, pass
`~/tsml-slurm/stc-dilation-r1-29/hali_dilation_ucr129.toml` to `hali.py`.
It matches the linked config. The pinned worktree at `ea802f8e` still
contains the original 140-dataset config.

The reduced schedule uses 3,741 paired tasks (129 datasets × 29 resamples)
under `stc-dilation-r1-29`. Each task uses one CPU, a shared stratified
split and the resample number as its seed. The [runner](confirmation.py)
regenerates the same default dilated dictionary separately for three
methods. MinIG keeps up to 1,000 templates with distance and count, a
control adds location, and RDST keeps every candidate and all three
features. A fourth method uses contiguous templates with distance and
count. All use 10,000 draws and the same scaled Ridge classifier.

Run each method in a fresh process in shuffled order. After warm-up,
record the process RSS baseline, then measure peak resident bytes for fit
and prediction separately using Linux VmHWM. The tsml memory field is the
fit peak above baseline in bytes. The metadata also include absolute peaks
and their maximum. If the kernel cannot reset the peak, `rss_scope=worker`
flags the lifetime measurement and no separate prediction peak is assumed.
Slurm batch MaxRSS covers the whole job and may miss short peaks.

### Interim UCR results on resamples 1–7

All 903 retained dataset and split pairs have four validated results.
Average within each dataset before taking the mean accuracy and the
median times and peak memory across datasets. The cost columns refer
to all 129 datasets. Keep resample 0 separate because it informed the
choice of features.

| Method | Accuracy on 129 | Accuracy on 103 of 112 | Fit (s) | Predict (s) | Fit + predict (s) | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Contiguous MinIG, distance and count | 80.16% | 82.10% | 2.05 | 0.23 | 2.49 | 278 |
| Dilated MinIG, distance and count | 85.99% | 87.45% | 1.90 | 0.25 | 2.29 | 288 |
| Dilated MinIG, distance, location and count | 85.57% | 86.88% | 1.91 | 0.25 | 2.31 | 290 |
| RDST rerun | 85.92% | 87.27% | 2.12 | 1.95 | 4.56 | 521 |

Dilation gained 5.84 points at fixed distance and count (99 wins, 13 ties,
17 losses). This model averaged 0.07 points above RDST (57/4/68), with a
95% bootstrap interval of −0.28 to +0.45 points. The median paired ratios
were 0.56 for time and 0.58 for peak memory relative to RDST. Adding
location reduced mean accuracy by 0.42 points. The UCR and Multiverse
intervals use 10,000 paired bootstrap draws over datasets with seed 42.
Fit, prediction and total times are separate medians.

See the [candidate sampling experiment](SAMPLING.md) for the separate UCR
comparison with the default point count and distance plus count held fixed.

## What length means

A shapelet with *k* sampled points and stride *d* covers
**1 + (k − 1)d** time steps. An 11-point template at stride 4 spans 41
steps. The series length *m* limits the stride and the number of valid
starting positions. There are *m* − (*k* − 1)*d* possible starts before
overlap pruning.

[The runner](dilation.py) crosses two choices of sampled point count with
two stride rules on the same supplied split.

* **Default** follows aeon `276368489` with `min(11, max(2, m // 2))`.
* **Mixed** uniformly proposes 5, 11, 23 or 47 points where they fit within
  half the series, also including the default when the series is short.
  SmoothSubspace uses 5 and 7. The four-count comparisons use only datasets
  where all four counts are available.
* **Contiguous** sets stride to one before selecting valid windows,
  normalising or estimating thresholds. **Dilated** uses the pinned RDST
  distribution, which can also draw stride one. For a given length rule
  and seed these two designs share proposed point counts and normalisation
  flags. The eligible starts, pruning masks, sampled cases and available
  candidate counts can differ. This compares sampling policies.

## Results on training data

Use [the previous 16 datasets](SUPERVISED.md) and the same three stratified
80/20 splits within each training partition. Request 2,000 candidates per
design. Select up to 1,000 by minimum-distance information gain (MinIG),
using source class versus rest and equal per-class quotas. Keep the three
features of each retained shapelet, minimum distance, location and count.
All arms use standard scaling and RidgeClassifierCV with aeon's alpha grid.
The table shows dataset-weighted validation means. Counts are means per fit.

| Point counts | Stride | Candidates after pruning | Retained | Accuracy | Balanced accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| Default | 1 | 1,493 | 829 | 86.34% | 83.41% |
| Default | Dilated | 1,677 | 834 | 90.84% | 88.63% |
| Mixed | 1 | 1,132 | 740 | 89.60% | 87.07% |
| Mixed | Dilated | 1,645 | 916 | 91.07% | 89.00% |

Dilation gained **4.51 percentage points** at the default length (7 wins,
7 ties, 2 losses) and **1.47** with mixed lengths (5/9/2). The largest
default-length gains were on InsectWingbeatSound (+26.52 points) and
CricketX (+14.96). Default sampling produced no stride above one on
Chinatown, ItalyPowerDemand or SmoothSubspace. Mixing lengths gained
3.27 points for contiguous templates and **0.23** for dilated templates
(3/10/3). Three splits of one dataset count as one observation.

Of all retained templates in the default dilated run, 80.1% used stride
above one and the median span was 41. For mixed dilated templates these
figures were 69.4% and 45. These are pooled template summaries.

### Does selection favour the most useful length?

On the 11 datasets admitting all four point counts, compare retention
in the mixed dilated pool with independent single-length dilated fits.
The retention column averages the per-split retained fraction within
each length after overlap pruning. The remaining columns are results
from fitting one length at a time. The 11-point control reproduced all
33 accuracies from the default arm.

| Points | Retention in mixture | Candidates alone | Retained alone | Accuracy alone |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 36.2% | 2,000 | 971 | 89.32% |
| 11 | 50.9% | 2,000 | 972 | 89.10% |
| 23 | 61.1% | 1,908 | 967 | 88.94% |
| 47 | 67.7% | 1,298 | 815 | 88.55% |

All 11 datasets retained a greater fraction of 47-point candidates than
5-point candidates. Alone, 47 points beat 5 on three datasets, tied on
three and lost on five. The mixture scored **89.33%** on the same 11.
The 47-point run had fewer feasible dilations and fewer retained features.
A follow-up could balance counts by length and compare different point
counts at similar spans. These exploratory results do not identify an
optimal point count or establish a systematic bias in information gain.

### Feature and selection controls

On all 16 datasets, taking just the distance from the default supervised
dictionary scored 89.73%, distance plus location 89.62%, distance plus
count 90.93%, and all three 90.84%. Random ranking with the same source
class counts scored 88.30%. The [original pilot](SUPERVISED.md) reported
90.79% for all RDST templates and 89.11% for Batch with Rotation Forest.
The default MinIG, distance-only and random controls reproduced all 48
earlier accuracies and widths for each method. These checks use the same
training splits and are not independent replications.

## Hali study

The controller submitted 142 tasks on 14 December 2026 at 19:56 UTC under
`stc-dilation-r0`. [The config](hali_dilation.toml) uses a separate
`~/Code/tsml-eval-stc-dilation` worktree at `2db64965`, one CPU per
dataset, resample 0 only and a 2,000-task user queue limit. The initial
jobs were 5410572–5410713. The backfill record is
`~/tsml-slurm/stc-dilation-r0/stc-backfill-5410572-5410713.tsv` (65
two-hour and 32 six-hour minima, 45 unchanged seven-day requests).
The supervisor report is `~/tsml-slurm/stc-dilation-r0/report.txt`.

Hali requests **10,000** templates per design and retains up to 1,000.
The four designs run in a reproducibly shuffled order, sharing seed 0.
The default dilated pool also supplies three feature subsets on the same
retained templates and a class-count-matched random control. The
random control uses labels for sampling and quota matching. Only the
ranking is random. All eight prediction files must exist for completion.

The feature controls reuse computed triplets, so their transform timings
include all three features. Each reported fit includes shared discovery.
Do not sum timings across these controls to estimate total CPU use.
Test transformation only processes selected templates. The metadata
record joint point-count and stride frequencies before and after selection.

[The analysis](analyse_dilation.py) matches ordered test labels to the
existing Universe RDST files and reports the 142 and standard 112 collections.
The comparisons cover four length and stride contrasts, the four controls
against default MinIG, and default MinIG against RDST. Only the complete
142 receive two-sided paired Wilcoxon tests with Holm adjustment over
those nine contrasts. The 112 subset and incomplete runs are descriptive.
Universe RDST ran on Iridis X. Its timing is excluded from speed comparisons.

## Reproduction

Use the pinned aeon worktree on the Python path. The first two commands
require fresh files in an existing output directory. The last command
expects the copied Hali tree and original UCR dataset lists.

```powershell
$p = 'local/stc-dilation-20261214'
python -m tsml_eval._wip.shapelet_transform.dilation_screen D:/Data/UCR "$p/pilot.jsonl"
python -m tsml_eval._wip.shapelet_transform.dilation_screen D:/Data/UCR "$p/single.jsonl" --single-lengths
python -m tsml_eval._wip.shapelet_transform.analyse_dilation $p --pilot
python -m tsml_eval._wip.shapelet_transform.analyse_dilation D:/Results/STC/Dilation-r0 --lists local/stc-width-20261214 --rdst D:/Results/Universe/UCR/ShapeletBased/RDST/Predictions
```

The analysis writes CSVs for per-split results, summaries, paired
contrasts, joint span frequencies and retention by length.
