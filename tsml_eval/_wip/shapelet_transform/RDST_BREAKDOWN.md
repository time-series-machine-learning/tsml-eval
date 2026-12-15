# Why did RDST lead by three points on the first 76 UCR problems?

The [15 December 2026 snapshot](DILATION.md#where-the-rdst-gap-appears-on-resample-0)
favoured small, fast problems. **The most useful clue was whether classes
differed in level or scale.** On 24 such problems, allowing some raw
windows alongside normalised ones gained 3.65 percentage points. On the
other 52 it gained 0.36. This is an exploratory result on one split.

## Which problems finished first?

Freeze membership at 12:57:58 UTC. Compare the first 76 with the other 53
of the 129 retained UCR datasets. Exclude queue time when ranking jobs.
Each Hali job ran all three STC steps. At 13:18:26, the 76th and 77th
elapsed times were 358 and 370 seconds. The 17 jobs still running had
each exceeded 990 seconds, so both the cutoff and medians were settled.

**73 of the first 76 were among the fastest 76.** FloodModeling1_disc,
Rock and SwedishLeaf finished before ECG5000, Wafer and Mallat despite
longer run times. Ranking by structured STC alone recovers 72 of the 76.

| Median unless indicated | First 76 | Other 53 |
| --- | ---: | ---: |
| Queue wait, seconds | 491 | 1,151 |
| Three-step job, seconds | 160 | 768 |
| Structured STC fit + predict, seconds | 14.28 | 272.73 |
| Training cases | 84.5 | 375 |
| Test cases | 173.5 | 500 |
| Series length | 266 | 720 |
| Classes | 3 | 5 |
| Training cases per class | 20 | 75 |
| Shapelets retained by structured STC | 299 | 694 |
| Datasets with fewer than 100 training cases | 39 | 3 |

## Does speed explain the gap?

Each dataset carries equal weight. The last column averages the paired
RDST minus structured STC gap over resamples 1–3 within each dataset
before averaging datasets. All 387 pairs had matching ordered labels,
class encodings, seeds and aeon revision.

| Group | Mean gap on split 0 | Median gap on split 0 | Mean gap on splits 1–3 |
| --- | ---: | ---: | ---: |
| First 76 to finish | +3.00 | +1.69 | +2.75 |
| Remaining 53 | +1.55 | +1.87 | +0.90 |
| Fastest 76 by job time | +2.82 | +1.59 | +2.51 |
| Remaining 53 by job time | +1.80 | +2.00 | +1.23 |

Six of the first 76 had gains of at least ten points on split 0, compared
with one of the other 53. BeetleFly and BirdChicken each gained two correct
predictions out of 20. Their gains fell to 0.00 and −3.33 points on
splits 1–3. PickupGestureWiimoteZ_eq still gained 15.33 points on average.
Weighting by test cases instead gives +1.72 and +1.88 on split 0.

The difference between the first and remaining groups was +1.45 points
on split 0 (95% bootstrap interval −0.24 to +3.21) and +1.85 on splits
1–3 (+0.23 to +3.59). Across all 129, Spearman correlations with the
splits 1–3 gap were −0.03 for STC time, −0.01 for training size, +0.01
for length and +0.32 for class count. Speed alone is a poor predictor.

## Where does the lead appear?

On split 0, the larger gain on the first 76 was already visible using
only minimum distance in supervised dilated MinIG. Adding occurrence
count helped more on the other 53. Both supervised models omit location.

| Change in accuracy, percentage points | First 76 | Other 53 |
| --- | ---: | ---: |
| Structured STC to MinIG distance only | +2.13 | +0.37 |
| Add count on the same templates | +0.62 | +1.19 |
| Remaining gap to full RDST | +0.25 | −0.01 |

### Paired component checks on the first 76

Read each change relative to the preceding row. Effects depend on order.
The supervised steps use source-class information gain (IG) on minimum
distance and 10,000 requested candidates. Keep STC's per-class budget
until the explicit cap change. All rows use split 0.

| Model or change | Mean accuracy (%) | Change (points) |
| --- | ---: | ---: |
| Structured STC | 85.04 | |
| Add dilation | 85.31 | +0.26 |
| Fix point count at 11 where possible | 84.17 | −1.14 |
| Replace Rotation Forest with scaled RidgeCV | 83.32 | −0.85 |
| Recompute squared distances with a shared window calculation | 83.43 | +0.11 |
| Allow overlapping spans, still remove duplicates | 84.61 | +1.17 |
| Keep duplicates too | 84.51 | −0.10 |
| Use RDST candidate generation | 85.41 | +0.90 |
| Raise cap from min(10 × training cases, 1,000) to 1,000 | 85.67 | +0.26 |
| Use absolute distance | 85.78 | +0.11 |
| Normalise 80% of candidates, leave 20% raw | 87.17 | +1.40 |
| Add occurrence count | 87.79 | +0.62 |
| Full archived RDST, multiple changes | 88.04 | +0.25 |

- **Overlap.** STC rejects intersecting spans from the same source even
  when dilated windows sample different points. Allowing overlap increased
  mean retained width from 423 to 623. After trimming both selections
  to the smaller available count in each class (mean width 418), the
  gain was +0.58 (−0.42 to +1.57). The independent effect is uncertain.
- **Candidate generation.** The +0.90 (+0.28 to +1.60) includes source
  and start draws, RDST's eligibility masks and the number of feasible
  candidates. Both sides used normalised squared distance, the same IG
  ranking rule, budget and classifier. No single sampling rule can be
  credited with the whole change.
- **Mixed normalisation.** Freeze the RDST candidate coordinates and masks.
  Compare normalising every template and matching window with leaving
  the designated 20% raw. Rerank by IG in each case. This gained +1.40
  (+0.64 to +2.22) with absolute distance and +1.27 (+0.53 to +2.11)
  with squared distance. The final raw fraction averaged 31% after IG.
- **Count.** The +0.62 (+0.11 to +1.14) uses identical templates. Full
  RDST also changes selection, width and features. The last +0.25 cannot
  be assigned to location.

### When does keeping raw values help?

Local z-normalisation removes offsets and scale. As a training-only proxy,
rank the series means across training cases and separately rank the series
standard deviations. For each, compute the adjusted R² of a one-way class
model on the ranks, floored at zero. Treat a range below 1e−7 as constant.
Flag a dataset if either score reaches 0.10. This exploratory cutoff uses
global summaries, so it can miss local effects.

| First 76 | Datasets | Mixed minus fully normalised, absolute distance | Wins / ties / losses | Same comparison, squared distance |
| --- | ---: | ---: | ---: | ---: |
| Level or scale linked to class | 24 | +3.65 | 17 / 6 / 1 | +3.34 |
| Remaining | 52 | +0.36 | 22 / 15 / 15 | +0.31 |

The continuous score had Spearman correlation +0.44 with the absolute
distance gain. Cutoffs of 0.05 and 0.20 gave gains of +3.41 and +3.98
in the flagged group. Removing FloodModeling1_disc and FloodModeling3_disc
left +2.65 in the other 22 flagged problems.

The flag was about as common in the other 53 (16 of 53). On splits 1–3,
the overall RDST lead was +5.23 versus +1.60 within the first 76 and
+0.98 versus +0.86 within the other 53. The flag helps identify when raw
windows are useful in this experiment. It does not explain the entire
difference between collections.

**Next controlled test.** Change only normalisation on fixed-length
dilated STC with Rotation Forest, squared distance, the same candidates,
IG and filters. Use split 0 on both retained collections, with no location.
Check overlap separately at matched per-class counts.

### Checks and scope

The local replay used aeon `276368489`. All 76 fixed-length transforms
matched Hali's retained width and candidate and retained dilation counts.
The 80% MinIG distance replay reproduced every archived prediction.
The shared squared-distance calculation changes numerical details of
scoring. Relative to fixed STC with Ridge, retained widths matched on
60 of 76 and accuracies on 68 of 76. Both sides of the overlap and
sampling checks use the same calculation. Intervals are exploratory
percentile intervals from 20,000 dataset bootstrap samples, seed 42.
Related datasets may make them too narrow. Only the baseline comparison
was repeated on splits 1–3.
