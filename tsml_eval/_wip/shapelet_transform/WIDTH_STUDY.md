# Retained shapelets and STC runtime

**Batch retained 49.7% more shapelets than Fixed at the median.** Its training
transform was faster on 135 of 136 datasets, but the extra test transformation
and Rotation Forest work made the whole classifier slower on 110. The
eight-dataset replay points to the order of overlap removal as the main
cause of the larger feature matrices. There is no consistent accuracy gain
from Batch over Fixed across these two panels.

## Resample 0 on 14 December 2026 at 19:20 UTC

Each row uses the same completed datasets for all four classifiers.
Accuracy is the unweighted mean of test accuracies. The standard 112 are
a subset of the 142. **Crop** is the only missing standard dataset.
The other unfinished datasets are AsphaltPavementTypeUni_eq,
AsphaltRegularityUni_eq, KeplerLightCurves, PhoneHeartbeatSound and Tools.
These are interim comparisons. The longest jobs are underrepresented, and
small observed differences do not establish equivalence.

| Matched panel | aeon STC | Fixed | Batch | RDST | Batch vs Fixed W/T/L | Batch vs RDST W/T/L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 136 / 142 | 83.163% | 83.074% | 83.158% | 85.385% | 65/24/47 | 38/9/89 |
| 111 / 112 | 84.889% | 84.734% | 84.659% | 86.524% | 53/17/41 | 33/8/70 |

The aeon reference is the Universe revision `276368489` called “1.7” in
the handover. All three STCs ran on the same single Hali CPU within each
dataset, with 10,000 candidates, 200 trees and a synthetic warm-up.
The RDST predictions come from Universe on Iridis X, using one job and
`max_shapelets=10000`. RDST's median recorded fit plus prediction time
was 4.86 s and 5.92 s on these matched panels. Hardware, software environment
and timing protocol differ, so a speedup against Hali would be misleading.
Across **all** 142 and 112 datasets RDST alone averaged 85.373% and 86.434%.

## Where the time goes

Width is the number of retained features. Total time includes fit and
prediction. The transform and forest columns below are sums of elapsed
seconds across datasets. Forest time is total minus transform and includes
small amounts of preprocessing.

| Panel | Method | Median width | Median total (s) | Transform sum (s) | Forest sum (s) | Total sum (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 136 | aeon STC | 305 | 55.76 | 27,858 | 11,114 | 38,972 |
| 136 | Fixed | 339.5 | 70.88 | 32,196 | 12,679 | 44,875 |
| 136 | Batch | 456.5 | 75.45 | 32,090 | 13,856 | 45,946 |
| 111 | aeon STC | 351 | 53.20 | 24,875 | 9,905 | 34,780 |
| 111 | Fixed | 334 | 55.43 | 28,769 | 11,389 | 40,158 |
| 111 | Batch | 448 | 61.89 | 28,699 | 12,317 | 41,016 |

Calculate each ratio within a dataset first, then take its median. Values
above one mean more retained columns or a longer runtime.

| Panel | Ratio | Width | Train transform | Test transform | Combined transform | Forest | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 136 | Fixed / aeon | 0.994 | 1.128 | 1.158 | 1.136 | 0.997 | 1.085 |
| 136 | Batch / aeon | 1.492 | 1.021 | 1.568 | 1.071 | 1.497 | 1.175 |
| 136 | Batch / Fixed | 1.497 | 0.943 | 1.371 | 0.972 | 1.471 | 1.038 |
| 111 | Fixed / aeon | 0.993 | 1.124 | 1.156 | 1.125 | 0.997 | 1.084 |
| 111 | Batch / aeon | 1.488 | 0.994 | 1.562 | 1.063 | 1.502 | 1.171 |
| 111 | Batch / Fixed | 1.537 | 0.937 | 1.387 | 0.974 | 1.492 | 1.036 |

Batch retained more columns on 133 of 136 datasets. The three exceptions
were ElectricDevices, PigArtPressure and PigCVP. The Spearman correlation
between the Batch/Fixed width and forest time ratios was 0.987, or 0.983 on
the standard subset. Median forest time per column fell by only 2.0%.

Summed over the 136, Batch saved 478 s on training transformation, spent
372 s more on test transformation and 1,177 s more on the forest. The net
cost was **1,072 s (2.4%)**. On the standard subset, the corresponding
figures were 406 s saved, 336 s and 928 s extra, and **859 s (2.1%)**
net extra. Totals use unrounded times.

## Check against existing resamples 0, 1 and 2

Use only datasets with all four methods on all three splits. Average
resamples within each dataset first, then weight datasets equally.
The follow-up results were already available when the snapshot was taken.

| Matched panel | aeon STC | Fixed | Batch | RDST | Batch / Fixed width | Batch / Fixed total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 133 / 142 | 83.713% | 83.625% | 83.649% | 85.616% | 1.472 | 1.048 |
| 108 / 112 | 85.596% | 85.535% | 85.541% | 86.870% | 1.532 | 1.049 |

## Why Batch retains more

[The replay](width_replay.py) scores 10,000 candidates once per training set
and random stream. All selection rules see the same coordinates, labels,
scores and batches of 100 within each stream. Fixed uses per-draw seeds and
Batch uses continuous draws. Both use the same CPU distance and information
gain kernels here. The replay reproduced the actual Hali widths for Fixed
and Batch on all ten datasets checked.

Fixed compares overlapping windows in heap order. Imagine three windows
from one series, each four points long, starting at 0, 3 and 6, with scores
increasing from left to right. The middle one can eliminate the first,
then lose to the third. The endpoints do not overlap, yet only the last
survives. Batch visits high scores first. It keeps the third, rejects the
middle, then keeps the first. The [regression test](tests/test_width.py)
reproduces this chain using the actual overlap routines.

The table sums retained columns over the eight original pilot datasets.
Each row uses one frozen stream. Ordered Fixed changes the traversal to
descending score, retaining the shorter-window tie preference. The next
two columns use Batch's stable tie rule and vary when the per-class quota
is applied. Only the last column uses unrounded scores.

| Draws | Fixed heap | Ordered Fixed | Cap before overlap | Cap after overlap | Batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 1,050 | 1,714 | 1,687 | 1,709 | 1,705 |
| Batch | 1,049 | 1,724 | 1,703 | 1,732 | 1,730 |

Overlap order accounts for most of the increase on this pilot. Fixed
never reached its class quota here. Changing the draw stream alone gave
almost the same aggregate width under the heap rule. Two targeted checks
illustrate where the explanation changes.

* On CBF, Fixed retained 42. Reordering its overlap pass raised this to
  114 on the same draws. Batch selection on those draws retained 116.
* On PhalangesOutlinesCorrect, Fixed reached its quota in 177 of 200
  class-by-batch merges. Both traversals retained 987. Moving the quota
  after the overlap checks raised 987 to 1,000 with the same stable ranking.
  Here quota timing matters.

For a separate timing check, I fitted 30-tree forests on the complete Batch
training matrix and on its highest-ranked prefix at Fixed's measured width.
Each comparison used three paired seeds, alternating fit order on one desktop
CPU thread. Across the eight pilots the median ratio of full to narrow fit
time was **1.57×**, ranging from 1.25× to 1.97×. Truncation changes which
features are available. This measures the cost of the extra columns in
these matrices. The Hali results use 200 trees.

## Next comparison

The [paired width study](MATCHED_WIDTH.md) was submitted to Hali on 14 December.
The [supervised pilot](SUPERVISED.md) assesses dilated shapelets with IG ranking.

Keep the existing estimators unchanged as controls. Compare full Batch with
a version that retains the top Batch features per source class up to Fixed's
observed per-class counts on the training split. Record any shortfall.
Use the same stream, scores, forest seed and CPU, and time selection,
test transformation and forest separately. This tests whether extra columns
justify their cost. The Fixed counts are an experimental control. A usable
default would need its own budget without fitting Fixed first.

## Reproduce

Use aeon `276368489` on the Python path. Copy Hali's `UCR-r0` and
`UCR-r1-29` result trees under the snapshot root. Use the two dataset lists
`UnivariateClassification142-Bakeoff2024.txt` and
`UnivariateClassification112-UCR2018Clean.txt` from
`ajb/fire` under `_tsml_research_resources/dataset_lists`. Put both lists
at that root. From the repository root in the tsml-eval environment, use
fresh filenames for the replay outputs.

```powershell
$root = 'local/stc-width-20261214'
$rdst = 'D:/Results/Universe/UCR/ShapeletBased/RDST/Predictions'
python -m tsml_eval._wip.shapelet_transform.width_report $root $rdst
python -m tsml_eval._wip.shapelet_transform.width_replay D:/Data/UCR "$root/width-replay-final.csv"
python -m tsml_eval._wip.shapelet_transform.width_replay D:/Data/UCR "$root/width-checks.csv" --skip-forest --datasets CBF PhalangesOutlinesCorrect
```

The report writes `width-by-split.csv`, `width-summary.csv` and
`width-paired.csv` under the snapshot root. It uses the STC publication
marker and checks method, seed, timing unit, versions within each resample
and ordered test labels. The files do not contain unique case IDs.
[The full benchmark analysis](STC_STUDY.md) still requires all 142 triplets.
