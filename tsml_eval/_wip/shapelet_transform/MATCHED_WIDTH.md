# Matched width and supervised shapelet selection

## Hali resample 0

The [paired job](width_compare.py) tests the value of the additional Batch
shapelets. The separate [supervised pilot](SUPERVISED.md) tests ways to
close the accuracy gap to RDST.

On 14 December 2026 at 19:38 UTC the Hali controller submitted 142 tasks
for `stc-width-r0` from `~/Code/tsml-eval-stc-width` at `4cba65a1`. This is
a separate worktree pinned to aeon `276368489`. The [config](hali_width.toml)
allows resample 0 only, one CPU per dataset, with a 2,000-task user queue
budget. The resample 1–29 and quality holds remain in force.

* Fit Fixed on training data to obtain the retained count in each source
  class after overlap and duplicate removal. Record this calibration time
  separately. No test data or predictions enter these counts.
* Fit Batch once with seed 0, information gain (IG), 10,000 draws and
  batches of 100. Both arms use the same discovery time and training matrix.
* **Batch-Full** uses all retained features. **Batch-Matched** takes the
  highest-ranked features in each class up to Fixed's count. Break ties
  in Batch order. If Batch falls short, record the shortage for that
  class and leave the slot empty. Records include all per-class counts.
* Repack the selected templates before transforming the test data.
  Time selection, test transform and 200-tree Rotation Forest independently.
  Both forests use the same seed. The order of the two arms is randomised
  deterministically by dataset after synthetic warm-up.
* Measure matched minus full test accuracy in percentage points. Average
  over datasets, with one two-sided paired signed-rank test when all 142
  are complete. Report the standard 112 subset descriptively. Include all
  pairs and report the number meeting the exact targets. The runtime ratios
  are medians of matched divided by full seconds on the same dataset.
  Compare the two arms excluding calibration to isolate the width change.
  Also report the cost of acquiring the targets with a separate Fixed fit.

### Checking results

Read `~/tsml-slurm/stc-width-r0/report.txt` on Hali. Both files in
`~/Results/STC/Width-r0/ShapeletBased` are required per dataset.
The initial arrays were 5410267–5410408. The existing backfill rule
applied to 97 waiting jobs, 65 with a two-hour minimum and 32 with a
six-hour minimum. See `~/tsml-slurm/stc-width-r0/stc-backfill-5410267-5410408.tsv`.
The remaining 45 kept the seven-day request. Slurm can shorten the
allocation for backfill. There is no model time contract.

Run [the analysis](analyse_width.py) on a local copy of the result tree.
The lists folder contains the original 142 and 112 text files. The reader
checks the per-class targets and shortfalls, shared training times, provenance
and ordered labels against the same resample of Universe RDST. It writes
`matched-by-dataset.csv` and `matched-summary.csv` under the result root.

```powershell
$lists = 'local/stc-width-20261214'
$rdst = 'D:/Results/Universe/UCR/ShapeletBased/RDST/Predictions'
python -m tsml_eval._wip.shapelet_transform.analyse_width D:/Results/STC/Width-r0 $lists $rdst
```

## Desktop check

The eight datasets from [the original pilot](screen.py) were also run locally
on their supplied splits using the Hali runner and full model budgets. This
small panel was run separately from the cluster experiment. All eight full
widths and accuracies matched the previous Hali Batch results. All eight
Fixed widths matched and there were no per-class shortfalls.

| Full Batch | Matched Batch | RDST | Matched wins / ties / losses |
| ---: | ---: | ---: | ---: |
| 95.93% | 95.73% | 97.67% | 2 / 4 / 2 |

The median ratios were 0.582 for retained count, 0.644 for test transformation,
0.622 for forest time and 0.728 for total time. **Including calibration, the
median total ratio was 1.351.** These exploratory desktop timings include
other local CPU activity. The paired Hali run is the primary experiment.

## Updated baseline for comparison

The 19:42 UTC snapshot of the original [resample 0 study](STC_STUDY.md)
has 137 complete datasets. Crop is the only missing standard dataset.
AsphaltPavementTypeUni_eq, AsphaltRegularityUni_eq, KeplerLightCurves and
PhoneHeartbeatSound are the other outstanding datasets.

| Paired sets | aeon STC | Fixed | Batch | RDST | RDST minus Batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 137 / 142 | 83.084% | 83.040% | 83.080% | 85.378% | +2.298 pp |
| 111 / 112 | 84.889% | 84.734% | 84.659% | 86.524% | +1.865 pp |

RDST led by at least five points on 35 of the 137. The largest differences
were on PickupGestureWiimoteZ_eq (+22.00 points), Wine (+14.81), ArrowHead
(+12.00), Tools (+11.94) and DodgerLoopDay_nmv (+11.69). Avoid using these
test differences to tune feature rules. The supervised screen uses separate
validation splits of the training sets.
