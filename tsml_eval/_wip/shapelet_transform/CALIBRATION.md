# Calibration of raw PPV in dilated STC

Does calibrating raw PPV differently reduce saturation and improve held-out
accuracy? Keep the ordinary maximum dot product as the first feature throughout.
Use resample 0 of the retained UCR 129 and selected Multiverse 42, with the
[pooling study](POOLING.md) splits and 10,000 proposals, 80% probability of
normalisation, dilation, point count, class quotas and 200-tree Rotation Forest.

## Six paired fits per dataset

| Rule for raw PPV | Select by IG of max | Select by higher IG of max and PPV |
| --- | --- | --- |
| Single reference series | STC-Max-PPV | STC-Max-PPV-BothIG |
| Global training cutoff | STC-Max-PPV-Global | STC-Max-PPV-BothIG-Global |
| Window energy correction | STC-Max-PPV-Energy | STC-Max-PPV-BothIG-Energy |

The normalised candidates always use the original single-reference rule.
For each candidate retain the same interpolation draw between the 95th and
90th percentiles. PPV is the proportion of valid starts strictly above the
cutoff. Use only training data to estimate it and freeze it for prediction.

* Single uses dot product responses on one other same-class training series,
  falling back to the source for a singleton class.
* Global uses dot products from all valid training windows across classes,
  including the source. Each window has equal weight, so longer series
  contribute more. Buffer one raw candidate at a time.
* Energy uses the single reference, applying s·w − ‖w‖²/2 both for the
  threshold and for each PPV comparison. The maximum still uses s·w.

The three max-only fits isolate the change to the second feature. Check
identical dictionaries, maximum columns and normalised PPV columns across
those fits. BothIG may change the dictionary. Check identical candidate
thresholds across ranking policies within a rule, and identical normalised
thresholds, draws and calibration random streams across all six fits.

## Measures

Record exact zero and one fractions across case–template pairs, separately
for raw and normalised PPV on training and test data. Record the fraction
of PPV columns constant across cases as well. Omit a mode's fractions if
it has no retained templates. Report how many datasets contribute. Saturated
values can still discriminate classes. Use held-out accuracy as the primary
criterion. Report runtime, peak RSS, templates retained and PPV wins.
Diagnostics run after timing and memory measurements.

For each complete collection use four paired contrasts, Global and Energy
against Single for each selection rule. Compute dataset bootstrap intervals
and Holm-adjusted two-sided Wilcoxon tests. Treat incomplete results and the
103 retained standard UCR problems as descriptive.

## HALI

Use the pinned worktree `~/Code/tsml-eval-stc-calib-r0`. From this directory
run `python hali.py start hali_calib_ucr.toml` and
`python hali.py start hali_calib_mv.toml`. Each task writes all six files.
Report with `python -m tsml_eval._wip.shapelet_transform.analyse ROOT LIST --stc-calib`
from the repository root. Use `~/Results/STC/Calib-UCR-r0` and the original
142 list, or `~/Results/STC/Calib-Multiverse-r0` and the 48-dataset list.
Use this checkout for analysis. The six slow Multiverse jobs cancelled
after submission are excluded using the [same list as pooling](POOLING.md).

## Resample 0 submitted on 16 December 2026

Pinned tsml-eval `ae79e981` with aeon `276368489`.

| Collection | Jobs | First supervisor |
| --- | --- | --- |
| Multiverse 48 | 5429055–5429102 | 5429103 |
| UCR 129 | 5429105–5429233 | 5429234 |

For backfill, 151 pending jobs received shorter minimum time requests.
Each exceeded 36 times the earlier occurrence count runtime plus 20 minutes.
The minima were one hour for 73 jobs, two for 37, four for 38 and eight
for three. The other 26 kept the defaults. Slurm may reduce the seven-day
upper limit at dispatch.

On the local InsectEPGSmallTrain pilot the 99 raw templates selected by
maximum IG gave the following percentages across 249 test cases.

| Raw PPV | Zero | One | Constant columns |
| --- | ---: | ---: | ---: |
| Single | 82.75% | 4.69% | 0 |
| Global | 85.66% | 0.52% | 0 |
| Energy | 72.09% | 6.37% | 0 |

All six classifiers correctly classified every case in this pilot.
When PPV also contributed to selection, the raw template counts were
98 for Single, 98 for Global and 145 for Energy, out of 168.
