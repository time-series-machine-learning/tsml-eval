# Supervised shapelets, dilation and length

**Dilation helped more than varying the number of points in the training
pilot.** Keep aeon's short default as the reference pending the full Hali
results. Longer templates survived IG selection more often, but performed
no better when evaluated separately on this panel.

**Deferred work.** Revisit alternative shapelet sampling schemes only
after we settle the dilation decision.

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
existing Universe RDST files and reports the 142 and standard 112 panels.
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
