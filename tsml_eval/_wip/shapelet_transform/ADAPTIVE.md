# Selecting local normalisation by information gain

Does choosing the representation for each sampled shapelet improve held-out
accuracy over the fixed 80% probability of local z-normalisation?

## Design

Use resample 0 of the retained UCR 129 and the selected Multiverse 48.
The two paired comparisons within each collection are

| Features for Rotation Forest | Fixed mix | Supervised choice |
| --- | --- | --- |
| Minimum distance | STC-Mixed-AllowOverlap | STC-Adaptive |
| Minimum distance and occurrence count | STC-Mixed-Overlap-Count | STC-Adaptive-Count |

Use the occurrence study's split, missing-value handling, dilation distribution,
11 points (short-series rule unchanged), overlapping spans, class quotas,
duplicate filtering and 200-tree Rotation Forest. Each worker is warmed up
separately. The run order varies by dataset. Compare accuracy, training and
prediction time, transform time and peak RSS within each collection.

All four fits sample the same 10,000 coordinates including strides. The fixed
mix scores one representation per draw. With `proba_normalisation="best_ig"`,
score both minimum distance vectors on the training set against the source
class. Raw matching wins only for strictly higher IG. Keep local normalisation
on exact ties. Only one version competes for a slot. Apply the chosen mode
unchanged at prediction. Counts are added after selection and have no role in
the score. There is no location feature.

Adaptive selection spends 20,000 scores on those 10,000 draws. This tests a
fixed sample budget. Extra search may increase training IG by chance. Use
held-out accuracy and measured cost to judge the trade-off. Record strict raw
wins, exact ties and the raw share among retained templates. Check identical
proposal hashes across all four fits and identical dictionaries within each
normalisation policy before accepting results.

## HALI

Use the pinned aeon checkout at `276368489` and the separate study worktree
`~/Code/tsml-eval-stc-adaptive-r0`. From this directory in that worktree run
`python hali.py start hali_adaptive_mv.toml` and
`python hali.py start hali_adaptive_ucr.toml`. Each job writes four files.
The controller checks all four before marking a dataset complete.

Run `python -m tsml_eval._wip.shapelet_transform.analyse ROOT LIST --stc-adaptive`
from the checkout root for each collection. Use
`~/Results/STC/Adaptive-UCR-r0` with the original UCR 142 list or
`~/Results/STC/Adaptive-Multiverse-r0` with `multiverse_core48.txt`.
Analyse complete collections using paired dataset bootstrap intervals and
two-sided Wilcoxon tests with Holm correction for the two comparisons.

## Resample 0 submitted on 16 December 2026

Both collections use tsml-eval `db3de9e3` and aeon `276368489`.

| Collection | Dataset jobs | First supervisor |
| --- | --- | --- |
| Multiverse 48 | 5422104–5422151 | 5422152 |
| UCR 129 | 5422153–5422281 | 5422282 |

The initial submissions used the TOML defaults. To allow backfill, the
minimum time for pending jobs was reduced only when the smaller window
exceeded 12 times the previous fixed-mix count fit and prediction time plus
10 minutes. Of the 177 jobs, 131 received one hour, 27 two hours, eight four
hours and four eight hours. Seven kept the original minimum. The requested
upper limit stayed at seven days. Slurm may assign a shorter limit on start.

Two local checks used the full sample and forest budgets. In each case the
fixed-mix dictionary matched the previous HALI occurrence study. Both
policies gave the same test accuracy within each feature set.

| Dataset | Strict raw wins | IG ties | Fixed raw retained | Adaptive raw retained | Distance accuracy | With count |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BeetleFly | 4270 | 1630 | 21/196 | 55/195 | 85% | 90% |
| InsectEPGSmallTrain | 9738 | 262 | 150/168 | 162/168 | 100% | 100% |

These are diagnostic cases. InsectEPGSmallTrain was chosen because the
previous fixed mix already retained a high fraction of raw shapelets.
