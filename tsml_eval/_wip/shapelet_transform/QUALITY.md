# STC quality measures

The Phase 2 comparison holds the batch transform, sample stream, class
quotas, overlap policy, seed and Rotation Forest settings fixed. Each job
times independent fits in a reproducibly shuffled order after warm-up.
Tests verify all candidate coordinates, including discarded candidates, and
all supervised distance rows across the six runs.

| Selector | Ranking rule |
| --- | --- |
| Batch-IG | Source class versus rest, information gain at legal thresholds |
| Batch-BinaryF | Source class versus rest, F statistic |
| Batch-F | Multiclass F statistic |
| Batch-AUC | Absolute rank separation with half credit for ties |
| Batch-Random | Independent random priorities within the usual class quotas |
| Batch-IG-NoSource | Information gain excluding only the source case from scoring |

Random selection computes distances only for retained features. Its timing
includes computing the training matrix. The source-exclusion experiment
retains the true source distance in that matrix and skips candidates whose
source class would disappear. The two F measures coincide mathematically on
binary problems. Inspect multiclass results separately.

## Development screen

From the repository root with the pinned aeon source on the Python path, run
`python -m tsml_eval._wip.shapelet_transform.screen D:/Data/UCR local/stc-quality-screen.csv`.
The screen uses three stratified 80/20 splits of the training partition on
eight small datasets, 2,000 draws and up to 256 features. It reports both
accuracy and balanced accuracy. Average folds within datasets first.
It is exploratory and uses a smaller budget than the Hali run.

On 14 December 2026 the 144 local fits gave the following means. Each
dataset has equal weight. Wins, ties and losses compare each dataset's
mean balanced accuracy with Batch-IG.

| Selector | Accuracy (%) | Balanced accuracy (%) | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Batch-IG | 97.20 | 97.30 | — |
| Batch-BinaryF | 96.58 | 96.66 | 0 / 7 / 1 |
| Batch-F | 96.44 | 96.52 | 0 / 6 / 2 |
| Batch-IG-NoSource | 96.37 | 96.45 | 0 / 5 / 3 |
| Batch-AUC | 96.23 | 96.17 | 0 / 6 / 2 |
| Batch-Random | 94.08 | 94.04 | 0 / 4 / 4 |

ECG200 accounted for the entire gap between BinaryF and IG. Six datasets
are binary and several reached perfect accuracy, so this panel has little
power to distinguish multiclass scores. Retain IG as the reference pending
the full UCR comparison.

## Hali

From `~/Code/tsml-eval-stc-quality/tsml_eval/_wip/shapelet_transform` use
`~/.conda/envs/tsml-eval/bin/python hali.py check hali_quality.toml`.
The corresponding start command uses `start` in place of `check`.
The supervisor expects six test files per dataset, for resample 0 only.
Progress is in `~/tsml-slurm/stc-quality-r0/report.txt`.
The runs use 10,000 draws, batches of 100, default class quotas and
200 Rotation Forest trees on one CPU. Results go to
`~/Results/STC/Quality-r0/ShapeletBased`.

Run `python -m tsml_eval._wip.shapelet_transform.analyse ~/Results/STC/Quality-r0 ~/Code/tsml-eval-fire/_tsml_research_resources/dataset_lists/UnivariateClassification142-Bakeoff2024.txt --quality`
from the study worktree root. The five paired comparisons use Batch-IG
as the reference and adjust two-sided signed-rank p-values together using
Holm's method. Compare actual widths, transform time and total time alongside
accuracy. Reserve conclusions on sensitivity to resampling for later runs.
