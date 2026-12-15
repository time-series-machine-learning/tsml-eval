# Sampling supervised dilated shapelets

**Keep the default for now.** Sampling powers of two gave the best mean
accuracy on 75 supplied UCR splits and a lower median paired runtime.
The accuracy advantage was small and the training pilot favoured another
rule. Both results need confirmation across splits.

## What changed

Use the UCR distance-and-count model, the usual point count (normally 11),
10,000 candidate proposals and the same minimum-distance information gain
ranking with a total budget of 1,000 retained templates. Keep the same
threshold rule, normalisation probability, overlap pruning, scaling and
Ridge classifier. Only the candidate proposals differ.

* **Default** uses the pinned aeon log-uniform dilation distribution.
* **Uniform** draws each feasible integer stride with equal probability.
* **Dyadic** draws uniformly from feasible powers of two including one.
* **Class-balanced** divides proposals as evenly as possible across source
  classes before sampling. Each class supplies its own cases and default
  stride draws. The merged candidates are scored against all training
  cases. All four methods already use per-class quotas at selection.

## Results on 15 December 2026

The [training pilot](sampling_screen.py) used the same 16 problems and three
stratified 80/20 splits within each training set as [the dilation
pilot](DILATION.md). Average splits within each dataset first. Accuracy
was 91.12% for default, 91.43% for class-balanced, 90.56% for dyadic
and 90.50% for uniform.

The supplied-split comparison used the [75 datasets](sampling_ucr75.txt)
with Hali resample 0 MinIG-Count fit plus prediction time at most three
seconds among the 140 UCR follow-up datasets. All default accuracies
matched the previous results. The panel includes 61 of the standard 112.
Fifteen datasets were also in the training pilot. All methods used seed 0.
We made no classifier choice per dataset.

| Proposals | Accuracy | Balanced accuracy | Wins / ties / losses vs default | Median time ratio | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 87.15% | 84.83% | — | 1.000 | — |
| Dyadic | 87.32% | 85.09% | 38 / 17 / 20 | 0.862 | 0.224 |
| Class-balanced | 87.31% | 84.88% | 26 / 22 / 27 | 1.032 | 0.794 |
| Uniform | 86.66% | 84.36% | 24 / 21 / 30 | 0.874 | 0.224 |

Compare each method to default with a two-sided paired Wilcoxon signed-rank
test on per-dataset accuracy differences rounded to 12 decimal places.
Apply Holm correction across the three alternatives. Dyadic gained 0.17
percentage points with a paired dataset bootstrap 95% interval of
−0.36 to +0.66 points (20,000 draws, seed 81). It gained 0.24 points
on the 60 problems outside the pilot. The archived RDST accuracy was
87.53% and STC 84.66% on the 75.

Time ratios are the median across datasets of each method's fit plus
prediction time divided by the default's. These are desktop measurements
using single-threaded fits and concurrent dataset workers. Pruning left
8,028 candidates on average with dyadic strides and 8,711 with default
sampling. This difference contributes to the measured cost.

## Reproduction

With aeon `276368489` on the Python path, give the runner a UCR directory
containing the exact suffixed dataset names. For the supplied split the
local study directory combines 64 datasets from D with the 11 missing
`_eq` and `_nmv` versions from Hali. Use fresh output filenames.

```powershell
python -m tsml_eval._wip.shapelet_transform.sampling_screen D:/Data/UCR pilot.jsonl
python -m tsml_eval._wip.shapelet_transform.sampling_screen local/stc-multiverse-core-20261215/ucr supplied.jsonl --supplied-list tsml_eval/_wip/shapelet_transform/sampling_ucr75.txt --workers 4
```
