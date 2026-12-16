# Dilated STC with max pooling and PPV

Use resample 0 on the retained UCR 129 and Multiverse 42. Each dataset job
runs five isolated, warmed fits in seeded random order. Keep the 10,000
candidate coordinates, dilation, fixed length (11 points with the short-series
rule), 80% probability of local z-normalisation, overlap, class quotas and
200-tree Rotation Forest fixed. The random stream assigns 2,014 raw candidates
at seed 0. Retention is supervised and the final proportions can differ.

| ID | Classifier features per shapelet | Selection score |
| --- | --- | --- |
| A | Min mean squared distance and count | IG of minimum distance |
| B | Min mean squared distance and PPV | IG of minimum distance |
| C | Max energy-corrected dot product and PPV | IG of maximum |
| D | Max dot product and PPV | IG of maximum |
| E | Max dot product and PPV | Higher of IG of maximum and IG of PPV |

IG compares the candidate source class against all other training cases.
E computes both marginal scores and enters a candidate only once. Count
strict PPV wins before and after selection. Ties favour the maximum response.
Always supply both features. This tests whether PPV can find useful candidates
that maximum response misses. It also increases the chance of a high training
score, so judge it by held-out accuracy and cost.

For template s and window w, C computes s·w − ‖w‖²/2 directly. This equals
(‖s‖² − ‖s−w‖²)/2 even for raw or constant windows. C should recover B's
ranking and threshold hits in exact arithmetic. Record dictionary agreement
because floating-point ties can differ, and the forest sees a reversed feature.
D removes the energy correction. Its raw response can favour large amplitudes.

## Calibration

Choose another training series of the same class for each candidate, using the
source only for a singleton class. Use the same reference case and uniform
draw u in all five arms. For distances interpolate from percentile 5 to 10.
For responses interpolate from percentile 95 to 90. The cutoffs are specific
to the template and its matching mode, including raw values. Count strict
hits at every valid dilated start, dividing by the number of starts for PPV.
Keep each fitted threshold unchanged at prediction.

Pair calibration by proposal index before selection. Earlier occurrence runs
assigned thresholds in retention order. Rerun A and B for this comparison.
Check proposal, flag and calibration hashes across arms, identical ED
dictionaries and thresholds for A and B, and all candidate cutoffs for D and E.
The ED controls retain their early-abandonment search and compute occurrence
features after selection. C–E compute maximum and PPV in one scan per case
for every candidate and cache both training columns. Timings include calibration.

## HALI and reporting

Run `python hali.py start hali_pool_ucr.toml` or
`python hali.py start hali_pool_mv.toml` from this directory in the pinned
`~/Code/tsml-eval-stc-pool-r0` checkout. The controller checks all five
prediction files. Results go to `~/Results/STC/Pool-UCR-r0` and
`~/Results/STC/Pool-Multiverse-r0`.

From the checkout root run
`python -m tsml_eval._wip.shapelet_transform.analyse ROOT LIST --stc-pool`.
Use the original UCR 142 list or the selected Multiverse 48 list.
The analysis applies the exclusions from the respective HALI configuration.
On 16 December the controller cancelled six Multiverse jobs in each of the
pooling and calibration comparisons. The previous runtime gap was between
2.02 and 3.92 hours. Exclude BeijingPM10Quality_disc, BeijingPM25Quality_disc,
PenDigits, PhonemeSpectra, SpokenArabicDigits and WISDM. Use this checkout
for analysis since the original pinned runs predate the exclusions.
Report mean accuracy, paired wins/ties/losses, bootstrap intervals across
datasets, median paired runtime ratios, peak RSS and PPV selection rates.
Use Holm-adjusted two-sided Wilcoxon tests within each complete collection
for A→B, B→C, C→D, D→E, A→D and A→E. The 103 retained standard UCR problems
are a descriptive subset. Compare RDST and HC2 only on matched test cases.

## Submission on 16 December 2026

Pinned tsml-eval `8b56447d` and aeon `276368489`. Each job runs five fits.

| Collection | Jobs | First supervisor |
| --- | --- | --- |
| Multiverse 48 | 5428282–5428329 | 5428330 |
| UCR 129 | 5428331–5428459 | 5428460 |

To allow backfill, 159 pending jobs received shorter minimum time requests
based on the previous occurrence study. Each minimum exceeded 24 times the
prior count model fit and prediction time plus 20 minutes. The distribution
was 89 at one hour, 42 at two, 27 at four and one at eight. The other 18
kept the TOML defaults. Slurm can shorten the seven-day limit at dispatch.

Full-budget local checks reproduced the prior ED dictionaries with both ED
controls and the corrected dot product. PPV won for 125 of 199 retained
templates on BeetleFly and 6 of 168 on InsectEPGSmallTrain in E. Both were
diagnostic cases used in the earlier normalisation experiment.
