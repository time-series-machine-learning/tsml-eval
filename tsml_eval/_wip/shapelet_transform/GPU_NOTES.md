# GPU options for ShapeletTransformClassifier

14 December 2026 · Feasibility notes for `ajb/stc` · CPU evidence only

**Prototype the distance calculation on one GPU and keep Rotation Forest
on the CPU initially.** Long series are the most promising target. Keep
the CPU path for small jobs and single predictions. A faithful GPU version
of both components would be a separate engineering project.

## How much could it save?

These are the first nine complete Hali resample 0 comparisons at 14:17 UTC.
They favour small jobs that Slurm could schedule quickly. Each timed
STC-Batch run used one CPU, 10,000 candidates, batches of 100 and 200 trees.
The [driver](compare.py) excludes loading and warm-up. Transform time includes
both training and testing. The remaining time covers the forest and small
amounts of data preparation.

| Dataset | Transform (s) | Rest of STC (s) | Transform share | STC speedup if transform is 10× faster |
| --- | ---: | ---: | ---: | ---: |
| SmoothSubspace | 0.50 | 5.74 | 8% | 1.08× |
| Chinatown | 0.09 | 0.61 | 13% | 1.13× |
| ItalyPowerDemand | 0.34 | 1.52 | 18% | 1.20× |
| Covid3Month_disc | 1.53 | 4.98 | 23% | 1.27× |
| ECG200 | 2.16 | 2.52 | 46% | 1.71× |
| Coffee | 1.24 | 1.33 | 48% | 1.77× |
| BME | 1.23 | 1.17 | 51% | 1.86× |
| BirdChicken | 6.86 | 1.16 | 86% | 4.35× |
| BeetleFly | 8.27 | 1.34 | 86% | 4.43× |

For measured times T and R, model the speedup as
`(T + R) / (T / a + R / b + overhead)`. Here a and b are hypothetical
speedups of the **whole** transform and remaining work. A fast distance
kernel accelerates only part of T. With zero extra overhead the nine runs
give these scenarios.

| Transform | Rest | Median STC speedup | Speedup for the sum of times |
| ---: | ---: | ---: | ---: |
| 5× | unchanged | 1.59× | 1.72× |
| 10× | unchanged | 1.71× | 1.89× |
| unchanged | 2× | 1.37× | 1.31× |
| 10× | 2× | 3.17× | 3.43× |

On SmoothSubspace, even a 10× transform saves just 0.45 s before overhead.
On BeetleFly it saves 7.45 s. Prediction alone took 0.05–0.22 s per entire
test set on these nine. The first target should be training.

**Check after 23 complete triplets at 14:21 UTC.** The median transform
share was 48.2% for STC-Batch, compared with 68.8% for aeon and 70.5% for
STC-Fixed. A hypothetical 10× faster transform gives a median 1.77× for
STC-Batch and 1.87× over the sum of times. Even eliminating transform
time entirely would give a median 1.93× on this early subset. The 2×
target below applies to expensive individual problems.

**Where the archive time goes.** In separate Hali accounting for Universe
STC-aeon since 12 December, the ten costliest datasets accounted for 71% of
the sum of per-dataset median job durations across 142 datasets. KeplerLightCurves
and AsphaltRegularityUni_eq alone contributed 44%. These jobs include train
estimates, startup and resampling. They guide workload selection. Recalculate
the shares from STC-Batch timings as larger jobs finish.

## Shapelet transform

[Local profiling](PROFILE.md) put 92–99.9% of serial candidate processing
in window matching. The [batch transform](_batch_shapelet_transform.py)
already separates sampling, scoring, stable selection and cached rows.
Use this implementation as the CPU reference. Preserve candidate IDs and
the order of each logical batch even if GPU work is reordered.

1. Start with a fixed dictionary and a batch of queries. Then reuse the
   same kernel to compute a training distance row for each candidate.
   Upload packed series once. Tile over case and candidate pairs, reduce
   the minimum on the device and return only the distance rows. A
   [CuPy RawKernel](https://docs.cupy.dev/en/stable/reference/generated/cupy.RawKernel.html)
   is one route to a small optional CUDA prototype.
2. Keep the existing CPU RNG, template construction, tie-aware IG, stable
   ranking, class quotas, overlap filtering and cache initially. Moving all
   10,000 rows back for Crop costs 576 MB in FP64 over 100 batches. Measure
   those transfers and synchronization. Only consider device scoring and
   retaining the winners on device if transfers become limiting.
3. Compare two approaches on identical draws. First mirror the CPU rolling
   statistics, tap order and early abandonment. Then try a tiled scan with
   threads cooperating on windows and a minimum reduction. Different early
   exits can leave GPU lanes idle. Group similar lengths for scheduling
   without changing the lengths sampled. For non-flat, equally long
   z-normalised vectors, mean squared distance equals twice one minus
   correlation. Using this identity changes rounding near a perfect match.
   See [NVIDIA on divergence, precision and transfers](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/).

A materialised FP64 array of all per-tap differences for a hypothetical
batch of 100 length-2,384 templates on KeplerLightCurves would require
4.18 TB (920 cases × 100 × 2,384 starts × 2,384 taps × 8 bytes).
The final minima take 0.736 MB. A sliding view alone does not allocate
the large array, but a broadcast subtraction can.

[Chang et al. (ICDM 2012)](https://doi.org/10.1109/ICDM.2012.132) demonstrated
GPU shapelet discovery using dynamic programming. Their search and baseline
differ from this randomised, early-abandoning transform. Their speedup
cannot be applied to STC.

## Rotation Forest

The [pinned aeon implementation](https://github.com/aeon-toolkit/aeon/blob/276368489fb26369ff38ce7195ac449e3053bc48/aeon/base/_estimators/sklearn/_rotation_forest.py)
removes constant features, min-max scales the remainder and generates a
different permutation for each tree. It samples classes and cases for
each group of three features, diagonalises a 3 × 3 covariance matrix,
rotates the data, then fits a scikit-learn entropy tree on float32 inputs.
At 1,000 useful features and 200 trees that means 66,800 small PCA fits.

For a rough breakdown, I profiled the existing forest fit on a desktop
with one CPU thread, aeon `276368489`, scikit-learn 1.7.2 and Python
`cProfile`. The first three inputs are training matrices from STC-Batch
on the official split with 10,000 draws, seed 0 and 200 trees. The stress
test uses 10 trees, independent uniform features (seed 42) and four cyclic
labels. Percentages are cumulative time in each disjoint call divided by
forest fit time. Other work is omitted. Instrumentation affects small calls.

| Matrix | Cases × features | Sample cases¹ | Fit PCA | Apply rotations | Fit trees |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmoothSubspace | 150 × 289 | 18.7% | 23.8% | 2.9% | 49.9% |
| ECG200 | 100 × 199 | 24.0% | 33.9% | 3.3% | 31.4% |
| BeetleFly | 20 × 170 | 30.2% | 44.0% | 3.5% | 12.2% |
| Synthetic stress test | 2,000 × 1,000 | 1.2% | 0.8% | 0.4% | 97.3% |

¹ `_sample_group_cases` includes choosing classes and rows and gathering
the group data. Feature permutation is separate. Synthetic noise can force
deep trees. Confirm this breakdown on Crop or ElectricDevices.

- **Rotations alone have little scope here.** Even free application would
  save under 4% of the measured forest fit. To target PCA, batch many
  groups and trees together. [cuSOLVER](https://docs.nvidia.com/cuda/cusolver/index.html)
  supports batched symmetric eigensolves. Preserve variable sample counts,
  retries for degenerate groups, component order, sign convention and RNG
  consumption. Near-tied eigenvalues can change the basis.
- **Keeping CPU trees has a transfer cost.** Each tree sees a different
  matrix. On Crop, 7,200 rows × about 1,000 columns × 200 trees × 4 bytes
  is about 5.8 GB returned to the CPU across a fit. Stream in blocks if
  testing this option. The hybrid with the whole forest on CPU needs only
  one shared final training matrix once candidate selection is complete.
- **Full GPU training is the hard part.** A faithful implementation needs
  per-tree features, equivalent entropy splits and tie handling, seeded
  feature ordering and probability averaging. Universe train estimates
  also require the separate bootstrap and out-of-bag path. The
  [cuML random forest](https://docs.nvidia.com/cuml/latest/api/generated/cuml.ensemble.RandomForestClassifier/)
  uses quantile splits by default and lacks aeon's per-tree rotations.
  It could be tested as a separately named classifier. Its results would
  answer a different accuracy question.
- **Prediction** could reuse exported tree nodes, group indices, means and
  rotation matrices on device. Try that only for large query batches.
  A single query pays setup costs and has little parallel work per tree.

## Effort and proposed decision

Rough engineering estimates for one experienced CUDA developer with a
working environment. They exclude queue delays, review and release work.

| Scope | Effort | Decision |
| --- | --- | --- |
| Fixed, equal-length distance kernel and CPU parity checks | 3–5 days | Start here |
| Batched training, cached rows, test transform, CPU forest | 2–4 weeks total | Continue if matching and total times improve |
| Broader transform support for ragged data, contracts, fallback and packaging | 1–2 further months | Depends on the crossover with multicore CPU |
| Batched PCA and rotations with CPU trees | 2–4 further weeks for a prototype | Defer until a large real profile justifies it |
| Faithful GPU tree training and prediction, including train estimates | Several engineer-months, high uncertainty | Defer |

## Proposed Hali pilot

The GPU partition advertises `L40S` and `rtx6000`.
Start on a single L40S and record the exact card, driver, peak device memory
and CPU allocation. The existing GPU environment lists aeon 1.5.0 and
scikit-learn 1.7.2. Use a separate environment matching the CPU study's
aeon `276368489` and scikit-learn 1.9.1. Keep Universe untouched.

1. Use SmoothSubspace as a short control, BeetleFly for long series with
   few cases, KeplerLightCurves for expensive matching and Crop for many
   short cases. Compare against one CPU and the best practical multicore
   CPU run. Measure cold startup separately, then five paired warm repeats.
   Use [synchronised GPU timing](https://docs.cupy.dev/en/stable/user_guide/performance.html)
   and end-to-end wall time including transfers. Report fit, prediction
   for one query and batches of up to 128, complete test time and archive
   throughput. Track completed datasets per hour across concurrent CPU
   jobs as well as elapsed time for a single GPU job.
2. Start in FP64. Test exact source matches, tied distances, flat and
   large-offset windows, the last valid start, short queries and multiple
   channels. Check distance errors against direct enumeration, followed
   by IG ties, selected IDs in order, train/test matrices, predictions and
   probabilities. A tiny error can change selection. Investigate the first
   divergence before pooling results. Treat FP32 as a separate trial.
3. As a proposed decision rule, pursue the full transform only if the
   **complete classifier** is at least 2× faster on an expensive real
   workload against a competitive CPU baseline with acceptable parity.
   Include queue delays separately when deciding where to run the archive.
   Revisit the forest only after measuring how much time is left there.
