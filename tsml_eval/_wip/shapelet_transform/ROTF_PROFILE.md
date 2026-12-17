# Where Rotation Forest spends its time in STC

## Summary, 17 December 2026

Rotation Forest is about three quarters of STC's fit time. On split 0 of
the 168 collections with the Binary F features, HALI recorded 8.1 hours
of forest fitting, 2.7 hours of transform fitting and 0.4 hours of
prediction. Forest fit time tracks training cases × features (log-log
correlation 0.94).

Within the forest, the default entropy tree that searches every rotated
feature at every node takes 87-97% of the time once there are a few
hundred training cases. The per-group PCA work only dominates on tiny
problems. Prediction is negligible.

Swapping the base tree is therefore where nearly all the speed is. Once
the tree is cheap, the per-group sampling, PCA and rotation become the
next cost.

## Method

Features are STC checkpoint 1 (Floor100 + Hilbert, see `CHECKPOINT_CONFIG`
in `_quality_study.py`) on split 0, fitted locally with aeon `276368489`.
Coffee and CricketX dictionaries match the HALI and local floor + Hilbert
hashes. aeon's `RotationForestClassifier` ran with default settings,
seed 0, one thread. Each phase was timed by wrapping the aeon and sklearn
methods in the profiling process only. Wrapper overhead was under 0.1 s
per run. Every phase scales linearly with trees, so 20 trees suffice for
proportions (Coffee used 200). Three runs shared the machine, so absolute
times are slightly high.

Per tree, aeon RotF does the following.

1. Draw random groups of three features (`_generate_groups`).
2. For each group, choose a random number of classes, concatenate their
   cases for the group's columns and take half (`_sample_group_cases`).
3. Fit a PCA by eigendecomposition of the 3 × 3 covariance (`_GroupPCA.fit`).
4. Project all training cases group by group into a float32 matrix
   (`_transform_for_estimator`).
5. Fit `DecisionTreeClassifier(criterion="entropy")` on every rotated feature.

## Results

Shares are of fit plus predict time.

| Dataset | Train × features | Classes | Tree fit | Sampling | PCA | Rotation | Tree per tree | ms per group | Depth | Leaves |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coffee | 28 × 552 | 2 | 8% | 36% | 43% | 7% | 0.008 s | 0.40 | 1 | 2 |
| CricketX | 390 × 2,400 | 12 | 87% | 5.7% | 4.5% | 1.9% | 2.5 s | 0.36 | 9.4 | 64 |
| PhalangesOutlinesCorrect | 1,800 × 1,994 | 2 | 93% | 3.5% | 1.9% | 1.3% | 6.2 s | 0.53 | 15.9 | 107 |
| FiftyWords | 450 × 10,000 | 50 | 94% | 3.0% | 1.7% | 0.9% | 19.3 s | 0.29 | 9.3 | 102 |
| LSST | 2,459 × 2,800 | 14 | 97% | 1.1% | 0.5% | 0.8% | 30.0 s | 0.54 | 18.1 | 408 |

"ms per group" is sampling plus PCA per feature group. Group generation,
preprocessing and the remaining loop overhead are each under 0.3%.
Prediction is 0.1-3% of the total.

- **Tree.** Cost grows with training cases, depth and features searched.
  LSST's trees are 18 deep with 408 leaves, each node searching 2,800
  rotated features. At 200 trees LSST needs about 6,000 s of tree fitting
  here (2,900 s on HALI with the narrower base features).
- **Per-group loop.** Sampling plus PCA costs 0.3-0.5 ms per group, which
  is 700-3,300 groups per tree for our dictionaries. Sampling exceeds PCA
  everywhere except Coffee, because it slices and concatenates up to K
  class blocks. It grows with cases and classes.
- **After a cheaper tree.** If square-root feature sampling cuts tree time
  50-90 times, LSST falls from 30 s to roughly 0.4 s per tree, below its
  0.5 s of sampling and PCA plus 0.25 s of rotation.

An independent profile by Neon on LSST, ShapesAll at Min100 (12,000
features) and UCIActivity agrees. There the entropy tree took 92-97%.
Gini with square-root features cut tree time 71-92 times, and an ExtraTree
with gini and square-root features cut it 199-377 times. Sampling, PCA
and rotation then made up 86-95% of the remainder. Random orthogonal
rotations removed nearly all PCA time, but the per-tree saving over a
batched PCA is small, and both still pay for the rotation itself.

## Accuracy context

ExtraTrees (500 entropy trees, square-root features, no bootstrap, no
rotation) on the original Binary F features, split 0, with labels and
dictionaries matched:

| Collection | RotF | ExtraTrees | ExtraTrees − RotF (W/T/L) | Forest fit, median |
| --- | ---: | ---: | --- | --- |
| UCR (126) | 84.76 | 84.25 | −0.51 (38/25/63), p = 0.015 | 55 s vs 0.7 s |
| Multiverse (42) | 78.56 | 77.51 | −1.04 (13/8/21), p = 0.18 | 72 s vs 0.6 s |

ExtraTrees changes both the rotation and the tree, so it does not show
which change costs the accuracy.

## Next steps

1. **Swap the base tree, keeping the RotF rotation.** `base_estimator=`
   needs no new code. Run four swaps on the split-0 checkpoint transforms:
   - `DecisionTreeClassifier(criterion="gini", max_features="sqrt")`
   - `DecisionTreeClassifier(criterion="entropy", max_features="sqrt")`
   - `ExtraTreeClassifier(criterion="entropy", max_features=0.1)`
   - `ExtraTreeClassifier(criterion="gini", max_features="sqrt")`

   These separate the cost of losing the rotation from the cost of the
   tree.
2. **Replace the per-group loop once the tree is cheap.**
   - Draw one label-free row sample per tree, with the fraction drawn
     uniformly from 0.1 to 0.5 and capped at 512 rows.
   - Batch the 3 × 3 eigendecompositions and fuse the rotation in Numba.
   - Optionally use a feature subset per tree.
   - Bag each tree on its sample, which gives an out-of-bag estimate.
   - Keep random orthogonal rotations as a control.

   Earlier work found class sampling adds nothing but varying the row
   count helps (`ROTATION_FOREST.md`).

## Reproduction

Scripts, feature matrices and raw timings are in
`local/stc-binaryf-20261216/rotf-profile/`. `gen.py` builds the features,
`profile_rotf.py TREES FILES...` writes one JSON line per dataset,
`show.py` prints the breakdown and `cprof.py` gives a cProfile listing.
Run with `PYTHONPATH` set to the pinned aeon checkout and single-threaded
BLAS.
