# STRIDE's transform on a GPU

22 Dec 2026, branch `ajb/stc-gpu`. Aim: very large collections (MONSTER). The design of
STRIDE is unchanged.

- **Several channels, lengths and the ablation options** (24 Dec, `ajb/stc-strider-gpu`, on the
  current STRIDER). A shapelet's response is the sum of its channels' responses, added in a fixed
  order. Tests give the CPU's dictionary, thresholds and features with 1 to 3 channels, mixed
  lengths, unequal series and scoring on a sample.
- **Use.** `ClassFloorTransform(..., device="cuda")`. `device=None` is the CPU kernel.
- **What moves.** Scoring the candidates and computing the features (`_torch_kernel.py`).
  Shapelets with the same dilation and normalisation flag are pooled in one batched matrix
  product, over all channels. Drawing, ranking and selection stay on the CPU, in shared code.
- **Precision.** Float64, so the model is the CPU's up to rounding. Float32 is not used
  (Tony: test 32-bit scoring separately, after the 0.4 candidate's run).
- **Agreement.** Same dictionary and features in the tests and on ECG200, Adiac and
  BasicMotions (PyTorch on the CPU, at most 2,000 draws). PhalangesOutlinesCorrect: same
  dictionary, two PPV values differ (0 on the CPU, 0.29 here). The responses there tie with
  the cutoff and rounding in the matrix product pushes them over it. ACSF1: same
  1,000 shapelets kept, in a different order, because at least one score differs. With one
  dictionary, MAX differs by up to 3e-6 and PPV by up to 0.2 (25 of 100,000 values). Where
  they differ, up to 25 z-normalised values of each were checked in 50-digit arithmetic: the
  new kernel was right to 1e-14 and the CPU kernel was the one that was off. The likely cause
  is `_inverse_std` losing digits on nearly flat windows.
- **Speed.** Not measured on a GPU. PyTorch on one CPU thread is much slower than the Numba
  kernel, so `device="cpu"` is for tests only. `gpu_check.py` times both on real problems.

## The rotation forest

`TorchRotationForest` (`_torch_forest.py`) is `SimpleRotationForest(sampling="tree")` on a
device. It is a separate class. STRIDE's head still uses the CPU forest.

- **Method.** All nodes of many trees grow together, a level at a time. Splits are exact, not
  binned: the rows are sorted by feature, node and value, and the Gini gain of each cut comes
  from running sums. The memory does not depend on the number of classes.
- **Same rules as the CPU forest.** Same rotations for the same seed (up to sign), features
  per node, handling of constant features, thresholds and bootstrap train estimates. The
  features tried at a node come from another random stream, so the trees differ as with
  another seed. Arithmetic is float32.
- **Accuracy.** Seven UCR problems (up to 399 cases and 37 classes) on STRIDE features, 3 to 5
  seeds each: test accuracy higher than the CPU forest on five and lower on two, by 3.5
  (MiddlePhalanxTW) and 1.6 (Adiac). With 12 new seeds those two were 1.5 and 0.3 higher, so
  no difference was found. Larger problems are untested.
- **Speed.** Not measured on a GPU. On one CPU thread PyTorch is about 10 times slower than
  the Numba forest, so `device="cpu"` is for tests.
- **Memory.** The features (4 bytes each: 16 GB for a million cases and 2,000 shapelets),
  plus about 5 GB of working space at the default `max_values`.

Not done: any run on a real GPU, the forest and ridge of STRIDER's head on the device (the
ridge runs on the CPU), and reading series that do not fit in memory. First differences and
Hilbert are computed on the CPU and sent to the device; move them only if timing shows they
matter. The whole training set is held in memory as float64 with its added series: about 40 GB
for a million cases of 3 channels and 540 points.
