# STRIDE's transform on a GPU

22 Dec 2026, branch `ajb/stc-gpu`. Aim: very large collections (MONSTER). The design of
STRIDE is unchanged.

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

Not done: shapelets over several channels (refused for now), first differences and Hilbert
on the device, reading series that do not fit in memory, the ridge in blocks from the
device, a cap on the cases per tree.
