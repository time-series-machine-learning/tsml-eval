# Threads for STRIDE on the CPU

22 Dec 2026, branch `ajb/stc-gpu`. `ClassFloorTransform(n_jobs=...)` and
`SimpleRotationForest(n_jobs=...)`; -1 is every core. The default is 1, so the experiments
and their timings are unchanged.

- **Same model.** Bit for bit, whatever `n_jobs` is (`tests/test_threads.py`). Threads share
  the candidates when scoring, the cases when computing features, and the trees when growing
  the forest. Each case adds its votes in tree order.
- **Numba.** The kernels are the single-thread ones with the GIL released, called from
  Python threads. Nothing extra is compiled.
- **Memory.** The forest holds the bootstrap trees of one wave, 4 per thread, at a time. Each
  thread also has its own work arrays and, in the transform, its own block of 256 cases.

FordA (3,601 cases, length 500), 6,000 draws, 2,000 shapelets, 64 trees and their bootstrap
trees, on the 8-core desktop while it was in light use, one run each:

| Threads | Scoring | Features | Forest |
|---|---|---|---|
| 1 | 8.9 s | 8.1 s | 17.9 s |
| 8 | 2.6 s (3.5x) | 1.7 s (4.8x) | 4.3 s (4.1x) |

In scoring, about 0.4 s of computing the first differences and Hilbert series stays on one
thread. The ridge does not take `n_jobs`; it follows the BLAS thread setting. The study
runner still asks for one thread.
