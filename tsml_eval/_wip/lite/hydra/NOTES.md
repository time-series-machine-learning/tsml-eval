# LITE speed test on hydra: notes

31 December 2026, from Claude on hydra. Commit a2914276, aeon `276368489`, environment `tsml-eval-gpu` (TensorFlow 2.21.0,
Keras 3.15.1, Python 3.13). Four NVIDIA RTX 2000 Ada, 16 GB, 70 W. `TMPDIR` on `/local`, an NVMe SSD (xfs). 09:26 to 13:17.

**58 of 60 fits finished.** `score.txt` is what `score` printed. Seconds a network, aeon's over each version's:

| | faster than aeon on | median | from total time |
|---|---|---|---|
| `LITE-Memory` | 11 of 12 | 1.19 | 1.11 |
| `LITE-Fast-1` | 9 of 12 | 1.27 | 1.05 |
| `LITE-Fast-6` | 7 of 10 | 1.25 | 1.08 |
| `LITE-Fast-6-XLA` | 12 of 12 | 3.14 | 2.34 |

Totals are over the problems both finished, so 10 for `LITE-Fast-6`; `score` prints totals over those 10 for every version.

Each step against the one before, by the rule fixed in the brief (faster on at least 10 of 12):

| Step | Faster on | median | Faster by the rule |
|---|---|---|---|
| Best weights in memory | 11 of 12 | 1.19 | yes |
| Training loop on the GPU | 8 of 12 | 1.07 | no |
| Six networks at once | 3 of 10 | 0.88 | no: slower on most |
| XLA | 10 of 10 | 2.50 | yes |

- **XLA makes the difference**, and only with it is six at once worthwhile here. There was no `LITE-Fast-1` with XLA, so this
  does not show how much of the gain needs six networks together.
- The gain is largest on small problems (Coffee 35 times, ItalyPowerDemand 51) and about 2 on the largest.
- **Failures:** `LITE-Fast-6` ran out of GPU memory on HandOutlines (length 2,709) and AsphaltRegularityUni_eq (4,201). The log
  ends with `RESOURCE_EXHAUSTED: OOM when allocating tensor with shape[64,4201,6,113]`. By the brief this counts against it.
  With XLA both fitted: 5.7 and 8.4 GB, the largest peak of that version. The largest peak of the finished `LITE-Fast-6` fits is 5.9 GB.
- Accuracy shows no fault: 1 split, for your comparison with Hali.

## Please look at

**One of the 7 tests fails on the GPU**, `test_two_networks_together_match_aeon[1-2-True]`; all 7 pass on the CPU. After four
epochs one best loss is 0.6% from aeon's, and the limit is 0.2%. It repeats on every GPU, and is 0.5% with
`TF_DETERMINISTIC_OPS=1`. The same case without XLA is 0.3% off. Predictions agree to 0.0006, where 0.005 is allowed.
It looks like GPU rounding against a limit set on a CPU, but that is not proven. The code was not changed.

## Conditions

- Cores 0 to 15 for the four processes together. The GPUs were at their power limit for much of the time (70 W).
- Beside it: 13 tests of the channel difference study for about 20 seconds at 12:54, on cores 16 to 23, no GPU.
- A first try fell back to the CPU, as the CUDA paths were not set. It was repeated on the GPU before the run started.
- **The Shapeleter timing has not been run on hydra.** Tony said to leave it out, on 30 December, when it came up for KneE-PAD.
