# The same LITE, trained faster

29 Dec 2026, Tony: "clone a copy to work with in tsml-eval and try all of the same model, just faster improvements", then
"queue that to run after the current runs finish and compare". Next stage, not the STRIDER paper.

## What changed

| Name | Networks | Change from aeon |
|---|---|---|
| `LITE-Memory` | 1 | aeon's code (`_lite_memory.py`), but Keras holds the best weights in memory; aeon saves the model to disk at every improvement |
| `LITE-Fast-1` | 1 | also our own training loop, which stays on the GPU for 100 epochs at a time (`_lite_fast.py`) |
| `LITE-Fast-6` | 6 | also all networks trained at once, as one network with six times the channels |
| `LITE-Fast-Views` | 6 | `LITE-Fast-6` with two networks on each of raw, differences and Hilbert; not in the run |

LITE is almost entirely depthwise convolutions, so networks can sit side by side without mixing. Each has its own weights,
order of cases, loss, learning rate and best epoch. The fixed filters' outputs never change, so they are computed once.
Only aeon's default settings are supported. LITEMV is not done yet.

## Checks (`tests/test_lite_fast.py`)

- `LITE-Memory` gives aeon's predictions (to 1e-5) from the same seed.
- From aeon's own starting weights and batch order, two networks trained together for four epochs give aeon's best losses (to
  0.2%) and predictions (to 0.005), with 1 and 2 channels, 2 and 3 classes and an uneven last batch.
- Otherwise starting weights and case order come from other random numbers, so results differ as another seed's would.

On goblin's CPU, 28 cases of length 286, one epoch of one network: aeon 317 ms, `LITE-Memory` 158, `LITE-Fast-1` 24,
`LITE-Fast-6` 19 (116 for all six). A GPU will differ.

## Run: `hali_lite_fast_ucr.toml` (426 fits) and `hali_lite_fast_xla.toml` (5 fits)

After `lite-views-ucr-r0`, whose networks `LITE-Raw-1` to `6` are aeon's code and give the baseline without new fits.

Comparison, fixed before any results, on 142 UCR problems, original split:

1. **Same model?** `LITE-Fast-6` against the mean of the six raw networks: balanced accuracy, accuracy and log loss, paired
   Wilcoxon. Single networks: `LITE-Fast-1` and `LITE-Memory` against the average score of the six. No test proves equality, so
   also report the mean difference with a 95% interval, and its spread beside that between two halves of the raw networks.
2. **How much faster?** Fit time for six networks: the sum over the six raw fits, six times `LITE-Memory`, six times
   `LITE-Fast-1`, and `LITE-Fast-6`, in total and by training set size. The logs give each job's GPU, since Hali has two types.
3. XLA against plain mode on five problems.
