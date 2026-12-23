# Shapelets from other problems (side study, 23 Dec 2026)

Does a shared pool of shapelets from other problems add anything to STRIDE 0.4? A first,
cheap test of transfer learning. **Handed to orc on 23 Dec (Iridis 6).** Branch
`ajb/stc-shapelet-pool`. Univariate only, separate from the main plan.

## Arms

All use STRIDE 0.4: 10,000 draws, the same scoring, class floor, features and head.

| Arm | Shapes of the candidates |
|---|---|
| `STRIDE-Own` | the problem's own: exactly 0.4 |
| `STRIDE-Pool` | all from other problems |
| `STRIDE-Half` | 5,000 own, 5,000 from other problems |
| `STRIDE-Random` | all from random walks, no data at all |

Each also runs with only 10 and 5 training cases per class (`-N10`, `-N5`; the same cases
for every arm), where a problem has fewest shapelets of its own.

Arms are paired draw by draw. A pool candidate replaces only the shape: class, channel
(raw, difference or Hilbert), dilation, normalisation flag and PPV reference are those of
the draw it replaces. Shapes come from the same representation they were found in. The
floor's extra draws come from the pool in the same proportion.

## The pool

`build_shapelet_pool.py` fits the 0.4 transform to the default training split of each
problem and keeps up to 300 shapes, taking the classes in turn, best F first. Test cases are
never read for this. Near duplicates (correlation above 0.95) are dropped. The random pool
has 10,000 shapes per representation, with the same rule for near duplicates.

**Leakage.** A problem never sees shapes from its own family (`FAMILIES` in
`_shapelet_pool.py`), because many UCR problems share recordings. Near duplicates are
dropped after the family is removed. A check for identical series in the .ts files found
12 families sharing series and none missing from the list, apart from trivial flat or
one-spike series. It covered the problems stored under 60 MB on goblin and only the first
60 points, so the list also relies on what the problems are.

## Deciding

Set before any results. UCR 142, per-problem means over resamples 0 to 4, balanced
accuracy, paired Wilcoxon, with UCR 112 and the extra 30 also shown.

1. **Pool against Random** says whether anything transfers. No difference: stop.
2. **Half against Own** says whether it is useful in STRIDE.
3. The same two questions at 10 and 5 cases per class.

Pool can beat Random because its shapes are real or because they were chosen by F
elsewhere. If it does, add real windows chosen at random to separate the two.

If it works: a larger pool with MONSTER as a source, then learning which shapes and
dilations to try first, and fewer draws for speed.

## Half own, half random walks (added 23 Dec)

`Half` beat `Own` at 10 and 5 cases per class, but `Random` did as well as `Pool` there, so the
gain may come from variety and not from the borrowed shapes. `STRIDE-HalfRandom` (and `-N10`,
`-N5`) replaces the same draws as `Half`, with shapes from random walks. 2,130 tasks on Hali,
`hali_shapelet_pool_half_random_ucr.toml`; the other arms are the stored Iridis results.

Set before any results (balanced accuracy, UCR 142, resamples 0 to 4, paired Wilcoxon):

1. `Half` not significantly better than `HalfRandom` at any size: drop transfer learning.
2. `HalfRandom` significantly better than `Own` at 10 and 5 per class, and not worse with all the
   cases: a gain for small training sets that needs no pool. Then consider it for STRIDER.

`random.npz` is made from a seed. Rebuilt on goblin, `STRIDE-Random` gave the stored Iridis
predictions on 5 of 5 fits.

## Checks

- With no pool shapes the fit keeps 0.4's shapelets, cutoffs, scores and features exactly.
  `STRIDE-Own` gives the same probabilities as `STC-C3-Lean-S1000-K2000` run on the same
  machine (ItalyPowerDemand, resample 2, difference 0). Against the stored Iridis results:
  up to 0.015 there, with no changed predictions, and below 0.0001 on three others.
- Pool shapelets' MAX, PPV and F match a direct calculation.
- Series shorter than 22 points use fewer than 11 points in 0.4 (SmoothSubspace, 7). They
  take the pool's shapes resampled to that length, and give no shapes to the pool.

## To run

About 9 core-hours for the four full arms (0.4 takes 27 minutes for one resample of UCR
142). The small-sample arms have not been timed; they should cost less per fit. 8,520 result
files, so check the Scratch file quota first.

    cd ~/Code/tsml-eval-stc-pool          # a new worktree of ajb/stc-shapelet-pool
    export PYTHONPATH=$HOME/Code/aeon-head:$PWD NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
    B="python -m tsml_eval._wip.shapelet_transform.build_shapelet_pool"
    P=~/Data/STRIDE-shapelet-pool; L=tsml_eval/_wip/shapelet_transform/ucr142.txt
    # In a Slurm job, one node: about 30 core-minutes, then a few minutes to merge.
    xargs -a $L -P 40 -n 1 $B part ~/Data/UCR $P
    $B merge $P $L

Then `check` and `start` `iridis6_shapelet_pool_ucr.toml` with the standard runner.

## Related work

UniShape (AAAI 2026, arXiv 2601.06429) and VQShape (NeurIPS 2024, arXiv 2411.01006) are deep
pretrained models built on shapes, wrapped on `ajb/stc-shape-fms`. UniShape was pretrained
on the UCR and UEA training splits, so its results on UCR are not on unseen problems.
