# Ablation of the final STRIDER

Run on hydra, 27 December 2026, original splits, 2,819 fits, none failed. The brief and the reading rule, written before any
result, are in `HYDRA_ABLATION.md`. Raw scores: `hydra/ablation/ablation.csv` on `ajb/stc-hydra-ablation` (`061a0baf`), copied
to `D:/Results/STRIDER-final/ablation-hydra`. The control matches the Hali rerun's accuracy on all 142 UCR problems.

Change against STRIDER. Bal is balanced accuracy in points, LL log loss. p is Wilcoxon after Holm's correction over the arms of
a collection, one family for each measure. Time is total fit time relative to STRIDER.

## UCR 142 (STRIDER: 84.60, 0.408, 0.73 h)

| Arm | Bal | p | LL | p | Time |
|---|---|---|---|---|---|
| NoHilbert | -0.30 | 0.149 | +0.005 | 0.061 | 0.96 |
| NoDiff | -0.40 | 0.012 | +0.007 | <0.001 | 0.95 |
| RawOnly | -0.32 | 0.017 | +0.011 | <0.001 | 0.89 |
| NoDilation | -1.31 | 0.006 | +0.030 | <0.001 | 0.81 |
| AllNorm | -1.69 | <0.001 | +0.035 | <0.001 | 1.06 |
| NoNorm | -2.54 | <0.001 | +0.048 | <0.001 | 0.71 |
| MaxOnly | -0.96 | <0.001 | +0.021 | <0.001 | 0.88 |
| PPVOnly | -0.88 | <0.001 | +0.020 | <0.001 | 0.87 |
| RidgeOnly | -0.25 | 0.123 | +0.091 | <0.001 | 0.67 |
| ForestOnly | -1.68 | <0.001 | +0.108 | <0.001 | 0.98 |
| RankRandom | -0.91 | <0.001 | +0.026 | <0.001 | 1.01 |
| NoFloor (36 problems) | -0.92 | 0.214 | +0.027 | 0.003 | 0.77 |
| OnePointLength | -0.20 | 0.140 | +0.003 | 0.002 | 0.79 |

## Multiverse 66 (STRIDER: 76.04, 0.523, 3.72 h)

| Arm | Bal | p | LL | p | Time |
|---|---|---|---|---|---|
| NoHilbert | -0.59 | 0.547 | +0.011 | 0.206 | 0.99 |
| NoDiff | -0.35 | 0.636 | +0.010 | 0.428 | 0.97 |
| RawOnly | -1.05 | 0.547 | +0.020 | 0.046 | 0.94 |
| NoDilation | -2.05 | 0.023 | +0.030 | 0.040 | 0.89 |
| AllNorm | -2.08 | 0.004 | +0.062 | <0.001 | 1.06 |
| NoNorm | -2.33 | 0.053 | +0.041 | 0.206 | 0.78 |
| MaxOnly | -1.65 | 0.002 | +0.027 | <0.001 | 0.76 |
| PPVOnly | -1.15 | 0.235 | +0.021 | 0.005 | 0.71 |
| RidgeOnly | -0.31 | 0.107 | +0.592 | <0.001 | 0.32 |
| ForestOnly | -2.46 | <0.001 | +0.056 | 0.004 | 0.98 |
| RankRandom | -1.92 | 0.002 | +0.031 | <0.001 | 1.02 |
| OneChannel | -1.04 | 0.149 | +0.025 | 0.005 | 0.88 |
| NoFloor (13 problems) | -1.12 | 0.547 | -0.000 | 0.893 | 0.97 |
| OnePointLength | -0.41 | 0.636 | +0.004 | 0.428 | 0.90 |

## Reading

- **Supported on both collections:** dilation, not normalising every shapelet, both features, both classifiers, ranking by Binary F.
- **Supported on UCR only:** first differences, some normalisation, the class floor and four lengths (the last two by log loss alone).
- **Supported on the Multiverse:** more than one channel (log loss).
- **Not shown to help on its own: the Hilbert transform**, on either collection. Without both it and the differences STRIDER is
  worse on both collections, so the extra representations are supported together. The older ablation supported Hilbert on UCR.
- Median peak memory differs by less than 4% in every arm. No arm has a better mean balanced accuracy than STRIDER.
- Nothing changes in STRIDER (rule in the brief).
