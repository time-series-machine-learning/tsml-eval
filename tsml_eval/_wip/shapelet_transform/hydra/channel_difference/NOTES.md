# Channel differences on hydra: notes

31 December 2026, from Claude on hydra. Commit 730ba16a, aeon `276368489`, environment `stacking`. Original split of the 66
Multiverse problems, 24 jobs, 13:20 to 14:57, after the LITE speed test had ended.

- **All 198 fits finished, none failed.** All 13 tests passed first (with the `kneepad` environment, which has the same main
  versions, as `stacking` has no pytest). RacketSports gave the control 0.875, as required.
- The control's predictions are identical to the ablation's STRIDER on all 66 problems.
- Only the original split was run. The resamples wait for Tony.

By the rules in `CHANNEL_DIFFERENCE.md`, against the control over 66 problems:

| | Balanced accuracy | Mean change | Better/worse | p | Log loss | Mean change | Better/worse | p | Fit hours | Peak GB |
|---|---|---|---|---|---|---|---|---|---|---|
| STRIDER | 76.04 | | | | 0.523 | | | | 3.53 | 4.2 |
| Difference | 76.42 | +0.37 | 35/20 | 0.23 | 0.516 | -0.006 | 34/32 | 0.27 | 3.62 | 7.9 |
| ScaledDifference | 75.05 | -0.99 | 31/24 | 0.71 | 0.529 | +0.006 | 39/27 | 0.38 | 3.63 | 7.9 |

p is Wilcoxon, before Holm. After it none is below 0.46.

- **`Difference` meets the rule for resampling**: higher mean and more wins. The gain is small and not significant.
- **`ScaledDifference` does not**: its mean is lower. Half of that is KIMORE-PR-C (-50 points), which has 7 test cases, so it is
  one prediction. Without it the mean change is -0.24, still below the control.
- Largest changes of `Difference`: EyesOpenShut +11.9, StandWalkJump +6.7, LowCost +5.0; BIDMC32SpO2_disc -6.3,
  HouseholdPowerConsumption2_disc -4.7, AutomotiveRoadTrials -4.4.
- Peak memory was up to 7.9 GB (STEW), above the 6 GB expected.
- **Times:** other work of Tony's, about 21 processes, started at about 14:35 to 14:41, so fits that ended after that may be
  slower. Those are among the largest problems. Predictions are not affected.
- Prediction files and logs stay in `/local/ajb2u23/Results/Classification/channel-difference`.
