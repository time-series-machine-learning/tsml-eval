# Adaptive sampling for MAX + PPV + Binary F

Proposed 16 December 2026. No experiments launched for this plan.

**Avoid regions that consistently produce poor candidates.** Give average and
excellent regions the same weight to preserve diversity. Test separately whether
avoiding repeated visits helps and whether round robin still adds value through
balanced case coverage.

## Controls

Use the Binary F study (6ade9763) on split 0 of the retained 129 UCR and 42
Multiverse datasets. Keep 11 points, RDST dilation, 80% normalisation, PPV
calibration, max of the two one-vs-rest F scores, class quotas, no overlap
removal and 200 Rotation Forest trees. Location only affects extraction.
MAX and PPV still pool over the entire target series.

## First measure predictability

Record every uniform proposal before the merge, including rejects. Log draw ID,
case, class, channel, start, dilation, normalisation, both scores and retention.
Using training data only, test whether poor regions stay poor on later draws
from other source cases. Compare their bad rates against the class baseline.
Check channel effects on Multiverse and temporal alignment on both collections.

## Proposed policies

- Coverage is local to each case and channel. Count visits at the 11 sampled
  coordinates. Compare a hard mask on previously visited centres (fall back
  to uniform if exhausted) with soft weights 1/(1 + centre visits).
- Learn negative evidence across cases by channel and by ten relative temporal
  bins within each channel. Assign by midpoint. Sample dilation before location.
  Weight bins by their count of feasible starts so equal weights give the
  original uniform location law. Skip channel selection on univariate data.
- Use the first 20% of the budget for uniform sampling. Freeze the median
  quality per source class from this pilot, pooling sparse classes. Define
  bad as strictly below that median. Count the pilot once. Update from all
  subsequent proposals every 100 draws, independently of execution batching.
- For b bad and g acceptable draws use p_bad ~ Beta(2+b, 2+g). With
  q = Pr(p_bad > 0.5), use w = 1 - 0.9 max(0, 2q - 1). Normalise weights
  over eligible choices. The 0.1 floor is a relative weight. Check sensitivity
  to early suppression, ties and correlated draws. The posterior is a search
  heuristic. Start with separate channel and within-channel counts.
- When randomising source cases, bind the calibration reference to the actual
  source and class. The current _calibration assumes round robin. Keep other
  random streams paired by draw ID and verify the unchanged control.

## Experiment order

1. Compare round robin with uniform random case choice at 10,000 draws.
2. Add hard and soft coverage separately to uniform random choice.
3. Compare suppression by channel, by location and jointly, without coverage.
4. Combine the best coverage rule with suppression. Check 2,500 and 5,000
   draws against equal-budget uniform controls and the 10,000-draw baseline.

Report paired accuracy, wins/ties/losses, runtime, peak memory, distinct cases
and regions sampled, duplicate templates and dictionary diversity by collection.
Use training data for tuning. Confirm promising policies on further resamples.
Defer dictionary-dependent rewards and reinforcement learning until these
simple controls establish a gain.
