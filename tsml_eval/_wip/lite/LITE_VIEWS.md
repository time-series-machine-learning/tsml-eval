# LITE on raw series, differences and Hilbert

29 Dec 2026, Tony: "we could train two on each and ensemble". For the stage after the STRIDER paper; keep it out of that paper.

## Design

- LITETime is five networks on the raw series, averaged as softmax probabilities with equal weight and no calibration.
- `LITE-Views` is two networks on each of raw, first differences and negated Hilbert (STRIDER's conventions), averaged the same way.
- Separate networks, not stacked channels: LITE's fixed filters add the channels together, and different inputs give diversity.
- LITE's fixed filters of length 2 already are first differences. Its receptive field is about 114 points, so on long series it
  cannot form the Hilbert transform.
- Differences are scaled to the raw training standard deviation of each channel, because batch normalisation adds 0.001 to the
  variance and would shrink the differences of smooth series. Raw and Hilbert are left alone, so the raw networks are aeon's.

## Pilot (prepared, not submitted): `hali_lite_views_ucr.toml`

Ten single networks, original split: `LITE-Raw-1` to `6`, `LITE-Diff-1`, `2`, `LITE-Hilbert-1`, `2`. 102 UCR problems where five
networks took under half an hour on Iridis X, so 1,020 fits. LITETime's times on Hali's GPUs (resample 1) give about 49 GPU hours,
plus about a minute to start each job, 66 in all. All 142 problems: 96, or about 120 with starting.
Hali allows 4 GPUs per user, so at best about 17 hours for the 102 and 30 for all 142.

## Comparison, fixed before any results

1. **Main test:** HC2.1 + (2 raw + 2 diff + 2 Hilbert) against HC2.1 + 6 raw, balanced accuracy, paired Wilcoxon over problems.
   LITE gets the mean weight of the other four components (no train files). The raw pair is averaged over all 15 choices from six:
   the score of each choice, then the mean.
2. Also reported: accuracy and log loss, the same two ensembles alone, HC2.1 without LITE, HC2, STRIDER, MR-Hydra and Majority.
3. For information only: 6 raw against 2 + 2 of any two views, and each view alone.
4. The six raw networks should match the stored LITETime (five networks) in mean accuracy; if not, find out why first.

Overlap is the main risk: DrCIF uses differences and STRIDER uses both, so LITE may improve alone and add less to HC2.1.
The pilot leaves out the 40 slowest problems. A positive result needs checking on those before anything is claimed.
