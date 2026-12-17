# Minimum of 100 retained shapelets per class

Does increasing the number of distinct shapelets per source class narrow
the multiclass gap to RDST? Compare STC-BinaryF-Min100 to STC-Rank-BinaryF
on split 0. Keep MAX and PPV, the better of the two one-vs-rest Binary F
scores, 80% normalisation, dilation and 200-tree Rotation Forest fixed.

1. Replay all 10,000 round-robin proposals and preserve the entire original
   dictionary after duplicate removal, even for classes already above 100.
2. For each short class, add unused positive-scoring proposals in descending
   score order, breaking ties by draw order. Apply the same global duplicate
   key (channel, dilation, normalisation flag and template bytes).
3. If needed, sample twice the outstanding deficit from each short class.
   Cycle through a random permutation of its cases, using an independent
   stream, the same window distribution and within-class PPV calibration.
   Repeat for up to eight rounds. Record any outstanding shortfall.
4. Append additions within each MAX and PPV block. The dictionary can
   exceed both 10 times the training size and 1,000 shapelets. Each shapelet
   contributes two columns. Changing the width can also change the feature
   groups in Rotation Forest.

## Split 0 selection

Use the 126 UCR and 42 Multiverse datasets retained after the previous
slow-run and Pig exclusions. Let q be the original integer quota per
class, K the class count and k the total number actually retained.
Even if every missing shapelet were from one class, it would retain
at least k - (K - 1)q. Run only where this bound is below 100.
The lists include 51 UCR and 10 Multiverse datasets, including 29 of
the 32 with ten or more classes. Reuse the other 107 baseline predictions
for accuracy. Compare measured time and peak memory on reruns only.

Launch with hali.py start and hali_floor_ucr.toml or hali_floor_mv.toml.
Results go to ~/Results/STC/Floor100-{UCR,Multiverse}-r0.

## Checks for analysis

Compare original_dictionary_sha256 and original_thresholds_sha256 to
the baseline, along with proposal_sha256. The candidate hashes, draws,
raw_candidates, dilated_candidates and ppv_wins describe the original
stream. total_draws includes supplements. Check original_counts,
counts_from_original_draws, retained_per_class, extra_draws_per_class
and shortfall_per_class before comparing paired accuracy, time and RSS.
Report cases needing extra draws separately because they also change the
candidate budget. Break out datasets with at least ten classes.
