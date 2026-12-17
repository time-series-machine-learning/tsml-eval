# Best-class credit (STC-BestClassF-Min100)

**17 December 2026 · split 0 · the 32 problems with at least ten classes**

## Question

Binary F scores a candidate only against its source class. On Handwriting, 349
of RDST's top 1,000 Ridge templates were strongest for a class other than their
source, and Binary F kept 22 of them. Does crediting a candidate to the class it
separates best, rather than its source class, narrow the RDST gap?

## Design

Identical to `STC-BinaryF-Min100` (same 10,000 proposals, calibration, MAX and
PPV, the better of the two features, minimum of 100 per class, deduplication,
200-tree Rotation Forest). Only the class used for scoring and quotas changes:

* score = the largest one-versus-rest Binary F over all K classes
  (`_best_class_f`), for each of MAX and PPV;
* the candidate counts towards the quota and the 100 minimum of that credited
  class, not its source class;
* metadata records `credited_class`, `credited_per_class`, `source_per_class`
  and `credited_elsewhere`.

Pair with `Floor100-*-r0` (`STC-BinaryF-Min100`). The three of the 32 that
were not rerun for the floor keep the baseline `STC-Rank-BinaryF` result.

## Group F was rejected before running

`_group_f` (Binary F for the best prefix of classes sorted by mean, containing
the source) is kept for diagnostics only. Selecting the cut on the same data
inflates the null: with pure noise its mean is close to 2K/pi (6.6 for 12
classes, 35 for 60), above a genuine single-class shapelet with a 1.5 SD shift
(13 to 22 on Handwriting, FiftyWords and ShapesAll shapes). On Libras split 0,
730 of 1,500 retained shapelets credited the same 12 of 15 classes. The maximum
over K one-versus-rest statistics inflates much less (null mean 4 to 7 for 12
to 60 classes) and is the same for every candidate in a problem.

## HALI

Worktree `~/Code/tsml-eval-stc-credit-r0`, branch `ajb/stc-credit-r0`, configs
`hali_credit_{ucr,mv}.toml`, lists `credit_{ucr,mv}.txt` (26 UCR, 6 Multiverse),
results `~/Results/STC/BestClass-{UCR,Multiverse}-r0`.
