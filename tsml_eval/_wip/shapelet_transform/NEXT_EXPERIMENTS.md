# Next experiments after STRIDE 0.1

19 Dec 2026, Claude. Tony's order: multiple channels first, then the sampling strategy.
Hali is full with the C3-STRIDE-0.1 runs, so these run on Iridis 6, launched from orc
(Tony's other machine; Antigravity, formerly Codex). Analysis is on goblin (the desktop).
Each study changes one thing in STC-C3 and is screened at split 0 on all 126 UCR and 42
Multiverse problems before any resamples.

## Study A: more draws and random channel counts (done 20 Dec)

Configs `iridis6_c3_next_ucr.toml` (experiment `stc-c3-next-ucr-r0`) and
`iridis6_c3_next_mv.toml` (`stc-c3-next-mv-r0`). Every arm writes the vote plus its
-Class and -PreVal outputs, with train files, exactly as STC-C3 does.

| Arm | Change from STC-C3 | Collections | Question |
|---|---|---|---|
| STC-C3 | none | both | Baseline in the same environment, and the reproducibility check against Hali |
| STC-C3-D20K | 20,000 candidate draws instead of 10,000 | both | Is STRIDE short of search? |
| STC-C3-D40K | 40,000 draws | both | Does it keep improving? |
| STC-C3-MCR3 | each candidate spans 1 to 3 channels, uniformly | Multiverse | Does a mix of channel counts help where fixed 3 did not? |
| STC-C3-MCR8 | 1 to 8 channels, uniformly (capped by the problem's channel count) | Multiverse | Do wider sets help on problems with many channels? |

- **Draw arms.** Only the number of candidates changes. The first 10,000 candidates are
  the same as STC-C3's, the retained dictionary size is the same, so memory hardly
  changes. Motivation: Shapeleter, which searches much harder, beats STRIDE by more than
  2 points on a set of UCR problems (EOGHorizontalSignal, CricketY, PLAID,
  ChlorineConcentration and others), and Tony's view that this shows sampling scope. If
  more draws do not help there, guided search has less to gain.
- **Random channel counts** (`channel_count="uniform"`, new). Each candidate's channel
  count is 1 + floor(u x W) for the draw u that otherwise decides whether it is
  multi-channel, so W = 3 gives 1, 2 or 3 channels with equal probability. Partners come
  from the anchor's representation block (raw or Hilbert), as in MC3. The fixed rule
  (MC3, MC3-Half) and C1 are unchanged bit for bit (checked; see Checks).
- **Expected cost at split 0** (Hali timings, STRIDE about 1.7 h UCR and 1.3 h
  Multiverse in total): draw arms about 2x and 4x, MCR3 about 2x, MCR8 3 to 5x on the 22
  problems with at least 8 channels. Roughly 12 CPU hours for UCR and 17 for the
  Multiverse: one night on a single Iridis 6 node.

### Results (split 0, 20 Dec)

Ran on Iridis 6 overnight in a Hali-matching env. The Iridis STC-C3 reproduced Hali's
split 0 bit for bit (all 252 UCR and 84 Multiverse test and train files), so Iridis and
Hali STC results can be pooled. Balanced accuracy against the same-run STC-C3:

| Arm | UCR (126) | Multiverse (42) | Fit time |
|---|---|---|---|
| D20K | -0.22 (p=0.28) | +1.62 (22/14, p=0.071) | 1.8x |
| D40K | -0.40 (p=0.024) | +0.78 (p=0.36) | 3.5x UCR, 3.3x Multiverse |
| MCR3 | | +1.49 (25/11, p=0.023), log loss p=0.028 | 1.8x |
| MCR8 | | +0.93 (p=0.47) | 2.8x |

- More draws hurt on UCR, including on the 19 problems where Shapeleter beats STRIDE by
  more than 2 points (D20K -0.45, D40K -0.60). Extra search does not close the gap to
  Shapeleter on UCR.
- On the Multiverse, more draws and random channel counts both help at split 0.
  MCR3 passes the decision rule; D20K gains about as much at the same cost, so part of
  MCR3's gain may be search rather than channel structure. 10,000 draws spread over many
  channels may simply be too few.
- Next (Tony to decide): Multiverse resamples 1-9 for D20K and MCR3 (STC-C3 resamples
  1-29 already exist from Hali), about 40 CPU hours.

### Follow-up: MCR3 with 20,000 draws (Tony, 20 Dec)

MCR3 is the first change that clearly helps STRIDE on the Multiverse (at split 0; not yet
confirmed on resamples), and MCR3 combined with 20,000 draws has not been run. Add one arm:

| Arm | Change from STC-C3 | Collection | Question |
|---|---|---|---|
| STC-C3-MCR3-D20K | 1 to 3 channels per candidate and 20,000 draws | Multiverse | Do channel structure and search add up, or is MCR3's gain mostly search? |

Read it against STC-C3, MCR3 and D20K from Study A (same environment, so the Iridis split
0 files can be reused). If MCR3-D20K beats both MCR3 and D20K, both effects are real and
the combination becomes the Multiverse candidate for resamples 1 to 9. If it matches D20K,
the gain was search. Expected cost about 3.5x STC-C3 (1.8x for channels times about 2x for
draws), roughly 5 CPU hours on the Multiverse at split 0.

#### Result (Iridis 6, 21 Dec, `C3MCR3D20K-Multiverse-r0`)

42 Multiverse problems, split 0, vote output; Study A arms from the same environment.

| Arm | Balanced accuracy | Log loss | AUROC (weighted OvR) | Total fit (h) |
|---|---|---|---|---|
| Majority | 31.04 | 1.380 | | |
| STC-C3 | 76.62 | 0.520 | 0.889 | 0.98 |
| STC-C3-MCR3 | 78.12 | 0.495 | 0.889 | 1.77 |
| STC-C3-D20K | 78.24 | 0.521 | 0.888 | 1.73 |
| STC-C3-MCR3-D20K | 77.46 | 0.498 | 0.894 | 3.28 |

MCR3-D20K against STC-C3: balanced accuracy +0.83 (23/12, p = 0.14), log loss better
(27/15, p = 0.023); against MCR3: -0.66 (15/15, p = 0.70). The effects do not add up and
the combination costs 3.3x STC-C3, so it is not the resamples 1 to 9 candidate. Open with
Tony: MCR3 alone, D20K alone, or neither, on resamples 1 to 9.

Order after this (Tony): sampling strategies (Study B) first, then dynamic caps (Study C).
STRIDE should have as few parameters as possible, so every new mechanism must replace a
fixed number rather than add tuning knobs.

### Launch on Iridis 6 (from orc)

The configs pass the runner's `check` at the runner version orc uses (ajb/fire
`87a1b852`), tested on goblin with local paths: the only problems it reports there are
the expected ones below.

1. **Code.** A new worktree on the local branch the configs name. Never edit files in
   it: the runner refuses to submit from a worktree with uncommitted changes.
   ```bash
   git -C ~/Code/tsml-eval fetch origin ajb/stc
   git -C ~/Code/tsml-eval worktree add -b stc-next ~/Code/tsml-eval-stc-next origin/ajb/stc
   ```
2. **Configs.** Copy both configs to a study folder outside the repo (as for Shapeleter,
   e.g. `/iridisfs/scratch/ajb2u23/stc-c3-next/`) and edit only the copies. `{repo}` in
   them still means the worktree.
3. **Environment.** Set `env_name` in the copies to the env that matches Hali
   (scikit-learn 1.9.1, package list `D:\STC-sync\hali-tsml-eval-freeze.txt`). If Tony
   has not finished it, keep `tsml-eval` (scikit-learn 1.8.0) and say so in
   `codex-notes.md`: every arm is compared with the same-run STC-C3, so the study stands;
   only the check against Hali is lost. aeon must be `~/Code/aeon-head` at `276368489`;
   the job setup asserts it.
4. **Data.** The configs read `~/Data/UCR` and `~/Data/STC-Multiverse42`. Verify both
   against `D:\STC-sync\stc-data-md5.txt` (md5 of the exact files STRIDE used on Hali;
   paths `UCR/<problem>/...` and `Multiverse/<problem>/...`). The 42 Multiverse problems
   on goblin (`Z:\Data\Multiverse`) match Hali's, so copy those 42 folders to
   `~/Data/STC-Multiverse42` if Iridis has no verified copy. Goblin's UCR lacks 18 of the
   126 (the `_eq` and `_nmv` variants among them), so use Iridis's UCR if its md5 match.
5. **Runner.** `hali.py` is the STC adapter, not Hali-specific. `TSML_SLURM_DIR` must be
   a runner's `_tsml_research_resources/slurm` folder with its `clusters/` subfolder (the
   Shapeleter `refill/` copy has only the script). Run from the worktree:
   ```bash
   export TSML_SLURM_DIR=<runner checkout>/_tsml_research_resources/slurm
   cd ~/Code/tsml-eval-stc-next/tsml_eval/_wip/shapelet_transform
   python hali.py check <study folder>/iridis6_c3_next_mv.toml   # read the job script
   python hali.py start <study folder>/iridis6_c3_next_mv.toml
   ```
   Same for `iridis6_c3_next_ucr.toml`. `check` lists "estimator(s) could not be
   constructed" (FAIL ... UNKNOWN CLASSIFIER) for every STC arm and exits 1: expected,
   STC arms run through `compare.py` and `start` does not test construction. Any other
   problem is real. Each job runs `compare.py <data> <results> <arm> <problem> 0 -tr`.
   Shapeleter holds most of the four node jobs a user may run, so these may queue
   behind it.
6. **Record** the launch in `D:\STC-sync\tasks.md` and `codex-notes.md`. In the morning
   zip `~/Results/STC/C3Next-*` with checksums into STC-sync, as for Shapeleter.

### Analysis (desktop)

Extract to `D:\Results\STC\C3Next-{UCR,Multiverse}-r0`, then
`python analysis/next_report.py`. It reports:
- the reproducibility check: Iridis STC-C3 vs Hali split 0, test and train prediction
  rows identical or not. If identical, Iridis and Hali results can be compared directly;
  if not, compare only within the Iridis run;
- each arm against the same-run STC-C3: balanced accuracy, log loss, ranks, wins and
  p-values, with a Majority row, for the vote and the -Class and -PreVal outputs;
- fit time relative to STC-C3;
- on UCR, the same comparison on the problems where Shapeleter beats STRIDE by more than
  2 points.

**Decision rule.** Take an arm to resamples (1 to 9 first, then 30) if it gains on
balanced accuracy with p < 0.05 on a collection, or clearly gains on the Shapeleter-win
problems without losing elsewhere, at a cost Tony accepts. Drop it if there is no gain at
1.5x the cost or more. Report UCR and Multiverse separately.

### Checks done on 19 Dec

- C1 (STC-C3's transform) and MC3 reproduce the previous code bit for bit
  (scratchpad reference check on UnitTest, BasicMotions and JapaneseVowels).
- Fixed a digest bug from the multi-channel commit: `proposal_sha256_` hashed unused
  columns of channel sets, so it varied between runs when set sizes varied (MC3-Half).
  Predictions were never affected. The digest is now repeatable; MC3-Half digests
  recorded on Hali will not match new runs.
- Tests: `tests/test_multichannel.py` (uniform counts, repeatable digests, validation) and
  `tests/test_checkpoint_three.py` (arm definitions change one thing, the draw arms build
  the transform with 20,000 draws, both Iridis configs pass the adapter's checks).

## Study B: guided sampling (screened 20 Dec on Hali: no gain; dropped 21 Dec)

Steps 2 to 4 of `BANDIT_SAMPLING.md`, re-based on STC-C3. That file was written for the
earlier Binary F transform (1,000-shapelet budget, no class floor); its step 1 (uniform
vs round-robin case choice) is the only one ever run, and only at that stage. Runs after
the MCR3-D20K follow-up. Study A says more uniform draws hurt on UCR and help on the
Multiverse, so the question for Study B is whether better-placed draws help where more
draws did not.

**Priority and parameters.** Run the coverage arms first. CovHard needs no new free
parameter if the mask grain is tied to the shapelet span (for example centre bins of half
the dilated span), and it gives sampling without replacement, which Study C's coverage
cap builds on. The suppression arms carry several parameters (20% pilot, Beta(2, 2)
prior, 0.9 damping, updates every 100 draws); adopt one only if the gain is clear, and
then fix those values rather than tune them.

On the Multiverse, compare each arm with STC-C3 and, if MCR3 is adopted, also run the
arm on top of MCR3, so the baseline reflects the current best system.

Proposed arms, each against STC-C3 at split 0:

| Arm | Policy |
|---|---|
| STC-C3-CovHard | Uniform random source cases; within a case and channel, mask previously visited centres (fall back to uniform when exhausted) |
| STC-C3-CovSoft | As CovHard with weights 1/(1 + visits) instead of a mask |
| STC-C3-SupChan | Beta-posterior suppression of channels with poor candidates (Multiverse only) |
| STC-C3-SupLoc | The same over ten relative time bins per channel |
| STC-C3-SupBoth | Channel and location suppression together |
| Best combination at 2,500 and 5,000 draws | Against equal-budget uniform controls and the 10,000-draw baseline |

Implementation notes:
- Case, channel and location are drawn in `_draw_candidates`
  (`_batch_shapelet_transform.py`) from `draws[:, 0:3]`; dilation in `_dilate`. Policies
  must keep the other random streams paired by draw ID, and with the policy off reproduce
  STC-C3 bit for bit (use the scratchpad-style reference check on small aeon datasets).
- The PPV calibration reference must be bound to the actual source case's class when
  cases are not round robin (`BANDIT_SAMPLING.md`, last policy bullet).
- Suppression: a 20% uniform pilot, the per-class median quality from the pilot as the
  threshold, p_bad ~ Beta(2 + b, 2 + g), weight 1 - 0.9 max(0, 2q - 1) with
  q = Pr(p_bad > 0.5), updated every 100 draws.
- Report accuracy, runtime, memory, distinct cases and regions sampled, duplicate
  templates and dictionary diversity, by collection.

### Results (split 0, 20 Dec)

Code on branch `ajb/stc-guided` (`8ed12ce9`, `_guided.py`, `GUIDED.md`); Hali experiments
`stc-c3-guided-{ucr,mv}-r0`; results in `D:/Results/STC/C3Guided-{UCR,Multiverse}-r0`.
All arms use 10,000 draws with the existing C3 quota, top-ups and heads; the
2,500 and 5,000 draw arms were not run. The round-robin control reproduced C3-STRIDE-0.1
split 0 exactly (252 UCR and 84 Multiverse files). Every guided arm stops on SmoothSubspace
and JapaneseVowels ("Guidance requires the standard C3 sampling settings"), so the tables
use 125 UCR and 41 Multiverse problems. Balanced accuracy (%), log loss, and the
difference against Uniform with the Wilcoxon p-value:

| Arm | UCR | vs Uniform | Multiverse | vs Uniform |
|---|---|---|---|---|
| Majority | 29.73 | | 31.52 | |
| STC-C3 (round-robin cases) | 83.45, 0.430 | | 76.10, 0.528 | |
| Uniform cases | 83.48, 0.429 | +0.03 vs round robin (p=0.68) | 75.96, 0.530 | -0.14 vs round robin (p=0.70) |
| CovHard | 83.34, 0.433 | -0.14 (p=0.46) | 75.48, 0.534 | -0.48 (p=0.41) |
| CovSoft | 83.38, 0.433 | -0.11 (p=0.13) | 76.33, 0.527 | +0.37 (20/8, p=0.053) |
| SupLoc | 83.16, 0.432 | -0.32 (38/60, p=0.058) | 75.82, 0.531 | -0.14 (p=0.30) |
| SupChan | | | 75.66, 0.535 | -0.30 (p=0.86) |
| SupBoth | | | 75.54, 0.537 | -0.42 (p=0.74) |

CovSoft's Multiverse gain is +0.23 against STC-C3 itself (p=0.83). Fit times are 0.92 to
1.07 times STC-C3. Uniform sampling already covers the space: per problem, out of 10,000
draws it repeats a proposal about 310 times on UCR and 60 on the Multiverse and gives about
500 and 210 duplicate templates. CovHard cuts these by only 5 to 20% and raises the
distinct case-regions sampled by 6% (UCR) and 2% (Multiverse). There is little redundancy
for coverage to remove, and steering away from poor regions or channels does not help.

### By problem size (21 Dec)

Tony: small problems could mask an effect on large ones. Problems split into terciles by
candidate space (training cases x length x channels) and, separately, by STC-C3 fit time;
split 0, so 42 UCR or 14 Multiverse problems per tercile. Balanced accuracy difference
against Uniform (better/worse, Wilcoxon p):

| Arm | UCR small | UCR large | Multiverse small | Multiverse large |
|---|---|---|---|---|
| CovHard | -0.57 (6/16, 0.05) | -0.12 (21/18, 0.96) | -0.16 (5/5, 1.00) | -0.33 (5/7, 1.00) |
| CovSoft | -0.24 (11/19, 0.13) | -0.26 (15/21, 0.22) | -0.23 (7/5, 0.91) | +1.16 (9/1, 0.04) |
| SupLoc | -0.71 (9/19, 0.05) | -0.28 (14/21, 0.16) | +0.19 (7/3, 0.28) | -0.82 (7/5, 0.91) |
| SupChan | | | -1.92 (3/10, 0.07) | +0.46 (6/5, 0.58) |
| SupBoth | | | -1.81 (6/6, 0.52) | -0.54 (6/6, 0.68) |

No arm's gain rises with size (Spearman with log size, |rho| <= 0.24, p >= 0.13). On UCR
the guided arms lose on small problems and are neutral on large ones. The one large-tercile
win, CovSoft on the Multiverse, comes with worse log loss (+0.020), moves to the medium
tercile when size is measured by fit time, and is one of 36 tercile tests. Saturation
cannot be masking much: uniform sampling repeats a proposal 1.7% of the time on the
smallest third of UCR (median) and 0.1% on the largest. No hidden effect on large problems.

## Study C: dynamic caps (done 21 Dec on Iridis 6: Stop passes on UCR, fails on the Multiverse)

Tony (20 Dec): 10,000 draws is arbitrary, wasteful on tiny problems and possibly short on
problems with many channels. Three separate issues, each tested as its own arm.

### Why not just match Shapeleter's search

aeon's Shapeleter draws 20,000 RDST candidates per transform and keeps 2,500 after
hypergraph pruning (purity, then removal of candidates whose neighbourhoods overlap a kept
one at Jaccard 0.9 or more). The classifier appears to use four representations (raw,
first difference, Hilbert, difference of Hilbert): about 80,000 candidates and 10,000
retained, against STRIDE's 10,000 and about 1,000. It differs in draws, dictionary size
and diversity pruning at once. Study A held the dictionary fixed and found more draws hurt
on UCR, plausibly because harder selection on training scores overfits (winner's curse)
and concentrates the dictionary on one region (STRIDE removes only exact duplicates). If a
later study revisits search size, pair it with a diversity rule (for example admit a
candidate only if its training MAX feature correlates below 0.95 with every retained one)
or a larger dictionary, or it will repeat Study A.

How 10,000 compares with the candidate space (11 points, raw plus Hilbert, both
normalisations: n x 2d x sum over strides s of (m - 10s) x 2):

| Problem | n, m | Distinct candidates | 10,000 draws cover |
|---|---|---|---|
| ItalyPowerDemand | 67, 24 | about 4,800 | each about twice |
| SonyAIBORobotSurface1 | 20, 70 | about 16,800 | 60% |
| BeetleFly | 20, 512 | about 1,030,000 | 1% |

Neighbouring positions give near-identical shapelets, so the effective space is far
smaller. Exact duplicates are removed, so on tiny problems the waste is compute, not
accuracy.

### C1. Stopping on the batched ridge

The prevalidated ridge (`_probability_heads.py`) works in the dual when n < p: it
eigendecomposes the Gram matrix G = XX^T and gets leave-one-out predictions for every
lambda from that one decomposition.

- **Batched update.** Each batch of new shapelets adds columns B, so G += BB^T; shapelets
  displaced from the dictionary are subtracted the same way. O(n^2 b) per batch,
  independent of dictionary size; the training features come from the scoring cache.
  Recompute G from scratch now and then to stop rounding drift. Use the primal form when
  n > p, as the code already does (Crop has 7,200 training cases).
- **Checkpoints** at 1k, 2k, 4k, 8k, ... draws up to the maximum: one eigendecomposition
  (O(n^3)) each, giving leave-one-out for all lambda exactly as now.
- **Rule.** Stop when leave-one-out log loss fails to improve by a tolerance at two
  checkpoints in a row; never before 2k draws; keep drawing until the class floor is met.
  Log loss rather than balanced accuracy because it is smoother on small problems.
- **Not stopping on entry rate.** Under random sampling the chance that a new draw enters
  the top K is about K/n whatever the problem, so "few new entries" is a fixed n in
  disguise. Stopping on training-score plateaus favours more search, which hurt in Study A.
- **Constant time per shapelet** is possible for a fixed lambda grid: keep
  A = (G + lambda I)^-1, update it by Sherman-Morrison/Woodbury for each shapelet (rank 2:
  MAX and PPV), O(n^2), with leave-one-out residual_i = (AY)_i / A_ii. Downdates are
  numerically weaker. Needed only for true forward selection (admit a shapelet only if it
  improves leave-one-out), which overfits the leave-one-out estimate itself when applied to
  thousands of candidates; if tried, make it a separate arm and judge it on test results
  only. For stopping, the batched form is enough.

### C2. Univariate maximum: 10,000 for now

With a 10,000 maximum, stopping can only reduce draws on UCR, so on UCR C1 is a cost
saving judged as "no harm": paired accuracy unchanged, fit time down, mostly on small
problems.

### C3. Data-driven channels and draws for multivariate problems

Maximum draws and channels per shapelet as functions of the channel count d, so no new
free parameter. Both draw formulas give 10,000 at d = 1, consistent with C2. Round channel
counts up (rounding the square root of 2 to the nearest integer gives 1, so two-channel
problems would never get pairs); the count per candidate stays uniform from 1 to K, as in
MCR.

| d | 10k x sqrt(d) | 10k x cbrt(d) | K = min(3, ceil(sqrt(d))) | K = ceil(sqrt(d)) |
|---|---|---|---|---|
| 1 | 10k | 10k | 1 | 1 |
| 2 | 14k | 13k | 2 | 2 |
| 3 | 17k | 14k | 2 | 2 |
| 6 | 24k | 18k | 3 | 3 |
| 10 | 32k | 22k | 3 | 4 |
| 24 | 49k | 29k | 3 | 5 |
| 61 | 78k | 39k | 3 | 8 |
| 963 | 310k | 99k | 3 | 32 |

- Study A: on the Multiverse D20K (+1.62) beat D40K (+0.78), so returns flatten or reverse
  beyond about 2x; for a few channels both formulas give 1.5 to 2.5x. With stopping in
  place the maximum matters less: sqrt(d) is a safe ceiling. Without stopping, cbrt(d) is
  safer.
- MCR8 (+0.93) did worse than MCR3 (+1.49), which favours a small cap, but the two differ
  only on problems with more than 3 channels.
- **Free analysis first** (desktop, existing Study A files): per-problem gain against
  log d for MCR8 vs MCR3 and for D20K vs STC-C3. A gain rising with d argues against a
  fixed cap of 3, or for a channel-dependent maximum, and shows which root fits.
- **Per-problem version.** Track how often candidates of each channel count survive into
  the dictionary over the early batches, and shift the sampling probabilities with the
  Beta-posterior scheme from `BANDIT_SAMPLING.md`. It uses Binary F survival, so it costs
  nothing extra, but it adds the suppression parameters; prefer the formula unless this
  clearly wins.

### Arms (split 0, one change each against the current baseline from the same run)

| Arm | Change | Collections |
|---|---|---|
| Stop | Leave-one-out stopping (C1), maximum 10,000 everywhere | both |
| MaxD | Maximum 10,000 x sqrt(d), no stopping | Multiverse |
| ChanD | Channels per candidate uniform from 1 to K(d), fixed draws | Multiverse; only if the free analysis does not settle the cap |
| Combined | Stop + MaxD (+ ChanD if adopted) | both |

### Free analysis (21 Dec, Study A files)

Multiverse split 0, balanced accuracy points, grouped by input channel count d (the
42 problems have d from 2 to 77):

| d | Problems | MCR3 vs STC-C3 | MCR8 vs MCR3 | D20K vs STC-C3 | D40K vs D20K |
|---|---|---|---|---|---|
| 2-3 | 10 | +1.18 | 0.00 | -0.22 | -0.17 |
| 4-10 | 16 | +1.67 | -1.57 | +1.15 | +0.17 |
| 11-77 | 16 | +1.51 | +0.10 | +3.24 | -2.27 |

No trend is significant (Spearman with log d, p >= 0.27). The MCR3 gain does not depend
on d and 1 to 8 channels never beats 1 to 3, so the cap stays at 3 and ChanD is dropped.
More draws help more as d grows, but 40,000 is worse than 20,000 at d > 10, which
favours cbrt(d) over sqrt(d) for a maximum without stopping.

### Arms run (Hali, split 0, 21 Dec)

| Arm | Change from STC-C3 | Collections |
|---|---|---|
| STC-C3 | none (same-run control; should equal C3-STRIDE-0.1 split 0) | both |
| STC-C3-Stop | leave-one-out stopping, maximum 10,000 | both |
| STC-C3-MaxD | maximum 10,000 x cbrt(d) (12,600 at d = 2, 20,000 at d = 8, 42,500 at d = 77), no stopping | Multiverse |
| STC-C3-Stop-MaxD | stopping under a 10,000 x sqrt(d) ceiling | Multiverse |

d is the input channel count before Hilbert; maxima are rounded to the 100-candidate
batch. The rule (`_stopping.py`): checkpoints at 2,000 x sqrt(2)^k draws (2,000, 2,800,
4,000, 5,700, 8,000, ...), rounded to the batch; at each, the prevalidated ridge is fitted
to the standardised MAX and PPV features of the current dictionary (already cached, so no
transform); drawing stops when its leave-one-out log loss has not improved on the best by
1% (relative) and 0.001 (absolute) at two checkpoints in a row. The absolute floor stops
easy problems whose loss falls towards zero by large relative steps. The class floor
top-ups still run. Not the batched Gram update of C1: the screen measures the time
spent in the checks (`stop_check_s`) instead.

Caveat: the leave-one-out loss is optimistic, because the shapelets were selected on all
training cases, and more so with more search. Stop should save time on small and easy
problems but may not catch the over-search seen at 40,000 draws; Stop-MaxD against MaxD
tests that.

Decision rules: adopt Stop if neither collection is harmed (balanced accuracy and log
loss not significantly worse, mean balanced accuracy no more than 0.1 below) and total fit
time falls by at least 20%. Take MaxD or Stop-MaxD to Multiverse resamples 1 to 9 if it
gains on balanced accuracy with p < 0.05 against STC-C3; also compare with D20K from
Study A (same environment, identical files across clusters).

Experiments `stc-c3-stop-ucr-r0` and `stc-c3-stop-mv-r0` (`hali_c3_stop_*.toml`), worktree
`~/Code/tsml-eval-stc-stop` on `ajb/stc-stop`, results `~/Results/STC/C3Stop-*-r0`. Every
results file records `stop_trace` ([draws, retained, loss] per checkpoint), `draws_used`,
`stopped` and `stop_check_s`.

Moved to Iridis 6 (Tony, 21 Dec, about 12:45 UTC): goblin cancelled both Hali supervisors and
273 tasks and left STOP markers; orc is asked to rerun all 420 tasks at `f471b1e1`,
controls included, so the timings come from one machine. Hali had finished the 42
Multiverse controls and 24 Stop problems, kept on the desktop in
`D:/Results/STC/C3Stop-Multiverse-r0-Hali-partial` and not mixed with the Iridis timings.
On those 24 problems (the quickest), Stop stopped on 16 (4,000 to 8,000 draws) and cut
total fit time by 22% (median per problem 10%), balanced accuracy 78.27 against 78.53
(7/12/5, p = 0.88), log loss 0.565 against 0.571 (9/7, p = 0.23). Indicative only.

### Results (Iridis 6, split 0, 21 Dec)

`C3Stop-{UCR,Multiverse}-r0`, 420 tasks, no failures; STC-C3 controls identical to Study A
in every file. Vote output; fit is total over problems on one machine.

| Arm | Balanced accuracy | Log loss | AUROC | Fit (h) | Draws (median) |
|---|---|---|---|---|---|
| UCR (126) Majority | 29.76 | 1.470 | | | |
| UCR STC-C3 | 83.54 | 0.428 | 0.948 | 1.16 | 10,000 |
| UCR STC-C3-Stop | 83.45 | 0.433 | 0.948 | 0.87 (0.75x) | 5,700 |
| Multiverse (42) Majority | 31.04 | 1.380 | | | |
| Multiverse STC-C3 | 76.62 | 0.520 | 0.889 | 0.96 | 10,000 |
| Multiverse STC-C3-Stop | 76.37 | 0.521 | 0.888 | 0.83 (0.87x) | 8,000 |
| Multiverse STC-C3-MaxD | 76.56 | 0.516 | 0.898 | 1.67 (1.73x) | 20,000 |
| Multiverse STC-C3-Stop-MaxD | 76.80 | 0.515 | 0.891 | 1.21 (1.25x) | 6,850 |

- Stop, UCR: -0.09 balanced accuracy (35/35, p = 0.68), log loss +0.005 (40/52, p = 0.37);
  stopped on 92 of 126 (59 at 4,000 draws, the earliest possible); the 34 that ran to
  10,000 are unchanged. Passes the rule (no harm, 25% less fit time).
- Stop, Multiverse: -0.25 (9/10, p = 0.37), 13% less fit time; stopped on 24 of 42. Fails
  the rule on both counts.
- By size (terciles of STC-C3 fit time): on UCR the small third loses 0.33 (8/12) and holds
  3% of the fit time; the large third gains 0.13 (17/7) and holds 80%, with 26% saved. On
  the Multiverse the large third loses 0.48 (2/5, p = 0.08) and saves only 12%, because
  half of the large problems run to 10,000. Stop costs a little where it saves nothing.
- The checks are cheap: 0.5 minutes in total on UCR. `best_loss_` is the summed
  leave-one-out log loss, so the 0.001 floor matters only near zero.
- MaxD and Stop-MaxD: no gain (-0.06, p = 0.50; +0.18, p = 0.63) at 1.73x and 1.25x.
  Neither goes to resamples 1 to 9.
- MaxD reproduces D20K exactly where it draws 20,000 (3 problems, d = 8). Above d = 8 it
  draws more and is 2.87 below D20K (19 problems); below d = 8, with 12,600 to 19,100
  draws, it is 0.80 below. 20,000 is not a trend in draws: D20K's +1.62 at split 0 is
  probably partly noise, so MCR3 (balanced accuracy and log loss both p < 0.03) is the
  safer Multiverse candidate for resamples 1 to 9.

### Toward a no-harm default (Tony, 21 Dec)

Tony wants a stopping rule that does no harm by default, based on Stop-MaxD (on UCR,
Stop-MaxD is Stop). At split 0 the harm comes from problems with fewer than 100 training
cases, where the leave-one-out estimate is noisy and which hold about 5% of the fit time:

| Stopped problems | UCR | Multiverse |
|---|---|---|
| n_train < 100 | 35, -0.37 balanced accuracy | 5, -2.56 |
| n_train >= 100 (95% of fit time) | 57, +0.02 | 19, +0.12 |

Never stopping below 100 training cases (exactly STC-C3 there) gives, at split 0: UCR
Stop +0.04 accuracy, +0.01 balanced accuracy at 0.76x fit time; Multiverse Stop +0.01 and
+0.05 at 0.88x; Multiverse Stop-MaxD -0.04 and -0.14 at 1.25x (its +0.18 overall came from
the 8 small problems, +1.66, where one test case moves balanced accuracy by up to 6.7).
The 100 was read off split 0, so it must be confirmed on other resamples.

Candidate default: ceiling 10,000 x sqrt(d), leave-one-out stopping as above, no stopping
below 100 training cases. Fallback: the same with a 10,000 ceiling.

Test (on Iridis 6, orc; Tony moved all stopping work there): STC-C3-Stop on UCR 142 and
STC-C3-Stop plus STC-C3-Stop-MaxD on the Multiverse core 66, resamples 1 to 29, vote
output only (`iridis6_c3_stop_r1_29_*.toml`, `ajb/stc-stop-r1-29` at `aedc85a5`). The
size rule is applied afterwards by substituting the STC-C3 files of C3-STRIDE-0.1 and its
fills, which a non-stopping fit reproduces exactly; 50 and 200 are checked as well.
Adopt if, on each collection over 30 resamples, accuracy and balanced accuracy are no more
than 0.1 below STC-C3 and nothing (log loss included) is significantly worse, with a
measurable saving in draws and fit time. Also the 16 largest UCR problems at split 0
(`stop_ucr16`), which Study C left out.

**UCR result (21 Dec, 30 resamples).** Resample 0 from `C3Stop-UCR-r0` (now all 142),
resamples 1 to 29 from `C3Stop-UCR-r1-29`; STC-C3 from `C3-UCR-r0-29` and, for the 16
large problems, the Hali fill (resamples 0 to 10 so far, 0 only for 5 problems). All 961
non-stopped Stop fits are identical to the STC-C3 file (Iridis against Hali). Per-problem
means over resamples, Stop minus STC-C3:

| UCR 126, 30 resamples | Acc | Balacc | Log loss | Draws | Fit (Hali-equivalent) |
|---|---|---|---|---|---|
| Majority | | 29.76 | 1.470 | | |
| STC-C3 | 86.62 | 84.63 | 0.405 | 1 | 1 |
| Stop, N = 0 | +0.07 (65/51, p=0.03) | +0.06 (63/54, p=0.09) | +0.0005 (45/77, p=0.02) | 0.62 | 0.72 |
| Stop, N = 50 | +0.06 | +0.06 (49/41, p=0.08) | 0.0000 (37/57, p=0.15) | 0.73 | 0.73 |
| Stop, N = 100 | +0.05 | +0.05 (40/37, p=0.16) | +0.0002 (29/52, p=0.054) | 0.77 | 0.74 |
| Stop, N = 200 | +0.04 | +0.04 | +0.0002 (21/41, p=0.047) | 0.83 | 0.77 |

N is the training size below which the fit never stops; counts are better/worse.
By group (N = 0): UCR 112 (100 in the 126) +0.035 balanced accuracy, extra 30 (26) +0.16,
16 large (matched resamples) +0.05 with log loss -0.001. The split-0 harm below 100
training cases does not hold up over 30 resamples: n < 50 (28 problems) +0.00, 50 to 99
(14) +0.09. The n < 50 problems carry the small log loss loss (+0.002, 20 worse of 28).
Fit time: Stop on Iridis, STC-C3 on Hali for resamples 1 to 29, scaled by 0.72, the
Iridis/Hali ratio over the 925 identical non-stopped fits. On UCR every N passes the
accuracy rules. On log loss N = 0 and N = 200 fail (+0.0005, p=0.02; +0.0002, p=0.047)
and N = 50 and N = 100 pass, so the log loss rule is deciding on noise-sized differences.
Multiverse resamples 1 to 29 launched 21:40 UTC; the 24 new Multiverse problems have no
Stop run at split 0.

## Covariance study (orc, Iridis 6, 21 Dec)

Design in `COVARIANCE.md`; code on orc's local branch `stc-cov` (`1a20d2dd`, from
`7dc54f30`, not yet pushed). 42 Multiverse problems, split 0, vote output, against STC-C3
from the same run (identical to Study A in all 252 files). `C3Cov-Multiverse-r0`.

| Arm | Balanced accuracy | Log loss | AUROC (weighted OvR) | Total fit (h) |
|---|---|---|---|---|
| Majority | 31.04 | 1.380 | | |
| STC-C3 | 76.62 | 0.520 | 0.889 | 0.96 |
| STC-C3-Couple (correlation coupling series, P = d pairs) | 76.85 | 0.532 | 0.876 | 0.97 |
| STC-C3-TS (log-Euclidean tangent space, ridge only) | 77.84 | 0.515 | 0.896 | 0.97 |

- Couple: +0.23 balanced accuracy (21/14, p = 0.49), log loss worse on 26 of 42 (p = 0.10).
  It wins the synthetic burst-coupling check (97.5% against 46.3%) but not the archive.
- TS: +1.22 balanced accuracy (13/11, p = 0.59), all from KINECAL-QSEO (+50 points, one
  minority case); without it +0.03. Log loss better on 32 of 42 (p = 0.003; 31 of 41,
  p = 0.006 without KINECAL-QSEO): the covariance features mainly sharpen probabilities.
- On the 4 EEG-like problems neither helps (orc: C3 69.17, Couple 67.00, TS 68.99).
- Open with Tony: resamples 1 to 9 for TS, and whether to take Couple and TS to the EEG
  core 90 (`C3-EEG-core90-r0` is the STC-C3 baseline: 49.81 balanced accuracy against a
  Majority of 40.60).

## Univariate wrap-up (Tony, 21 Dec)

Univariate first; Multiverse work is held until it is done.
- Comparators at 30 resamples on UCR 142: Shapeleter is complete. RDST (resamples 3 to 9
  and 12 to 29) and HC2's components (resamples 26 to 29) are being filled on Iridis by orc
  as new experiments writing to `~/Results/STC-Refs/UCR`. The Universe run itself is left
  alone. Shapelet comparators go first.
- HC2 at 30 resamples is rebuilt from components on goblin. HC2 variants (HC-RDST,
  HC-Shapeleter) are compared at resample 0 only; HC2 with STRIDE (HC2.1) at 30.
- Not now: Shapeleter train files beyond resample 0, the Multiverse comparator fill, the
  split-0 stopping arms on the 24 new Multiverse problems, MCR3-TS on the Multiverse 66.
- Then some minor variants, then improvements in this order (Tony, 21 Dec):
  1. Easy first: does SimpleRotF with 500 trees beat 200? Fit both heads on the same
     transform in one run, so the comparison is exactly paired and costs one transform.
     Ready (21 Dec): `compare.py --c3-trees`, experiment `stc-c3-t500-ucr-r0-29`,
     config `iridis6_c3_t500_ucr.toml` (orc, after the UCR comparator fill). It fits
     STC-C3 and writes only `STC-C3-T500` (test and train files, UCR 142, resamples
     0 to 29) to `~/Results/STC/C3T500-UCR-r0-29`; STC-C3's own files are on disk, and
     the files pair through `dictionary_sha256`. The tree seeds come from
     `SeedSequence(seed).spawn(n_estimators)`, so the first 200 of the 500 trees are
     STC-C3's: only the extra 300 differ. The metadata keeps STC-C3's head fit and
     predict times from the same task (`c3_head_fit_s`, `c3_head_predict_s`).
  2. Use the free leave-one-out loss of the PreVal ridge to choose per problem between:
     - a bigger dictionary: the cap is now min(10 x training cases, 1,000) shapelets, and
       Shapeleter's only significant edge is on problems with at least 1,000 training
       cases (+0.66 balanced accuracy, 11 of 14, p=0.048);
     - raw, Hilbert and first differences as three channels with MCR3 shapelets.
     Each candidate arm records the ridge's leave-one-out loss on its final features, so
     the selector (lowest loss, only from 50 training cases up) can be evaluated from the
     result files without a separate selection run.

### Where Shapeleter beats STRIDE (22 Dec)

Accuracy, all shared resamples (26 to 30), UCR 142: Shapeleter is significantly better on
70 problems and worse on 29 (about |t| > 2 over resamples). Most gaps are small and
persistent (median +0.42), so this is a systematic difference, not a few bad problems.
- STRIDE trails MR-Hydra and RDST on the same problems (Spearman 0.71 and 0.58, on separate
  resamples). Shapeleter and MR-Hydra both use first differences; all three keep far more
  features than STRIDE's cap of about 1,000 shapelets.
- First differences: adding them to raw + Hilbert (STC-C3-Diff-Hilbert) gives +0.36
  accuracy (64/34, p=0.011), +0.19 balanced accuracy (p=0.13) and better log loss (81/45,
  p<0.001) on 126 problems. The gain is on the problems where Shapeleter leads (+0.66,
  36/14, p=0.004; chosen from resamples 1 to 29) and about zero elsewhere (+0.10).
  Replacing Hilbert by differences does nothing overall (+0.05). One resample only.
- More draws do not help on those problems (40,000 draws: -0.43).
- Shapeleter leads most with at least 1,000 training cases (+0.93, 9/1), which fits the
  dictionary cap.

Tony (22 Dec): test this first. `stc-c3-diff-hilbert-ucr-r0-29`, UCR 142, 30 resamples,
vote only, on the fast kernels (`ajb/stc-diff-hilbert`, `iridis6_c3_diff_hilbert_ucr.toml`),
on Iridis 6 by orc because Hali's compute partition is full. Same 10,000 draws, so the run
time matches STC-C3's (0.98 times at split 0).

### First differences beside raw and Hilbert: result (22 Dec, UCR 142, 30 resamples)

STC-C3-Diff-Hilbert minus STC-C3, per-problem means (better/worse):

| Collection | Accuracy | Balanced accuracy | Log loss |
|---|---|---|---|
| UCR 112 | +0.24 (81/27, p<0.001) | +0.25 (77/31, p<0.001) | -0.005 (74/38, p<0.001) |
| Extra 30 | +0.23 (17/13, p=0.20) | +0.28 (17/13, p=0.14) | -0.005 (14/16, p=0.56) |
| UCR 142 | +0.24 (98/40, p<0.001) | +0.25 (94/44, p<0.001) | -0.005 (88/54, p<0.001) |

The same on resamples 1 to 29 only (+0.23, 95/41, p<0.001), and against the fast-kernel
control where it exists (909 fits, +0.31, 96/35). Significantly better on 54 problems and
worse on 9; the one large loss is PigAirwayPressure (-8.9). Largest gain above 1,000
training cases (+0.55, 9/1). Problems where Shapeleter leads by 0.5 or more gain 0.63, the
rest nothing. Against Shapeleter: UCR 112 accuracy -0.19 (36/70, p=0.002; STC-C3 -0.42).
Against MR-Hydra: +0.17 (51/55, p=0.96). Fit time and memory match STC-C3's.
With 500 trees as well (25 resamples so far, 3,182 fits): accuracy 0.00 (49/59, p=0.87), log
loss -0.0017 (114/28, p<0.001).

### 500 trees, split 0 (22 Dec, Hali, complete)

UCR 142, 500 against 200 trees on the fast kernels: accuracy 86.05 and 86.05 (24/39,
p=0.38), balanced accuracy 84.08 and 84.07 (p=0.50), log loss 0.4204 and 0.4213 (88/54,
p=0.014), at about 1.6 times the fit time (different nodes). No accuracy gain: keep 200.

### Bigger dictionary, 4a (22 Dec, running on Hali)

STC-C3-K2000 and STC-C3-K4000 keep up to min(10 n, 2,000 or 4,000) shapelets from the same
10,000 draws (STC-C3: 1,000). The cap rises on 81 and 84 of the 142 problems; elsewhere the
arms equal STC-C3. `hali_c3_dict_ucr.toml`, `ajb/stc-dict`, with STC-C3 as the control.
Submitted to Hali 22 Dec 10:42 UTC (426 tasks, `6519d314`).

### Can the leave-one-out loss choose the set-up? (22 Dec)

126 UCR problems, split 0, from result files: choose per problem between STC-C3 and one
alternative by the ridge's leave-one-out log loss. Accuracy against STC-C3: Diff-Hilbert
always +0.36, chosen +0.20; Diff always +0.05, chosen +0.16; D20K always -0.17, chosen
-0.03; D40K always -0.32, chosen -0.12. It picks the more accurate arm on 55 to 59% of the
problems where they differ: protection against a bad option, not a way to gain from a good
one. So adopt changes that help overall, and add stopping last (Tony: STOP is parked until
the algorithm is settled).

### HC2 with the shapelet component replaced (22 Dec)

UCR 142, resample 0, rebuilt from files (Arsenal, DrCIF-500, TDE, prior correction 0.5):
balanced accuracy HC2 84.80, +STRIDE 85.34 (p=0.025), +RDST 84.40 (p=0.024, worse),
+Shapeleter 84.78. Over resamples 0 to 25, +STRIDE against HC2: accuracy +0.27 (p=0.004),
balanced accuracy +0.49 (p<0.001). Files: `D:/Results/STC/HC2-UCR142-variants` and, for the
126 problems at resamples 1 to 22, `HC2-UCR-r0-22`.

## Speed of the implementation (21 Dec)

Same method, faster code (a51d661e). Window scales are shared between shapelets with
the same channel and stride, and the forest rotates a feature only at the nodes that try
it. The old kernel remains as the reference for the tests, for multi-channel shapelets
and for the closed pooling and ranking studies. Results can differ from stored C3 files
at rounding level (accepted by Tony).

Running on Hali from `ajb/stc-speed`, reference worktree at 7cf31445 (`speed.py`):

| Experiment | Problems | Resamples | Results |
|---|---|---|---|
| `stc-speed-ucr-r0-29` | UCR 142 | 0-29 | `~/Results/STC/Speed-UCR142-r0-29` |
| `stc-speed-mv-r0-29` | Multiverse 42 | 0-29 | `~/Results/STC/Speed-Multiverse-r0-29` |

Each task runs, one after another on one node and one thread, STC-C3 on the new code with
and without train estimates, aeon's RDST, and (resamples 0-2) STC-C3 on the old code. The
header of each `STC-C3-Fast` test file holds the times, peak memory and differences.
Accept the new code if accuracy, balanced accuracy and log loss show no systematic change
and peak memory does not rise.

Resample 0 (22 Dec), same node, one thread, summed over problems:

| Collection | Arm | Accuracy | Balanced accuracy | Log loss | Fit (min) | Predict (min) | Largest peak (GB) |
|---|---|---|---|---|---|---|---|
| UCR 142 | new, no train estimates | 86.05 | 84.07 | 0.421 | 31.7 | 3.1 | 2.7 |
| UCR 142 | new, train estimates | 86.05 | 84.07 | 0.421 | 36.4 | 3.1 | 2.7 |
| UCR 142 | old, train estimates | 86.04 | 84.06 | 0.422 | 252.6 | 53.8 | 4.0 |
| UCR 142 | RDST | 85.37 | 82.64 | 5.053 | 23.2 | 24.9 | 9.9 |
| UCR 142 | Majority | 36.35 | 28.82 | 1.551 | | | |
| Multiverse 41 | new, no train estimates | 78.65 | 76.01 | 0.531 | 9.7 | 0.4 | 0.9 |
| Multiverse 41 | new, train estimates | 78.65 | 76.01 | 0.531 | 11.3 | 0.4 | 0.9 |
| Multiverse 41 | old, train estimates | 78.63 | 76.06 | 0.531 | 64.4 | 5.0 | 1.1 |
| Multiverse 41 | RDST | 77.37 | 72.93 | 7.816 | 22.6 | 12.9 | 7.0 |
| Multiverse 41 | Majority | 43.51 | 31.39 | 1.370 | | | |

The new code meets the acceptance rule: no significant difference from the old code in
any measure (all p > 0.3) and peak memory at most 1.01 times the old. The dictionary
changes on 24 of 142 UCR and 6 of 41 Multiverse problems, through ties at rounding level.

Next, each tested alone: larger scoring tiles, a 32-bit kernel, a 32-bit forest, and
keeping the features of class-floor additions (STRIDE_PROFILE.md, step 5).

## Later

- Multi-channel shapelets across views of one channel (raw, Hilbert, first differences):
  Tony, "not yet".
- Channel partners chosen by correlation or quality instead of at random, if Study A
  shows any multi-channel gain.
- EEG (Neuroverse) on Iridis once the design is settled.

## Is the remaining gap location? (22 Dec)

Tony's question: does STRIDE 0.2 lose to Shapeleter and MR-Hydra where the class depends
on location rather than shape? Tested with interval methods and with Rotation Forest on
the raw series. Accuracy minus STRIDE 0.2, UCR 112, paired resamples (raw Rotation
Forest mostly resample 0). "Hard" is the 23 problems where both lead by more than 1.

| | Hard (23) | More than 1,000 cases (7) | Others (84) |
|---|---|---|---|
| Rotation Forest, raw | -5.21 | -4.86 | -10.82 |
| TSF | -5.59 | -6.88 | -8.45 |
| DrCIF | -1.25 | -0.02 | -2.71 |
| QUANT | -0.55 | +0.04 | -2.33 |
| RSTSF | -1.84 | -0.19 | -2.94 |
| Arsenal (no location) | +1.11 | -2.04 | -2.25 |

Mostly not location. Interval and tabular methods do not gain significantly on the hard
problems relative to the others (all p > 0.1); Arsenal does (median +2.07, p < 0.001), and
its gap tracks MR-Hydra's (rho 0.74 on split halves, against 0.22 to 0.35 for interval
methods). Location does matter on a few aligned problems: ChlorineConcentration (raw
Rotation Forest +13.5), MelbournePedestrian, Crop, PhalangesOutlinesCorrect and several
other Phalanx problems. Scoring candidates on at most 500 cases would save up to 25% of
the UCR 142 fit time, at most 1,000 cases 8%; Crop is dominated by the forest.

## Less memory and time for many cases (22 Dec): `STC-C3-Lean`

No location features (Tony): STRIDE stays with MAX and PPV. Three arms against STRIDE 0.2
(`STC-C3-Diff-Hilbert`), `iridis6_c3_lean_ucr.toml`, UCR 142 split 0, run by orc.

- **Lean**: the same model up to rounding. Float32 features written in blocks of cases,
  no training features held per candidate slot above 1,000 cases, the ridge from its Gram
  matrix in blocks with an in-place eigendecomposition, a float32 forest copy, and bigger
  scoring batches (100 to 2,500 candidates, at most 500,000 features).
- **Lean-S1000, Lean-S500**: candidates also scored on at most that many cases, shared
  evenly between classes. They are still drawn from every case.

Desktop, one thread, split 0. Lean kept 0.2's dictionary on every problem below.

| | n | m | Fit (s), 0.2 | Fit (s), Lean | Memory (MB), 0.2 | Lean |
|---|---|---|---|---|---|---|
| PhalangesOutlinesCorrect | 1,800 | 80 | 73.5 | 63.1 | 217 | 86 |
| Adiac | 390 | 176 | 20.4 | 15.1 | 107 | 80 |
| Computers | 250 | 720 | 15.4 | 7.0 | 20 | 27 |
| ACSF1 | 100 | 1,460 | 9.9 | 5.7 | 12 | 16 |

Desktop load varied, so the PhalangesOutlinesCorrect times are rough. One test label of
391 changed on Adiac, none of 858 on PhalangesOutlinesCorrect.

**Profile of 0.2.** Over UCR 142 at split 0 (Iridis) the transform takes 66% of the fit:
17% for series up to 100 long, 85% over 700. Inside scoring on Computers and ACSF1, window
standard deviations took 62 to 69%, because only candidates in one batch share them; bigger
batches made the transform 1.9 to 2.5 times faster there and 1.4 to 1.5 times on
PhalangesOutlinesCorrect and Adiac, with identical features. On short series growing the
trees is about 60% of the fit, and half of the trees are the bootstrap ones for the train
estimate, which only HIVE-COTE needs.

## Bigger dictionary, result (22 Dec): `stc-c3-dict-ucr-r0`

UCR 142, resample 0, based on STRIDE 0.1 (no differences). p-values are against 1,000.

| Shapelets kept, at most | Accuracy | Balanced accuracy | Log loss | Fit (min) | Predict (min) | Median memory (MB) |
|---|---|---|---|---|---|---|
| 1,000 (0.1) | 86.05 | 84.07 | 0.421 | 38.2 | 3.4 | 26 |
| 2,000 | 86.30 (p<0.001) | 84.31 (p=0.001) | 0.417 | 43.8 | 4.9 | 47 |
| 4,000 | 86.34 (p=0.001) | 84.31 (p=0.002) | 0.417 | 48.0 | 6.9 | 56 |
| Majority | 36.35 | 28.82 | 1.551 | | | |

2,000 gets nearly all of the gain. Not adopted: not yet tested with first differences, and
it costs memory.

## Speed ideas still open (22 Dec)

- Skip the 200 bootstrap trees when no train estimate is needed: fit 36.4 to 31.7 minutes
  on UCR 142 for 0.1, same predictions. Already in the code (plain `fit`).
- 32-bit scoring: the inner loop alone, on the desktop, is 1.2 times faster at length 500,
  1.3 at 2,000 and 1.4 at 4,700, but 0.9 at 80. Use for long series only. Not built.
- Scoring tile size: no gain (256 to 2,048 all within noise or slower). Closed.
- Keeping class-floor features: closed, works against the memory aim.

The Hali speed studies `stc-speed-ucr-r0-29` and `stc-speed-mv-r0-29` were stopped by Tony
on 22 Dec; resamples 0 to 2 are complete.

## Low-memory STRIDE 0.2, result (22 Dec): `stc-c3-lean-ucr-r0`

UCR 142, resample 0, one Iridis node. Fit and predict are totals; memory is the peak rise.

| | Accuracy | Balanced accuracy | Log loss | Fit (min) | Predict (min) | Largest memory (MB) |
|---|---|---|---|---|---|---|
| 0.2 | 86.30 | 84.16 | 0.415 | 33.3 | 2.7 | 1,798 |
| Lean | 86.31 | 84.17 | 0.415 | 26.8 | 2.5 | 588 |
| Lean, scored on 1,000 cases | 86.31 | 84.17 | 0.415 | 24.0 | 2.5 | 588 |
| Lean, scored on 500 cases | 86.29 | 84.15 | 0.415 | 20.0 | 2.5 | 586 |
| Majority | 34.47 | 28.82 | 1.551 | | | |

No accuracy difference from 0.2 (all p > 0.4). Lean kept 0.2's dictionary on all 142.

## Dictionary rule under test (22 Dec): `stc-c3-lean-k2000-ucr-r0`

Tony: keep up to min(10 n, 2,000) shapelets. In 0.1 the gain from 2,000 was unrelated to
length, training set size or number of classes (rank correlations below 0.1, p > 0.5), so
there is no length term; 4,000 added 0.04. Low-memory 0.2 with and without the new cap,
UCR 142 split 0, `iridis6_c3_lean_k2000_ucr.toml`, 284 tasks, run by orc. The cap was
chosen on UCR, so the Multiverse is the untuned check, after this.

**Result (22 Dec).** UCR 142, resample 0, one Iridis node, candidates scored on all cases.

| Shapelets kept, at most | Accuracy | Balanced accuracy | Log loss | Fit (min) | Predict (min) | Median memory (MB) | Largest (MB) |
|---|---|---|---|---|---|---|---|
| 1,000 | 86.31 | 84.17 | 0.415 | 26.4 | 2.5 | 22 | 585 |
| 2,000 | 86.50 (p=0.007) | 84.42 (p=0.007) | 0.411 | 29.4 | 3.5 | 36 | 585 |
| Majority | 34.47 | 28.82 | 1.551 | | | | |

## STRIDER 1.0 candidate, then called STRIDE 0.4 (22 Dec): `stc-c3-lean-s1000-k2000-ucr-r0-29`

0.3 with up to min(10 n, 2,000) shapelets: `STC-C3-Lean-S1000-K2000`. UCR 142, 30
resamples, 4,260 tasks, `iridis6_c3_lean_s1000_k2000_ucr.toml`, run by orc. It becomes STRIDER 1.0
only if Tony adopts it. Main question: is UCR 112 accuracy level with Shapeleter, which
leads 0.2 by 0.19 (p=0.002) over 30 resamples? 32-bit scoring for long series is left out
on purpose and tested after this run (Tony).

## STRIDE 0.2 on the Multiverse (22 Dec): `stc-c3-diff-hilbert-mv66-r0-29`

62 of the 66 problems, those every classifier has, paired on shared resamples (30 for most;
one for MR-Hydra on 10 large ones). p-values are against 0.2. Cost at resample 0, on
different machines.

| | Accuracy | Balanced accuracy | Log loss | Fit (h) | Largest memory (GB) |
|---|---|---|---|---|---|
| HC2 corrected | 80.99 (p=0.14) | 78.42 (p=0.29) | 0.503 | 814 | 48.4 |
| STRIDE 0.2 | 80.07 | 77.79 | 0.503 | 1.5 | 3.4 |
| STRIDE 0.1 | 80.43 (p=0.28) | 77.96 (p=0.47) | 0.504 | slow kernels | 2.9 |
| MR-Hydra | 80.53 (p=0.89) | 77.12 (p=0.26) | 6.726 | 3.8 | 82.1 |
| RDST | 79.79 (p=0.44) | 75.53 (p=0.043) | 6.982 | 18.6 | 36.7 |
| STC | 76.18 (p<0.001) | 71.65 (p<0.001) | 0.627 | | |
| Majority | | 31.25 | 1.393 | | |

First differences do not help here (-0.36 accuracy on all 66, p=0.31). The transform is 39%
of the total fit time over the 66, and 7 to 9% on the two largest (Tiselac,
AustraliaRainfall), where the classifiers dominate. A GPU transform alone would make the
whole collection at most 1.6 times faster.

## Shapelet comparison with the STRIDER 1.0 candidate (22 Dec): `stc-c3-lean-s1000-k2000-ucr-r0-29`, resamples 0 to 20

Partial: 21 of 30 resamples, all 142 problems (2,981 paired fits; RDST lacks Crop resample
11). p-values are paired Wilcoxon tests over problems against the candidate. Cost is
resample 0, on different machines.

| | UCR 112 acc | bal | Extra 30 acc | bal | UCR 142 acc | bal | Log loss | Fit (min) | Largest memory (MB) |
|---|---|---|---|---|---|---|---|---|---|
| STRIDER 1.0 candidate | 88.73 | 87.04 | 83.03 | 80.08 | 87.52 | 85.57 | 0.392 | 27 | 586 |
| 0.2 | 88.54 | 86.81 | 82.86 | 79.89 | 87.34 (p<0.001) | 85.35 (p<0.001) | 0.395 | 34 | 1,798 |
| Shapeleter | 88.71 (p=0.06) | 86.68 | 81.79 | 76.80 | 87.24 (p=0.42) | 84.59 (p=0.13) | 3.803 | 950 | 20,603 |
| MR-Hydra | 88.35 | 86.54 | 82.38 | 78.82 | 87.09 (p=0.10) | 84.91 (p=0.015) | 4.458 | 51 | 10,846 |
| RDST | 87.69 | 85.64 | 81.18 | 76.28 | 86.31 (p<0.001) | 83.66 (p<0.001) | 4.727 | 23 | 9,202 |
| STC | 86.21 | 84.01 | 76.40 | 71.04 | 84.13 (p<0.001) | 81.27 (p<0.001) | 0.548 | not recorded | |
| Majority | 34.26 | 29.48 | 35.25 | 26.36 | 34.47 | 28.82 | 1.551 | | |

HC2-latest on UCR 112, same resamples: 89.36 and 87.82, ahead of the candidate (-0.64
accuracy, p=0.002).

The gain over 0.2 holds without resample 0, which suggested it: +0.18, 85 better and 29
worse. On UCR 112 the mean equals Shapeleter's, but Shapeleter is ahead on 66 problems and
behind on 37. Most of the mean accuracy lead over Shapeleter on UCR 142 comes from the three
FloodModeling problems: +0.28 with them, +0.05 without.

Other shapelet classifiers, resample 0, accuracy with the candidate on the same problems:
InterpGN 79.55 against 86.49 (142 problems), SBM 75.16 (142), ShapeConv 67.62 (142), RSAST
79.54 against 86.97 (114), SAST 82.58 against 89.00 (70), CSL 76.03 against 87.10 (90). All
p<0.001. RSAST, SAST and CSL are partial and lack mostly the slow problems.

**Where the candidate is behind** (resamples 0 to 20, accuracy):

- More than 1,000 training cases (10 problems): behind MR-Hydra on all 10, by 0.82 on
  average (p=0.002); behind Shapeleter on 8, by 0.09.
- Length up to 150 (39 problems): behind Shapeleter on 25, by 0.16 (p=0.04).
- Behind Shapeleter, RDST and MR-Hydra: PLAID (-4.6 against Shapeleter), Lightning2,
  Colposcopy, CricketY, ECG200, Ham and MelbournePedestrian, among 13 by more than 0.5. It is
  ahead of all three by more than 0.5 on 28.
- HC2 is far ahead on PigAirwayPressure (16), SemgHandMovementCh2 (10), EthanolLevel (7) and
  Lightning2 (7).

## Univariate finished, back-fill running (22 Dec)

Tony: stop changing the univariate design, back-fill every shapelet classifier on UCR 142
over 30 resamples, then settle multivariate and regression. The threaded and GPU versions
(`ajb/stc-gpu`) are tested after that, so the GPU timing check is cancelled.

Requested from orc: the rest of the STRIDER 1.0 candidate, RSAST, SAST, the six deep shapelet
classifiers, and two new comparators, `RDST-PreVal` and `Shapeleter-PreVal`
(`_preval_comparators.py`). These keep the published features and replace the ridge with the
prevalidated ridge from STRIDE's head, so they show how much of any difference, and of the
log loss gap in particular, is the head and not the shapelets.

## STRIDER 1.0, all 30 resamples (22 Dec)

4,260 of 4,260 results, no failures, all splits match. Accuracy / balanced accuracy, and
log loss on UCR 142. Fit time and largest memory are for resample 0 of UCR 142.

| | UCR 112 | Extra 30 | UCR 142 | log loss | fit | memory |
|---|---|---|---|---|---|---|
| STRIDER 1.0 | 88.76 / 87.08 | 83.04 / 80.09 | 87.55 / 85.60 | 0.391 | 27 min | 0.6 GB |
| STRIDE 0.2 | 88.57 / 86.85 | 82.88 / 79.89 | 87.36 / 85.38 | 0.394 | 34 min | 1.8 GB |
| Shapeleter | 88.75 / 86.72 | 81.82 / 76.82 | 87.29 / 84.63 | 3.789 | 15.8 h | 21 GB |
| MR-Hydra | 88.40 / 86.58 | 82.44 / 78.85 | 87.14 / 84.95 | 4.442 | 51 min | 11 GB |
| RDST | 87.70 / 85.65 | 81.19 / 76.27 | 86.32 / 83.67 | 4.724 | 23 min | 9 GB |
| STC | 86.30 / 84.10 | 76.44 / 71.06 | 84.21 / 81.35 | 0.545 | not recorded | not recorded |
| Majority | 34.26 / 29.48 | 35.25 / 26.36 | 34.47 / 28.82 | 1.551 | | |

HC2-latest has resamples 0 to 25 only. On those, HC2 against STRIDER 1.0: UCR 112 89.40 / 87.85
against 88.74 / 87.05 (STRIDER 1.0 minus HC2 -0.65 accuracy, p=0.002); extra 30 82.41 / 79.11
against 83.06 / 80.11 (+0.65, p=0.35); UCR 142 87.92 / 86.01 against 87.54 / 85.58 (-0.38,
p=0.02), log loss 0.399 against 0.392. HC2 fit 68 h, 7.4 GB.

STRIDER 1.0 minus Shapeleter, accuracy: UCR 112 +0.01 (40 better, 65 worse, p=0.054); UCR 142
+0.26 (58/77, p=0.36), or +0.04 without the three FloodModeling problems.

## HC2 rebuilt with STRIDER 1.0 (22 Dec)

STC replaced by STRIDER 1.0; Arsenal, DrCIF-500, TDE, weighting and prior correction (0.5)
unchanged. Resamples 0 to 25, accuracy / balanced accuracy / log loss:

| | UCR 112 | Extra 30 | UCR 142 |
|---|---|---|---|
| HC2 + STRIDER 1.0 | 89.47 / 87.99 / 0.346 | 83.67 / 81.27 / 0.505 | 88.24 / 86.57 / 0.380 |
| HC2 + STRIDE 0.1 | 89.41 / 87.92 / 0.347 | 83.66 / 81.20 / 0.505 | 88.19 / 86.50 / 0.381 |
| HC2 (STC) | 89.40 / 87.85 / 0.361 | 82.41 / 79.11 / 0.541 | 87.92 / 86.01 / 0.399 |
| STRIDER 1.0 alone | 88.74 / 87.05 / 0.359 | 83.06 / 80.11 / 0.512 | 87.54 / 85.58 / 0.392 |

Against HC2: UCR 112 +0.07 accuracy (76 better, 30 worse, p<0.001) and +0.14 balanced; UCR
142 +0.32 (98/38, p<0.001) and +0.57. The same without resample 0 (+0.32, 97/38). Against
STRIDE 0.1 in HC2: +0.05 (87/40, p<0.001). Worst against HC2: EthanolLevel -7.8,
PigAirwayPressure -5.6, DodgerLoopDay -3.1. Files: `D:/Results/STC/HC2-UCR142-variants/HC2+STRIDE0.4`
(3,820; resamples 27 to 29 and part of 26 wait for HC2's other components).

Fit time with train estimates, resample 0, UCR 142, one thread (last field of the results
files): Arsenal 5.9 h, DrCIF-500 14.3 h, TDE 4.8 h, STC 32.2 h, STRIDER 1.0 0.45 h. So the sum
is 57.1 h with STC and 25.4 h with STRIDER 1.0. This also fills in the STC time marked "not
recorded" above. Components ran on different machines, so treat it as approximate.

**Complete, 30 resamples (23 Dec).** Resamples 26 to 29 built from the Iridis reference fill, same
builder and prior correction (0.5); the script reproduces 8 of 8 stored files. Files are in the same
folders (`HC2`, `HC2+STRIDE0.4`). UCR 142 x 30, no split mismatches:

| | UCR 112 | Extra 30 | UCR 142 |
|---|---|---|---|
| HC2 + STRIDER 1.0 (HC2.1) | 89.48 / 88.02 / 0.346 | 83.63 / 81.22 / 0.505 | 88.25 / 86.58 / 0.380 |
| HC2 (STC) | 89.41 / 87.87 / 0.361 | 82.38 / 79.05 / 0.542 | 87.92 / 86.01 / 0.399 |
| STRIDER 1.0 alone | 88.76 / 87.08 / 0.359 | 83.04 / 80.09 / 0.512 | 87.55 / 85.60 / 0.392 |

HC2.1 against HC2 on UCR 142: +0.32 accuracy (93 better, 44 worse), +0.57 balanced (99/38), log loss
-0.020 (116/26), all p<0.001. STRIDER 1.0 against HC2: -0.37 accuracy (p=0.02), -0.41 balanced
(p=0.008), log loss -0.008 (p=0.02). This replaces the tables on resamples 0 to 25.

## STRIDER 1.0 on the Multiverse (23 Dec): `stc-c3-lean-s1000-k2000-mv66-r0-29`

Ran on Iridis 6 (orc, `538e3eb0`): 1,980 fits, no failures. STRIDER 1.0 generalises: it is a
little better than 0.1 and 0.2 on all 66 problems, and faster.

Core 66, 30 resamples (accuracy / balanced accuracy / log loss, CPU hours per resample):

| Classifier | Acc | Bal acc | Log loss | Fit |
|---|---|---|---|---|
| STRIDER 1.0 | 82.97 | 80.18 | 0.456 | 2.2 h |
| STRIDE 0.1 | 82.77 | 79.99 | 0.459 | 10.0 h (older code) |
| STRIDE 0.2 | 82.74 | 79.96 | 0.458 | 2.7 h |
| Majority | | 30.18 | 1.436 | |

STRIDER 1.0 against 0.2: +0.22 balanced accuracy (42/18, p<0.001). Against 0.1: +0.20 (46/19,
p=0.02).

The 62 problems that every classifier has, on the resamples they share (1,541 fits); time
and memory at resample 0:

| Classifier | Acc | Bal acc | Log loss | Fit | Most memory |
|---|---|---|---|---|---|
| HC2 (corrected) | 80.99 | 78.42 | 0.503 | 814 h | 48 GB |
| STRIDER 1.0 | 80.66 | 78.15 | 0.501 | 1.1 h | 3.4 GB |
| MR-Hydra | 80.53 | 77.12 | 6.726 | 3.8 h | 82 GB |
| RDST | 79.79 | 75.53 | 6.982 | 19 h | 37 GB |
| STC | 76.18 | 71.65 | 0.627 | about 105 h with train estimate | not recorded |
| Majority | | 31.25 | 1.393 | | |

STRIDER 1.0 against HC2: -0.27 balanced accuracy (25/37, p=0.41). Against MR-Hydra: +1.03
(36/25, p=0.09). Against RDST: +2.62 (p=0.02). At resample 0 alone HC2 is 1.6 ahead on 66
problems (p=0.04). HC2 has only resample 0 on 11 large problems.

### HC2 with STRIDER 1.0 on the Multiverse, resample 0

Both rebuilt from the same component files, which have train files for resample 0 only, so
this is one resample. 65 of 66 problems: CrowdSourced has no TDE train file.

| Classifier | Acc | Bal acc | Log loss |
|---|---|---|---|
| HC2 with STRIDER 1.0 | 80.01 | 77.50 | 0.535 |
| HC2 | 80.01 | 76.61 | 0.539 |

The swap gives +0.89 balanced accuracy (39/16, p=0.01), the same accuracy (33/22, p=0.34)
and log loss -0.005 (p=0.11). On the 62 problems MR-Hydra also has (accuracy / balanced
accuracy / log loss): HC2 with STRIDER 1.0 79.75 / 77.89 / 0.534, HC2 79.81 / 77.09 / 0.543,
STRIDER 1.0 77.63 / 75.21 / 0.554, MR-Hydra 77.49 / 74.25 / 7.774, Majority balanced 30.58,
log loss 1.422.

## Shapelets over several channels, resamples 1 to 29 (23 Dec): `stc-c3-mcr3-mv-r1-29`

MCR3 (each candidate spans 1 to 3 channels) against STRIDE 0.1, 42 development problems,
29 new resamples: accuracy +0.64 (30/11, p=0.003), balanced accuracy +0.50 (24/17,
p=0.08), log loss -0.016 (14/28, p=0.005), 1.17 times the fit time. Smaller than at
resample 0 (+1.49) but in the same direction. At 83.19 / 80.27 / 0.446 it is ahead of the
corrected HC2 on the same fits (82.73 / 80.01 / 0.460, not significant). The gain is on
Handwriting, Libras and KIMORE; it loses on PhotoStimulation.

Next: MCR3 with the STRIDER 1.0 settings on the core 66, below.

## STRIDER 1.0 with several channels per shapelet (23 Dec): `stc-c3-lean-s1000-k2000-mcr3-mv66-r0-29`

Approved by Tony, for orc on Iridis 6. `STC-C3-Lean-S1000-K2000-MCR3` is STRIDER 1.0 with one
change: each candidate spans 1 to 3 channels, the number drawn uniformly, all from the same
representation (raw, difference or Hilbert). 66 problems, resamples 0 to 29, 1,980 tasks,
test and train files. With one channel it is STRIDER 1.0 itself, so the UCR results stand.

STRIDER 1.0 scores candidates on at most 1,000 cases, which only the fast kernel supports, and that
kernel took one channel per shapelet. This run would have failed on the 24 problems with
more than 1,000 training cases. `pooling.py` now has a fast kernel for channel sets, tested
against the original: same shapelets, 5 to 8 times faster (one thread, three problems),
which leaves the transform 1.3 to 1.8 times the cost of STRIDER 1.0's. It also replaces the slower kernel in the earlier MCR3 arms, whose
scores change only by rounding.

Read it against STRIDER 1.0 (`C3LeanS1000K2000-Multiverse66-r0-29`), decided before the run:
1. adopt it for the Multiverse if balanced accuracy over the 66 problems and 30 resamples
   is higher (Wilcoxon p < 0.05) and log loss is not worse;
2. the 24 problems outside the 42 used in development are the clean check, and should agree
   in direction;
3. report fit time and memory beside both.

## Two kernel bugs fixed (23 Dec)

Found by orc on 22 Dec, fixed in `pooling.py` for the one-channel and channel-set kernels.
- **Nearly flat windows.** Windows whose variance is below 1e-6 of their mean square (after
  centring the series) are redone about a local origin, both the standard deviation and the
  dot product, from the original values. Errors against the reference kernel: 0.34 to 4e-14
  on opposite offsets of 1e7, 2e-6 to 4e-9 on ACSF1. ACSF1's remaining PPV differences (up
  to 0.2) are not errors: about 290 identical windows have a true response equal to the
  cutoff to 1e-15, and the last digit decides.
- **Short queries.** A case too short for a template is always refused. Before, a stride
  longer than the series could share another template's key and return -inf.

Old against new on nine problems (5,000 draws, up to 200 cases, the first six UCR): the same
shapelets on all nine, features equal to 2e-6. The transform takes 5 to 10% longer, 24% on
EthanolLevel, where 15% of the windows are nearly flat. Results before this commit used the
old kernels.

**Accuracy check (Tony approved, 23 Dec; orc, Iridis 6).** `stc-strider-kernels-ucr-r0` and
`stc-strider-kernels-mv66-r0`: STRIDER 1.0 with the new kernels at resample 0, 208 tasks,
against resample 0 of the stored runs. Set before any results: keep the fix unless, on
either collection, accuracy or balanced accuracy falls by more than 0.1 on average or any
measure is significantly worse. Problems without nearly flat windows should be identical.

**Result (scored on goblin): keep the fix.** Resample 0, new against stored. UCR 142: 86.49 /
84.40 / 0.411 in both, 112 of 142 prediction files identical, balanced accuracy -0.0006.
Multiverse 66: 77.88 / 74.71 / 0.549 in both, 51 of 66 identical, -0.0006. Largest change on any
problem 0.11 (ElectricDeviceDetection). No measure is worse. Fit time and memory unchanged.

## Stopping with STRIDER 1.0 (23 Dec): abandoned (Tony)

STOP (Study C) was made to work with scoring on a sample and tried on the desktop. No
accuracy was measured. Tony abandoned it, because:
- **Little to save.** STRIDER 1.0's transform is half of the fit on UCR 142 and most of the
  rest is the forest. With Study C's draw counts at split 0 and free checks, the fit would
  fall by at most 19% on UCR 142 and 6% on the 42 Multiverse problems.
- **The checks cost more than that.** Transform time with STOP, over the time without, for
  a check that computes the loss only, on at most 500 cases (one run each, training split):

| Problem | Cases | Draws used | Time |
|---|---|---|---|
| ACSF1 | 100 | 4,000 | 0.42x |
| Coffee | 28 | 4,000 | 0.99x |
| Heartbeat (1 to 3 channels) | 204 | 10,000 | 1.02x |
| BasicMotions (1 to 3 channels) | 40 | 4,000 | 1.04x |
| GunPoint | 50 | 4,000 | 1.12x |
| NATOPS (1 to 3 channels) | 180 | 10,000 | 1.29x |
| ECG5000 | 500 | 10,000 | 1.32x |
| Wafer | 1,000 | 10,000 | 1.34x |
| Adiac | 390 | 10,000 | 1.51x |
| Symbols | 25 | 5,700 | 1.67x |

It helps only on long series with few cases. The code is in a git stash on goblin.

## STRIDER 1.0 on the EEG core 90 (23 Dec): `stc-c3-lean-s1000-k2000-mcr3-eeg-core90-r0`

Approved by Tony, for orc on Iridis 6 after the Multiverse run above. Two arms, STRIDER 1.0
with one channel per shapelet and with 1 to 3, on the 90 subject-independent problems at
split 0: 180 tasks. EEG is the weakest collection for this method: STRIDE 0.1 has 49.81
balanced accuracy, below STC (50.09), Arsenal (51.30) and HC2 without TDE (52.55; p<0.001). With 0.1, 1 to 3
channels gained 0.98 on 80 problems (p=0.047). STRIDE 0.1 took 37.5 h for the 90 with the
older code; 73 of the 90 have more than 1,000 training cases, so scoring on a sample should
matter most here.

Questions, in order: do 1 to 3 channels beat one on balanced accuracy (and log loss no
worse); does either beat STRIDE 0.1; how far behind HC2 is the better one. HC2 on EEG is
always HC2-noTDE-500-pc (Arsenal, DrCIF-500, STC, prior correction 0.5): Tony has dropped TDE
for EEG. HC2.1 there is the same with STRIDER 1.0 in place of STC, built from the train files
of this run. Tables also include MR-Hydra, Majority, time and memory. One split only, so read it with the
Multiverse result, not alone.

**Result (90 problems, split 0).** HC2.1 built with the script that reproduces HC2-noTDE-500-pc (10
of 10 files checked). Files: `D:/Results/STC/HC2-EEG-core90-r0`.

| | accuracy | balanced | log loss | AUROC | fit | memory |
|---|---|---|---|---|---|---|
| HC2, no TDE | 54.95 | 52.55 | 0.897 | 66.04 | 1,626 h | not recorded |
| HC2.1, 1 to 3 channels | 54.22 | 52.16 | 0.916 | 65.92 | 1,181 h | not recorded |
| HC2.1 | 54.18 | 52.14 | 0.918 | 65.74 | 1,179 h | not recorded |
| Arsenal | 54.69 | 51.30 | 4.173 | 64.43 | not recorded | not recorded |
| STRIDER 1.0, 1 to 3 channels | 52.55 | 50.61 | 0.965 | 63.64 | 6.7 h | 52 GB |
| STC | 53.63 | 50.09 | 0.934 | 63.74 | not recorded | not recorded |
| STRIDER 1.0 | 51.88 | 49.97 | 0.969 | 63.43 | 4.5 h | 52 GB |
| STRIDE 0.1 | 51.60 | 49.81 | 0.974 | 63.61 | 37.5 h | 34 GB |
| MR-Hydra | 52.14 | 49.69 | 16.529 | 58.21 | 18.3 h | 130 GB |
| RDST | 52.34 | 49.13 | 16.463 | 57.69 | 495 h | 78 GB |
| Majority | | 40.60 | 0.972 | 50.00 | | |

1. 1 to 3 channels against one: +0.64 balanced (50/37, p=0.16), log loss -0.005 (p=0.30). Same
   direction as the Multiverse, not significant.
2. Neither beats STRIDE 0.1 (1 to 3: +0.79, 41/48, p=0.53). The gain is speed.
3. 1 to 3 channels against HC2: -1.95 balanced (29/59, p<0.001). Against STC: +0.52 (p=0.74), but
   log loss is worse (+0.031, p=0.004). Log loss is barely below Majority.
4. HC2.1 does not improve HC2 on EEG: -0.39 balanced (p=0.69) and worse log loss (+0.019, p<0.001).

Times come from different machines and thread counts.

## HC2.1 on the Multiverse beyond resample 0 (23 Dec): not run

HC2.1 needs train files to weight its components. Arsenal, DrCIF-500 and TDE have them for
resample 0 only, so resamples 1 to 29 need new fits with train estimates. From the resample
0 times of the three (65 problems): about 1,140 core-hours a resample, 950 of them TDE. The
47 problems under 5 hours need 32 a resample, about 920 core-hours for all 29.

## Prevalidated ridge for RDST and Shapeleter (23 Dec)

UCR 142. RDST-PreVal, 30 resamples: 86.12 / 84.30 / 0.612 against RDST 86.32 / 83.67 /
4.724. Shapeleter-PreVal, resamples 0 to 18: 87.03 / 85.29 / 0.489 against Shapeleter
87.24 / 84.59 / 3.806. The head repairs log loss and gains 0.6 to 0.7 balanced accuracy,
but STRIDER 1.0 is still ahead of RDST-PreVal (+1.30 balanced accuracy, 94/46, p<0.001),
and has the better log loss than both. Against Shapeleter-PreVal it is level over the 142
(+0.25, 54/80, p=0.11) and slightly behind on UCR 112 (-0.23, 38/66, p=0.008).

## Deep shapelet classifiers, resample 0 (23 Dec)

UCR 142 on H200 GPUs, balanced accuracy / log loss: InterpGN 77.15 / 1.312, CSL 73.75 /
0.724, SBM 71.90 / 0.711, SoftShape 69.43 / 2.701, ShapeConv 64.93 / 1.858; STRIDER 1.0 84.40
/ 0.411. MILLET is still running. These are our ports, not the authors' code.

## UniShape and VQShape (23 Dec): wrapped, not run

Branch `ajb/stc-shape-fms`, `_wip/shape_foundation/README.md`. Resample 0 only, because
both were pretrained on the archives' original train splits.

## Transfer learning (23 Dec): `stride-shapelet-pool-ucr-r0-4`

Handed to orc for Iridis 6, ahead of the RSAST and SAST back-fill. Design and decision rule:
`SHAPELET_POOL.md` on `ajb/stc-shapelet-pool` (`202b6d20`).

## Subject overlap when the Multiverse is resampled (23 Dec, Tony)

Many Multiverse problems have original splits that separate subjects. Resampling mixes the
subjects, so the same people are in train and test and scores are inflated. The interval
survey's rule marks a problem when its original split is more than three standard deviations
below the mean of the resamples, averaged over eight interval classifiers. That gives 23 of the
66: mean accuracy is 0.131 higher when resampled, against 0.009 on the other 43. The rule finds
the effect, not the subjects: KIMORE-PR-C (+0.198) and KERAAL-RTK (+0.132) fall below the
threshold and may have it too.

**Protocol from now on.** Report the Multiverse as (a) the original split on all 66 and (b)
30 resamples on the 43 in `multiverse_sound43.txt` (branch `ajb/stc-strider-mcr8`). Do not
average resamples over all 66.

1 to 3 channels minus one channel, STRIDER 1.0 (accuracy, balanced accuracy, log loss):

| Problems and splits | Accuracy | Balanced accuracy | Log loss |
|---|---|---|---|
| 66, original split | +1.02 (p=0.013) | +0.92, 36/22 (p=0.004) | -0.022 (p<0.001) |
| 43, resamples 0-18 | +0.33 (p=0.10) | +0.21, 24/18 (p=0.26) | -0.013 (p=0.010) |
| 23 with overlap, resamples 1-18 | +0.44 (p<0.001) | +0.49, 20/3 (p<0.001) | -0.010 (p<0.001) |

The significant balanced accuracy over all 66 and resamples 0-18 (+0.31, p=0.010) leans on
the 23 overlap problems. Without them only the log loss is significant.

## 1 to 8 channels with STRIDER 1.0 (23 Dec): `stc-strider-mcr8-mv66-r0`, `stc-strider-mcr8-mv43-r1-29`

Branch `ajb/stc-strider-mcr8`, same code as the 1 to 3 run plus the arm
`STC-C3-Lean-S1000-K2000-MCR8`. 66 + 1,247 tasks. The 1 to 3 run is already most of the way
through all 66 x 30, so it is not repeated.

Rule, set before any 1 to 8 result but after seeing 1 to 3 up to resample 18:
- 1 to 3 replaces one channel if it is significantly better on balanced accuracy on the
  original splits, and on the 43 over 30 resamples balanced accuracy is not lower and log loss
  is not worse.
- 1 to 8 replaces 1 to 3 only if balanced accuracy is higher in both (a) and (b), significantly
  in at least one, with log loss no worse in either. Otherwise keep 1 to 3, which is cheaper.

## 1 to 3 channels, all 30 resamples (23 Dec): passes the rule

| Problems and splits | Accuracy | Balanced accuracy | Log loss |
|---|---|---|---|
| 66, original split | +1.02 (p=0.013) | +0.92, 36/22 (p=0.004) | -0.022 (p<0.001) |
| 43, resamples 0-29 | +0.38 (p=0.005) | +0.30, 26/16 (p=0.094) | -0.013 (p=0.005) |

So 1 to 3 replaces one channel, unless 1 to 8 beats it. Checked on goblin from the files.

## Quality measure and shapelets across representations (23 Dec): `stc-strider-select-ucr-r0`

Tony: univariate tests go on Hali, slowly; Iridis is kept for multivariate.

**Where the measure question stood.** The ranking study (split 0, 1,000 shapelets, raw series
only, rotation forest) gave, against Binary F (source class versus rest), balanced accuracy:

| | UCR 129 | Multiverse 42 |
|---|---|---|
| Multiclass F | -1.26 (p<0.001) | -0.06 (p=0.79) |
| Information gain | -0.09 (p=0.50) | +0.09 (p=0.95) |
| Information gain, source case left out | -0.21 (p=0.30) | +0.67 (p=0.39) |
| AUC | -0.24 (p=0.25) | -0.18 (p=0.21) |
| Random order | -0.91 (p=0.022) | -1.96 (p=0.035) |

Multiclass F loses only on problems with more than two classes, where it differs (10 or more
classes: -3.25, p=0.002). Crediting a shapelet to its best class did not help either. All
binary measures tie, and random order is only 1 to 2 points behind, so the choice of measure
has little room. None of these judges a shapelet against the others already kept.

**Study.** Branch `ajb/stc-strider-select`, UCR 142, split 0, Hali, at most 20 tasks at once.
STRIDER 1.0 as control and five arms that change one thing: multiclass F, information gain,
mutual information (up to 10 equal-frequency bins, source class versus rest), random order,
and `-Views` (each shapelet matches 1 to 3 of the raw, difference and Hilbert series at the
same position). Mood's median is mutual information with one split at the median, and for two
groups Kruskal-Wallis ranks as AUC does, so neither is run. 852 tasks. Random order keeps more
shapelets on small problems, because fewer of its choices are duplicates.

**Rule, set before any result.**
- A measure or `-Views` goes to resamples 1 to 29 only if balanced accuracy is higher with
  p<0.05 and log loss is no worse. With five arms, one p just under 0.05 is weak evidence.
- If random order is not significantly worse than Binary F, stop work on measures.
- If it is clearly worse, selection matters, and the test worth doing next is one that takes
  redundancy between shapelets into account.

## Shifts between channels (23 Dec): not built, dropped by Tony 24 Dec

Bostrom's thesis (6.5.2) let each channel find its own best match anywhere (MSTI), hoping to
absorb small lags. It lost to matching all channels at one position. He names lag as an open
problem (chapter 7). Untested: a limited shift, where each partner channel may match up to a
quarter of the shapelet's span either side of the anchor. No shift gives the present
1 to 3 channels, and an unlimited one gives MSTI. Wait for the channel count.

### Shapelet pool results (23 Dec, scored on goblin)

UCR 142, 12 arms, resamples 0 to 4: 8,520 fits, no split mismatches. `Own` equals the stored
STRIDER 1.0 on 710 of 710. Accuracy / balanced accuracy / log loss, UCR 142:

| | all training cases | 10 per class | 5 per class |
|---|---|---|---|
| Half | 87.49 / 85.45 / 0.394 | 80.33 / 79.97 / 0.561 | 75.97 / 75.80 / 0.691 |
| Own | 87.38 / 85.37 / 0.396 | 80.01 / 79.63 / 0.566 | 75.47 / 75.36 / 0.702 |
| Pool | 87.28 / 85.32 / 0.406 | 80.21 / 79.88 / 0.573 | 75.68 / 75.56 / 0.705 |
| Random | 87.15 / 85.18 / 0.406 | 80.04 / 79.68 / 0.574 | 75.75 / 75.54 / 0.704 |

Balanced accuracy by the rule:

| | all cases | 10 per class | 5 per class |
|---|---|---|---|
| Pool - Random | +0.14 (86/47, p=0.008) | +0.20 (76/58, p=0.06) | +0.02 (71/63, p=0.62) |
| Half - Own | +0.08 (75/55, p=0.07) | +0.34 (91/43, p<0.001) | +0.44 (88/47, p<0.001) |
| Random - Own | -0.19 (59/76, p=0.17) | +0.05 (p=0.68) | +0.18 (p=0.53) |

- Transfer is significant only with all the cases, and tiny. It is not there at 5 cases per class,
  where it should help most.
- Half helps small training sets, but this design cannot say that the borrowed shapes are the
  reason: random walks do as well as the pool there, so any extra variety may do it. A
  half own, half random walk arm is missing.
- Shapes from random walks nearly match the problem's own on UCR 112 (-0.04, p=0.94). They are worse
  on the extra 30 (-0.78, p=0.003), and log loss is worse overall (+0.011, p<0.001).
- No change to STRIDER 1.0.

## 1 to 8 channels: fails the rule (24 Dec)

Checked on goblin from the files, no split mismatches. 1 to 8 minus 1 to 3 channels:

| Problems and splits | Accuracy | Balanced accuracy | Log loss | Fit time |
|---|---|---|---|---|
| 66, original split | -0.39 (p=0.50) | -0.66, 20/23 (p=0.25) | +0.005 (p=0.29) | 1.01x |
| 43, resamples 0-20 | -0.04 (p=0.34) | -0.02, 13/19 (p=0.22) | +0.002 (p=0.10) | 1.13x |

The rule needs a gain on both sets. The original splits are complete and lower, so resamples 21 to
29 cannot change the outcome. **1 to 3 channels stays.**

## Quality measures and shapelets across representations: nothing passes (24 Dec)

`stc-strider-select-ucr-r0`, 852 of 852, no failures, no split mismatches. The control equals
the stored STRIDER 1.0 on 142 of 142. UCR 142, split 0, against Binary F:

| | Acc / bal / log loss | Balanced accuracy | Log loss |
|---|---|---|---|
| Binary F (control) | 86.49 / 84.40 / 0.411 | | |
| Mutual information | 86.58 / 84.53 / 0.408 | +0.13, 60/56 (p=0.45) | -0.003 (p=0.039) |
| Information gain | 86.51 / 84.41 / 0.411 | +0.01, 56/57 (p=0.98) | -0.000 (p=0.004) |
| Across representations | 86.47 / 84.38 / 0.412 | -0.02, 62/61 (p=0.83) | +0.001 (p=0.73) |
| Multiclass F | 86.44 / 84.31 / 0.408 | -0.09, 37/43 (p=0.43) | -0.003 (p=0.15) |
| Random order | 86.01 / 83.72 / 0.437 | -0.68, 51/77 (p=0.004) | +0.026 (p<0.001) |

- No arm goes to resamples 1 to 29. Binary F stays.
- Random order is clearly worse, so by the rule selection matters, and the next test is one that
  takes redundancy between shapelets into account. The room is small: ranking is worth 0.7 points.
- Mutual information gains 0.41 with three or more classes (p=0.051) and loses 0.40 with two
  (p=0.10). Seen after the fact, one split: not evidence for a rule.

## Transfer learning dropped, and all dropped ideas in one place (24 Dec, Tony)

`DROPPED.md` lists everything tried and dropped, with results. The half random walk run
(`stride-shapelet-pool-half-random-ucr-r0-4`) is paused on Hali at 440 of 2,130; keep its STOP file.
On split 0 the borrowed half is not significantly better than the random walk half at any size.

**1 to 8 channels, final.** Sound 43, 30 resamples, 1 to 8 minus 1 to 3: accuracy -0.11 (p=0.076),
balanced accuracy -0.19 (9/23, p=0.038), log loss +0.003 (p=0.073). Checked on goblin from all 1,290
pairs, no split mismatches.

## Mixed lengths (24 Dec, Tony's priority)

STRIDER uses 11 points for every shapelet. In the first system, varied lengths beat that by 1.14
balanced accuracy on UCR 129 (66/52, p=0.036; median 0) and 3.16 on 44 Multiverse problems (p=0.058;
about 2 without SpokenArabicDigits, +55). Never tested in STRIDER.

Two arms, branch `ajb/stc-strider-lengths` (`dc7d3678`). Only the length changes, and the dilations
and positions it allows: each draw keeps its case, channels, normalisation and random numbers.

- **LenSet:** 5, 11, 23 or 47 points with equal chance (those that fit the shortest training case).
- **LenLog:** from 3 points to the shortest training case, close to uniform in log length.

| Collection | Problems | Run | Control |
|---|---|---|---|
| UCR, one channel | 142 | Hali, `StriderLengths-UCR-r0` | STRIDER in `StriderSelect-UCR-r0` |
| Multiverse, 1 to 3 channels | 66 | Iridis 6, `StriderLengths-Multiverse66-r0` | `C3LeanS1000K2000MCR3-Multiverse66-r0-29`, split 0 |

The Multiverse control ran before the kernel fix for nearly flat windows.

**Rule, set before any results.** Each collection on its own. An arm passes if balanced accuracy is
better than the control (Wilcoxon p<0.05) and log loss is not significantly worse. An arm that
passes goes to resamples 1 to 29 (UCR 142, or the sound 43), and single lengths of 23 and 47 run
on split 0, to tell mixing from longer shapelets. If neither passes, 11 points stay. Two arms on two
collections is four tests, so a p just under 0.05 is weak. Report time as well.

**Class floor ablation** (Tony): only where the floor adds shapelets, 36 of the UCR 142 and 13 of the
Multiverse 66. Built with the other ablations, below.

## Ablation (24 Dec, for the paper)

Written before any results. Branch `ajb/stc-strider-ablation`, Iridis 6, original split
(resample 0). Each arm is STRIDER with one part removed or replaced; the random draws are
otherwise the same. UCR uses one channel, the Multiverse 1 to 3.

| Part | Arm | Change |
|---|---|---|
| Hilbert transform | NoHilbert | raw and first differences only |
| First differences | NoDiff | raw and Hilbert only |
| Both added series | RawOnly | raw series only |
| Dilation | NoDilation | every shapelet has a gap of 1 |
| Mixed normalisation | AllNorm, NoNorm | all, or none, z-normalised, in place of 80% |
| Two features | MaxOnly, PPVOnly | ranks by and keeps one feature per shapelet |
| Two classifiers | RidgeOnly, ForestOnly | one of the two |
| Class floor of 100 | NoFloor | no floor, only on the 36 UCR and 13 Multiverse problems it changes |
| Binary F ranking | RankRandom | random order (Multiverse only; UCR is in StriderSelect-UCR-r0) |

The number of draws stays at 10,000 with fewer series, so each remaining series gets more
draws: the arms ask whether a series is better than more of the others. MaxOnly and PPVOnly
halve the number of features.

Already covered elsewhere: one against 1 to 3 and 1 to 8 channels, 1,000 against 2,000
shapelets, 200 against 500 trees, scoring on 500, 1,000 or all cases, other ranking measures,
and shapelet lengths (above).

**Controls.** UCR: `StriderKernels-UCR-r0`, the same kernels and environment on Iridis 6. The
Multiverse runs STRIDER again, because its stored files used the old pooling kernels.

**Reading it.** UCR and Multiverse separately, balanced accuracy and log loss, paired
Wilcoxon tests with Holm's correction over the arms of a collection, with fit time and
memory. A part is supported if removing it makes balanced accuracy or log loss significantly
worse. If not, report that it was not shown to help; that alone does not remove it. These are
the problems STRIDER was designed on, so an arm that beats STRIDER is a lead to test on
resamples, not a new version. If mixed lengths are adopted, rerun the ablation on the new
version.

**Size.** 1,420 + 792 + 36 + 13 = 2,261 fits, about 45 core hours.

## Mixed lengths, result (26 Dec): LenSet passes on UCR, not on the Multiverse

Split 0, both runs complete, no failures. Labels match the controls on every problem.

| Collection | Arm | Acc | Bal acc | Log loss | Bal acc against STRIDER | Log loss against STRIDER | Fit h |
|---|---|---|---|---|---|---|---|
| UCR 142 | STRIDER | 86.49 | 84.40 | 0.411 | | | 0.62 |
| | LenSet | 86.72 | 84.60 | 0.408 | +0.20, 68/46, p=0.047 | lower on 90, p<0.001 | 0.69 |
| | LenLog | 86.35 | 84.24 | 0.414 | -0.16, 62/61, p=0.61 | p=0.87 | 3.42 |
| | Majority | | 28.82 | 1.551 | | | |
| Multiverse 66 | STRIDER | 78.90 | 75.63 | 0.527 | | | 2.98 |
| | LenSet | 79.30 | 76.04 | 0.523 | +0.41, 30/28, p=0.32 | p=0.20 | 3.25 |
| | LenLog | 78.61 | 75.32 | 0.529 | -0.32, 30/28, p=0.76 | p=0.54 | 12.35 |
| | Majority | | 30.18 | 1.436 | | | |

- By the rule LenSet passes on UCR only, and only just: p=0.047 with four tests planned. The log
  loss result is stronger. UCR 112 alone: +0.18, p=0.14; extra 30: +0.28, p=0.17.
- LenLog is out: no gain on either collection and 4 to 6 times the total fit time.
- Next by the rule (needs Tony's go): LenSet on UCR resamples 1 to 29, and single lengths of 23
  and 47 on split 0.

## Mixed lengths over 30 resamples (26 Dec): better log loss, level on balanced accuracy

LenSet against STRIDER with 11 points, UCR resamples 0 to 29 without Crop 11 (`StriderLenSet-UCR-r1-29`
and split 0 of `StriderLengths-UCR-r0`; 4,260 fits, labels all match). Majority balanced accuracy and
log loss: 29.48 and 1.529 on UCR 112, 26.36 and 1.633 on the extra 30, 28.82 and 1.551 on all 142.

| Problems | Arm | Acc | Bal acc | Log loss | LenSet minus STRIDER, bal acc | Log loss | Fit h | Max GB |
|---|---|---|---|---|---|---|---|---|
| UCR 112 | STRIDER | 88.76 | 87.08 | 0.359 | | | 0.31 | 0.61 |
| | LenSet | 88.83 | 87.15 | 0.354 | +0.07, 54/53, p=0.39 | lower on 67, p<0.001 | 0.40 | 0.61 |
| Extra 30 | STRIDER | 83.04 | 80.09 | 0.512 | | | 0.14 | 0.21 |
| | LenSet | 83.20 | 80.19 | 0.504 | +0.10, 20/10, p=0.23 | lower on 25, p<0.001 | 0.22 | 0.21 |
| UCR 142 | STRIDER | 87.55 | 85.60 | 0.391 | | | 0.45 | 0.61 |
| | LenSet | 87.64 | 85.68 | 0.386 | +0.07, 74/63, p=0.12 | lower on 92, p<0.001 | 0.61 | 0.61 |
| | MR-Hydra | 87.14 | 84.95 | 4.442 | +0.73, 78/57, p=0.005 | lower on 133, p<0.001 | 0.79 | 10.59 |
| | HC2 | 87.92 | 86.01 | 0.399 | -0.33, 54/84, p=0.019 | lower on 86, p<0.001 | 57.0 | 7.64 |

- The split 0 gain in balanced accuracy (p=0.047) did not hold: p=0.16 on resamples 1 to 29 alone. The
  log loss gain did (p<0.001).
- A fit takes 1.25 times as long at the median. Memory is the same.
- **Adopted (Tony, 26 Dec), for flexibility:** the lengths no longer rest on one fixed choice. STRIDER now
  means lengths 5, 11, 23 and 47, with 1 to 3 channels on multivariate problems. Results named without
  `-LenSet` are the 11-point version.
- Why these four: 11 was the fixed length, and each is about double the one before. Not tuned. Of the
  kept shapelets 19.5, 23.8, 27.4 and 29.3% have 5, 11, 23 and 47 points on UCR (137 problems where all
  fit), and 21.3, 24.2, 25.8 and 28.7% on the Multiverse (55), from equal draws. Three lengths (11, 23,
  47) were considered and not tested: Tony keeps the four (26 Dec). Do not search over sets.
- Follows from this, none submitted: rebuild HC2.1 on UCR from the new files; rerun the ablation; LenSet
  on resamples 1 to 29 of the sound 43 Multiverse problems and on the EEG core 90; test it in the regressor,
  which still uses 11 points. The default in the code changes when orc's GPU fixes are merged, as that
  branch already holds the lengths code.

## Ablation, result (26 Dec)

2,261 fits, no failures. Balanced accuracy and log loss are changes from STRIDER; p after Holm's
correction within the collection.

| Removed or replaced | UCR 142 bal acc | UCR log loss | Multiverse 66 bal acc | Multiverse log loss |
|---|---|---|---|---|
| Dilation | -4.17, p<0.001 | +0.098, p<0.001 | -2.73, p=0.010 | +0.055, p<0.001 |
| No z-normalisation at all | -2.35, p<0.001 | +0.049, p<0.001 | -3.07, p=0.012 | +0.046, p=0.049 |
| Everything z-normalised | -1.68, p<0.001 | +0.043, p<0.001 | -2.01, p=0.020 | +0.071, p<0.001 |
| Ridge (forest only) | -1.64, p<0.001 | +0.105, p<0.001 | -2.23, p=0.001 | +0.055, p=0.003 |
| Forest (ridge only) | -0.22, p=0.15 | +0.090, p=0.002 | -0.45, p=0.21 | +0.587, p=0.001 |
| PPV (MAX only) | -1.15, p<0.001 | +0.029, p<0.001 | -0.99, p=0.029 | +0.018, p<0.001 |
| MAX (PPV only) | -0.57, p=0.005 | +0.022, p<0.001 | -2.55, p=0.014 | +0.035, p<0.001 |
| Binary F (random order) | -0.68, p=0.004 * | +0.026, p<0.001 * | -1.60, p=0.006 | +0.033, p<0.001 |
| Hilbert and differences | -0.49, p<0.001 | +0.015, p<0.001 | -0.48, p=0.63 | +0.018, p=0.079 |
| Hilbert | -0.32, p=0.25 | +0.007, p=0.008 | -0.40, p=0.58 | +0.009, p=0.058 |
| First differences | -0.07, p=0.25 | +0.006, p=0.001 | -0.04, p=0.63 | +0.008, p=0.55 |
| Floor of 100 (36 and 13 problems) | -0.78, p=0.25 | +0.031, p=0.008 | -0.63, p=0.63 | +0.008, p=0.38 |

\* From `StriderSelect-UCR-r0`, against its own control, not Holm corrected.

- On UCR every part is supported on at least one measure. Hilbert, differences and the floor are
  supported by log loss only.
- On the Multiverse the added series and the floor are not shown to help. All the rest are.
- No arm beats STRIDER on either mean.
- The forest is about half the fit time on UCR and most of it on the Multiverse, and helps mainly
  through log loss.

## Regression rankings on TSER, result (26 Dec): `strider-tser-rank-r0`

58 problems, original split, 232 fits, no failures. RMSE and MAE are divided by those of predicting
the training mean, then averaged geometrically. Differences and tests are on relative error.

| Ranking | RMSE | MAE | Median R2 | RMSE against STRIDER | MAE against STRIDER | Fit h |
|---|---|---|---|---|---|---|
| Variance split | 0.574 | 0.525 | 0.533 | lower on 33, p=0.023 | lower on 34, p=0.068 | 2.7 |
| Spearman | 0.573 | 0.527 | 0.535 | lower on 33, p=0.073 | 29/29, p=0.25 | 2.5 |
| Squared correlation (STRIDER) | 0.578 | 0.530 | 0.526 | | | 3.0 |
| Random order | 0.604 | 0.562 | 0.495 | higher on 32, p=0.060 | higher on 38, p=0.003 | 3.0 |
| Predict the mean | 1 | 1 | -0.004 | p<0.001 | p<0.001 | 0 |

- **Both parts of the rule apply.** The variance split passes (p=0.023, three tests), so it goes to
  resamples 1 to 29. Random order is not significantly worse than squared correlation on RMSE,
  so no more rankings are to be tried. Random order is worse than the variance split (RMSE p=0.001).
- Against stored split 0 results STRIDER has lower RMSE than MultiROCKET-Hydra (31 of 45,
  p=0.005), RDST (29 of 45, p=0.007), MultiROCKET (29 of 42, p=0.011) and PULSAR (38 of 58,
  p=0.021). No difference from QUANT, DrCIF or rotation forest. QUANT has lower MAE (p=0.034).
- STRIDER is worse than predicting the mean on 10 problems, most of all SodiumConcentration (2.67 times).

### Against published TSER results (26 Dec)

aeon serves the results of Guijo-Rubio et al. (DMKD 2024): 19 regressors, 63 problems, 30 resamples
(`get_estimator_results(..., task="regression")`). They cover all our 58. Our stored DrCIF and
ROCKET agree with them (median RMSE ratio 1.008 and 1.000), so the data and split match.

Original split, 58 problems, RMSE. Wins are for STRIDER; p after Holm's correction over the 19.

| Published | STRIDER wins | Mean RMSE ratio | p |
|---|---|---|---|
| FreshPRINCE | 29/58 | 0.975 | 1.0 |
| DrCIF | 30/58 | 0.967 | 1.0 |
| Rotation forest | 30/58 | 0.901 | 0.81 |
| InceptionTime (ensemble) | 36/58 | 0.884 | 0.16 |
| Random forest | 38/58 | 0.835 | 0.003 |
| XGBoost | 42/58 | 0.793 | <0.001 |
| ROCKET | 45/58 | 0.724 | <0.001 |

The other 12 are all worse than STRIDER, p<0.005. Mean ranks on RMSE among 21: STRIDER with
the variance split 5.90, FreshPRINCE 5.91, DrCIF 6.10, STRIDER 6.38, rotation forest 7.24. On MAE
FreshPRINCE (6.12) and DrCIF (6.38) lead, STRIDER 7.22. One split only.

## Running (26 Dec)

- DONE 27 Dec, result in `REGRESSION.md`: `strider-tser-lengths-r0` on Hali (Tony, approved): four lengths, variance split ranking, and both, for
  regression on top of clipping. TSER 58, original split, 174 fits, forest and ridge also saved
  separately. Branch `ajb/stride-regression-lengths`; the rule is in `REGRESSION.md`.
- `stc-strider-lenset-mv43-r1-29` on Iridis 6 (Tony, approved, run by orc): the four-length STRIDER on the 43
  sound Multiverse problems, resamples 1 to 29, 1,247 fits. Branch `ajb/stc-strider-lengths`.
- MONSTER on Iridis X (Tony, approved, run by orc): 28 datasets, 5 folds, `7065f681`.
- `strider-tser-r1-29` on Hali (Tony, approved 27 Dec): the adopted regressor, TSER 58, resamples 1 to 29.
- MR-Hydra on MONSTER: not needed (Tony, 27 Dec). Compare only with the seven methods in the MONSTER paper, which orc is rerunning.
- Forecasting DROPPED (Tony, 27 Dec), see `DROPPED.md`. Before that:
- `STRIDERRegressor` merged into this branch. Tony will run the forecasting study on hydra:
  `HYDRA_FORECASTING.md`.

## Weighting the head's average by train accuracy (26 Dec 2026)

STRIDER averages the forest and the ridge equally. CAWPE weights each by its train accuracy to the
power 4 (out-of-bag for the forest, leave-one-out for the ridge). Scored from the saved files of STC-C3
(11 points, raw and Hilbert, one channel), 30 resamples: `STC-C3-PreVal` is the ridge, and the forest is
twice the average minus the ridge. Nothing was refitted.

| Accuracy / balanced accuracy / log loss | UCR (126 problems) | Multiverse, sound problems (34) |
|---|---|---|
| Forest alone | 85.56 / 83.01 / 0.481 | 78.27 / 74.09 / 0.589 |
| Ridge alone | 85.98 / 84.26 / 0.513 | 78.78 / 76.71 / 1.090 |
| Average | 86.62 / 84.63 / 0.405 | 79.54 / 76.48 / 0.530 |
| CAWPE | 86.59 / 84.65 / 0.405 | 79.48 / 76.56 / 0.563 |

CAWPE against the average: UCR balanced accuracy +0.02 (p=0.97), Multiverse +0.08 (p=0.93). On UCR its
log loss is lower on 87 of 126 problems (p<0.001) but the mean is the same; on the Multiverse the mean
is 0.034 higher (p=0.74). The ridge's train accuracy is the more optimistic, so it gets the larger
weight. The plain average stays. It also needs no train estimate, which about doubles the forest's fit.
Not tested for regression.

## Regression: extreme targets (26 Dec 2026)

Hali `strider-tser-target-r0`, 116/116, commit `e5c83bc0` on `ajb/stride-regression-target`, now merged. Tony made Clip the default.
TSER, 58 problems, original split. The rule was set before any result: RMSE lower than STRIDER with
p < 0.05 and MAE no worse. Errors are relative to predicting the training mean; averages are geometric.

| | RMSE | MAE | worse than the mean on | fit (h) | memory (GB) |
|---|---|---|---|---|---|
| Training mean | 1 | 1 | - | - | - |
| STRIDER | 0.578 | 0.530 | 10 | 3.0 | 4.8 |
| STRIDER-Clip | 0.575 | 0.518 | 10 | 2.2 | 4.9 |
| STRIDER-YeoJohnson | 0.597 | 0.483 | 10 | 1.9 | 4.9 |

- **Clip passes.** RMSE better on 27 and worse on 8 (p = 0.0001), MAE 28/7. Only the ridge is limited,
  before averaging, so it is not the same as clipping the final prediction.
- **Yeo-Johnson fails.** RMSE worse on 37 of 58 (p = 0.014) and worse than Clip on 38 (p = 0.005); MAE
  better than STRIDER on 36 (p = 0.006) and than Clip on 35 (p = 0.014).
- Skew beyond 2 (20 problems): Clip passes (RMSE 14/2, p = 0.003). Yeo-Johnson: RMSE 7/13 (p = 0.20), MAE
  16/4 (p = 0.004). It rescues SodiumConcentration (2.59 to 0.55), ChilledWaterPredictor and
  BoronConcentration, but FloodModeling2 goes from 0.28 to 0.83.
- Other 38: Clip RMSE 13/6 (p = 0.036); Yeo-Johnson RMSE 14/24 (p = 0.034, worse).
- Average rank among the 19 published regressors plus one arm. RMSE: FreshPRINCE 5.38, Clip 5.50, DrCIF 5.55.
  MAE: Yeo-Johnson 4.43, FreshPRINCE 5.90, DrCIF 6.05.
- MR-Hydra, 36 problems with stored results: RMSE 0.706 against 0.612 for Clip, which wins 27 of 36
  (p = 0.0004); 1.03 h and 22 GB against 0.48 h and 1.1 GB.

## Next stage, not for the paper: LITE in HC2.1 (29 Dec, Tony)

LITETime (LITEMV on the Multiverse) added to HC2.1 from stored test files, original splits (`analysis/hc21_lite.py`). The
script reproduces the published HC2.1 to 1e-11. LITE has no train files (4 of 142 on UCR), so the main test, fixed beforehand,
gives it the mean weight of the other four. MR-Hydra added the same way is a control. Brackets: better/worse than HC2.1, Wilcoxon p.

| Balanced accuracy | UCR 142 | Multiverse 65 |
|---|---|---|
| HC2.1 | 85.36 | 77.66 |
| + LITE, mean weight | 85.86 (70/34, p<0.001) | 77.72 (30/25, p=0.79) |
| + LITE, half weight | 85.72 (67/27, p<0.001) | 78.25 (33/14, p=0.003) |
| + LITE, weight from its test accuracy (not a fair result) | 85.94 (71/29) | 78.38 (36/13) |
| LITE in place of Arsenal | 85.88 (78/39, p<0.001) | 77.47 (34/25, p=0.86) |
| + MR-Hydra, mean weight | 85.17 (66/48, p=0.71) | 77.63 (22/29, p=0.35; 62 problems) |
| LITE alone | 81.49 | 70.73 |

- Log loss with LITE at the mean weight: UCR 0.402 to 0.390 (p<0.001), Multiverse 0.527 to 0.519 (p=0.016).
- UCR 112 +0.59 (p<0.001); the extra 30 +0.18 (15/10, p=0.46).
- LITE is weak alone, so the gain is from diversity. On the Multiverse the weight matters, so it needs train files.
- Cost of LITE: 83 GPU hours on UCR 142 and 346 on the Multiverse 66, one split. 10-fold CV train files were put at about 750
  GPU hours for UCR. Cheaper idea, untested: train the five networks on five folds, each leaving one out, so the train estimate is free.

**Correction, later on 29 Dec (Tony asked whether train files existed): they do, for 95 of the UCR 112.** They are in
`C:/ResultsWorkingArea/HC3/LiteTime` on goblin (Jan 2024, cross-validated train files, 2,848 over 30 resamples). Missing:
HandOutlines and the 16 from ToeSegmentation1 to Yoga. Splits and labels match ours on all 95; mean train accuracy 85.4,
test 84.8. None for the Multiverse. LITE now has its own weight (train accuracy ** 4), `analysis/hc21_lite_own_weight.py`,
which reproduces the published HC2.1 on every split used. Test predictions are from the same 2024 run.

| Balanced accuracy, 95 UCR problems | Original split | Mean of resamples 0 to 9 (FordB 8) |
|---|---|---|
| HC2.1 | 85.56 | 87.37 |
| + LITE, own weight | 86.08 (51/19, p<0.001) | 87.90 (64/23, p<0.001) |
| LITE in place of Arsenal, own weight | 86.29 (51/20, p<0.001) | 88.17 (68/20, p<0.001) |
| + MR-Hydra, own weight | 85.62 (48/29, p=0.24) | not available (files for resamples 0 to 2 only) |
| LITE alone | 82.85 | 84.87 |
| Majority | 28.89 | 28.89 |

- Accuracy over 10 resamples: 88.97 to 89.37 added, 89.47 in place of Arsenal. Log loss 0.358 to 0.341 added, 0.356 in place.
- In place of Arsenal v added, 10 resamples: +0.28 balanced accuracy (57/28, p<0.001), but worse log loss.
- The 10-fold CV run on Iridis X (`universe-ucr-litetime-train0`, 12 Dec, 142 problems, resample 0) was copied to D: two hours
  after it started, with 4 train files. orc asked to look for the rest.
