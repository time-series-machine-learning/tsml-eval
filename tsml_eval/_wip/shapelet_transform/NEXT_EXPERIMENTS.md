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

## Study B: guided sampling (specified, not implemented)

Steps 2 to 4 of `BANDIT_SAMPLING.md`, re-based on STC-C3. That file was written for the
earlier Binary F transform (1,000-shapelet budget, no class floor); its step 1 (uniform
vs round-robin case choice) is the only one ever run, and only at that stage. Start after
Study A: if more draws do not help, guided search has less to gain.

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

## Later

- Multi-channel shapelets across views of one channel (raw, Hilbert, first differences):
  Tony, "not yet".
- Channel partners chosen by correlation or quality instead of at random, if Study A
  shows any multi-channel gain.
- EEG (Neuroverse) on Iridis once the design is settled.
