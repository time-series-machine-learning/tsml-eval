# Next experiments after STRIDE 0.1

19 Dec 2026, Claude. Tony's order: multiple channels first, then the sampling strategy.
Hali is full with the C3-STRIDE-0.1 runs, so these run on Iridis 6, launched from orc
(Tony's other machine; Antigravity, formerly Codex). Analysis is on goblin (the desktop).
Each study changes one thing in STC-C3 and is screened at split 0 on all 126 UCR and 42
Multiverse problems before any resamples.

## Study A: more draws and random channel counts (ready, queue overnight)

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

### Launch on Iridis 6 (Codex)

1. **Environment.** Use the environment that matches Hali (scikit-learn 1.9.1, package
   list `D:\STC-sync\hali-tsml-eval-freeze.txt`); set `env_name` in both configs to it.
   aeon must be `~/Code/aeon-head` at `276368489`; the job setup asserts it.
2. **Code.** A new worktree on a local branch named in the configs:
   ```bash
   git -C ~/Code/tsml-eval fetch origin ajb/stc
   git -C ~/Code/tsml-eval worktree add -b stc-next ~/Code/tsml-eval-stc-next origin/ajb/stc
   ```
3. **Data.** The configs read `~/Data/UCR` and `~/Data/STC-Multiverse42`. Verify both
   against `D:\STC-sync\stc-data-md5.txt` (md5 of the exact files STRIDE used on Hali;
   paths `UCR/<problem>/...` and `Multiverse/<problem>/...`). The 42 Multiverse problems
   on the desktop (`Z:\Data\Multiverse`) match Hali's, so copy those 42 folders to
   `~/Data/STC-Multiverse42` if Iridis has no verified copy. Desktop UCR matches for the
   108 problems it has; 18 are missing there, so use Iridis's UCR if its md5 match.
4. **Runner.** `hali.py` is the STC adapter, not Hali-specific. Point it at a runner
   checkout and run from the worktree:
   ```bash
   export TSML_SLURM_DIR=<runner checkout>/_tsml_research_resources/slurm
   cd ~/Code/tsml-eval-stc-next/tsml_eval/_wip/shapelet_transform
   python hali.py check iridis6_c3_next_mv.toml     # read the job script
   python hali.py start iridis6_c3_next_mv.toml
   ```
   Same for `iridis6_c3_next_ucr.toml`. `check` reports "estimator(s) could not be
   constructed" for STC arms: expected, they run through `compare.py`. The farm uses the
   batch partition; Shapeleter holds three of the four node jobs a user may run, so these
   may queue behind it.
5. **Record** the launch in `D:\STC-sync\tasks.md` and `codex-notes.md`. In the morning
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
