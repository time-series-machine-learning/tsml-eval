# STC handover for Codex on Iridis

Prepared 19 Dec 2026 by Claude (Tony's desktop). Tony will also run STC work on Iridis
from another machine, with Codex. Claude keeps running Hali from the desktop. If this
machine cannot reach Iridis or hydra yet, start with `CODEX_IRIDIS_SETUP.md`. Then read this,
then `STRIDE.md`, `MULTICHANNEL.md` and `BANDIT_SAMPLING.md`. `STC_HANDOVER.md` (17 Dec)
is the earlier Codex to Claude handover and still holds useful history.
`UNIVERSE_HANDOVER.md` at the repository root explains the Slurm runner and the clusters.

## Goal and current system

Paper goal (Tony): a shapelet transform classifier as good as the best on univariate
problems and better on multivariate, possibly also regression. No more UCR tuning.

The reference system is **STRIDE 0.1, checkpoint C3-STRIDE-0.1** (`STC-C3` in code): the
C1 transform (Binary F shapelets with MAX and PPV features, Hilbert envelope channels,
class floor of 100) with a straight vote of SimpleRotationForest and the prevalidated
ridge. **HC2.1** is HIVE-COTE 2 with STRIDE in place of STC. Definitions and interim
results are in `STRIDE.md`.

Interim results (balanced accuracy, paired on the same problems and resamples):

| | STRIDE | RDST | MR-Hydra | HC2 |
|---|---|---|---|---|
| UCR, split 0, 126 problems | 83.54 | 82.14 (p=0.008) | 83.42 | 84.27 (p=0.001) |
| Multiverse, 42 problems, about 8 resamples | 79.14 | 76.96 (p=0.14) | 78.39 | level with prior-corrected HC2 |

- HC2.1 beats HC2 rebuilt from the same components by +0.59 on both collections at
  split 0 (UCR p=0.014, Multiverse p=0.039), with better log loss.
- First differences in place of, or as well as, Hilbert: no significant change. Keep C1.
- Shapeleter (aeon, UCR split 0): 0.46 below STRIDE (n.s.), near-hard probabilities,
  4 times STRIDE's fit time. No overall trend with problem size.
- STRIDE fits about 11 times slower than RDST on UCR and 4 times on Multiverse, but uses a
  fifth of RDST's memory.

## Who runs what

**Hali belongs to Claude on the desktop.** Do not log in to Hali, edit its worktrees, or run
any `hali_*.toml` command. State at 19 Dec 14:30 UTC:

| Hali run | Progress |
|---|---|
| STRIDE (STC-C3) Multiverse, 30 resamples | 33% |
| STRIDE (STC-C3) UCR, 30 resamples | 14% |
| C3 Diff UCR and Multiverse, split 0 | complete |
| Multi-channel STC-C3-MC3 and -MC3-Half, Multiverse split 0 | complete, not yet analysed |
| RotF heads (C2, SimpleRotF, SimpleRotF-Class) UCR, 30 resamples | 96% |
| Shapeleter UCR, 30 resamples | stopped 19 Dec: moves to Iridis (below) |

**Iridis is for new work that Tony assigns.** Do not duplicate a Hali run. Give every
Iridis experiment its own name and results folder, and tell Tony what ran where so the
results can be merged for analysis.

## Plan (Tony, 19 Dec)

1. Wait for the full STRIDE run before freezing numbers.
2. Multi-channel shapelets first:
   - analyse STC-C3-MC3 against STC-C3 at Multiverse split 0;
   - then a **random number of channels** per shapelet. The code already stores a
     variable channel set per shapelet (`shapelet_channels_`, CSR arrays
     `_transform_set_bounds` and `_transform_set_channels`); the change is to draw a
     width per candidate in `_draw_channel_sets` (`_batch_shapelet_transform.py`)
     instead of the fixed `shapelet_channels`;
   - later, channel sets that mix representations (raw, Hilbert, differences).
3. Then sampling strategy. Steps 2 to 4 of `BANDIT_SAMPLING.md` (coverage masks, learned
   suppression by channel and location, both combined at smaller budgets) were never run.
   A cheap first test: STRIDE with more draws (20,000 or 50,000) on the large problems
   where Shapeleter wins (UWaveGestureLibrary X/Y/Z, EOGHorizontalSignal, ShapesAll).
4. Outstanding controls: RDST's transform with the STRIDE head (is the gain the shapelets
   or the head?), HC2.1 over more resamples.
5. **Shapeleter UCR moves to Iridis** (Tony, 19 Dec). It is the first Iridis job: see
   "Running Shapeleter on Iridis" below.
6. EEG (Neuroverse) on Iridis, but only after the design is finished.
7. The deep shapelet ports (`tsml_eval/_wip/deep_shapelets`) must not run on Hali; where
   they run is undecided, so ask Tony.

## Running STC studies on Iridis

**Check the cluster first.** `UNIVERSE_HANDOVER.md` records Iridis 6 and Iridis X as shut
down on 14 Dec 09:00 (a 365-day Slurm reservation). Tony says Iridis is usable again:
confirm the login nodes, partitions and per-user limits before planning runs.

**Runner.** Experiments use `tsml_slurm.py` from branch `ajb/slurm-runner`
(`_tsml_research_resources/slurm/`, cluster profiles in `clusters/iridis6.toml` and
`clusters/iridisx.toml`). The STC adapter `hali.py` adds the paired `stc-comparison`
task (entry module `compare.py`) and the result-file rules. Despite the name it is not
Hali-specific, with two exceptions:

- it loads the runner from `FIRE` = `~/Code/tsml-eval-fire/_tsml_research_resources/slurm`
  (a worktree of `ajb/fire` on Hali). On Iridis either create that worktree or change
  `FIRE`;
- `paired_module` accepts only known experiment names. A new study adds its names there,
  as commit `fbabfa08` did for `stc-c3-mc-mv-r0`.

The `hali_*.toml` configs carry Hali paths and `cluster = "hali"`. Write `iridisx_*.toml`
copies with the Iridis cluster profile, data and results paths. Commands: `check`, inspect
the printed job script, then `start`. On Hali, `check` reports "estimator(s) could not be
constructed" for every STC arm because they run through `compare.py`. That is expected.

**Environment.** STRIDE's results used:
- Python 3.12, numpy 2.3.5, numba 0.63.1, scikit-learn 1.9.1;
- aeon `276368489` first on `PYTHONPATH` (worktree `~/Code/aeon-head`);
- `PYTHONNOUSERSITE=1` and `NUMBA_NUM_THREADS=1`, one CPU per task;
- tsml-eval from a pinned worktree (`pin_commit = true`).

The Iridis `tsml-eval` environment had scikit-learn **1.8.0** on 15 Nov. Before any study,
reproduce one Hali result bit for bit, for example:

```
python -m tsml_eval._wip.shapelet_transform.compare <UCR dir> <tmp dir> STC-C3 Coffee 0 -tr
```

Compare the predictions with Hali's `C3-UCR-r0-29/ShapeletBased/STC-C3/Predictions/Coffee`
files (Tony has a copy under `D:/Results/STC` on the desktop). If they differ, run every arm
of a comparison on the same cluster and never mix Iridis and Hali results in one test.

**Data.** Hali uses `~/Data/UCR` (142 problems; `_eq` and `_nmv` versions in their own
folders, for example `PLAID_eq/PLAID_eq_TRAIN.ts`) and `~/Data/STC-Multiverse48`. The
study lists are `hilbert_ucr.txt` (126 UCR) and `hilbert_mv.txt` (42 Multiverse) in this
package. The UCR data on Iridis was md5-identical to Hali's on 12 Dec. Check the
Multiverse copy.

**Practices that have bitten before.**

- One pinned worktree per study from a verified commit, and a fresh results folder. Never
  switch the main `~/Code/tsml-eval` checkout on any cluster.
- `status` is not read-only: it reconciles state with the local `squeue`. Run every runner
  command only on the cluster that owns the config. From the wrong cluster it marks running
  tasks Killed and causes duplicates.
- Iridis limits: 4 nodes per user, and a scratch file quota of 512,000 files (soft). Check
  `myquota`: past the grace period every new file fails with Errno 122.
- Never put CPU work on GPU partitions.
- On Iridis X the supervisor runs as a detached login-node loop. After editing a TOML, kill
  the loop and `start` again.
- Downloads on a cluster (pip, conda, curl) need Tony's permission. `git pull` of Tony's own
  repositories and of `~/Code/aeon` is fine. Never push from a cluster.
- Leave EEG, Universe and other people's jobs alone.

## Running Shapeleter on Iridis

Shapeleter (aeon's `ShapeleterClassifier`, PR #3890, merged after aeon 1.7.0) is the
first Iridis job: the 142 UCR problems, 30 resamples, test files only (it has no
internal train estimate). It is a standard tsml-eval classification task, so it runs
with `tsml_slurm.py` directly and does not need the STC adapter `hali.py`. The config
is `iridisx_shapeleter_ucr.toml` in this folder: a CPU farm on the Iridis X amd
partition.

1. **Code.** Two worktrees, leaving `~/Code/tsml-eval` and `~/Code/aeon` on their
   current branches (the commands are in the config's header):
   - `~/Code/tsml-eval-shapeleter` on `ajb/stc` (`Shapeleter` is registered in
     `tsml_eval/experiments/_get_classifier.py`);
   - `~/Code/aeon-shapeleter` detached at `53e2da1dc`, so other runs keep their aeon.
     The job setup checks this commit and that the checkout is clean.
   Fetching Tony's own repositories is fine. If `ajb/stc` is already checked out in
   another worktree, create a new local branch and set `branch` to match.
2. **Environment.** Check that the import works in `tsml-eval`:
   ```bash
   PYTHONPATH=~/Code/aeon-shapeleter:~/Code/tsml-eval-shapeleter ~/.conda/envs/tsml-eval/bin/python -c "from aeon.classification.shapelet_based import ShapeleterClassifier"
   ```
   If a dependency is missing, ask Tony before installing anything.
3. **Smoke test.** Run one small problem on the login node (Coffee takes about 35 s):
   ```bash
   cd ~/Code/tsml-eval-shapeleter
   PYTHONNOUSERSITE=1 NUMBA_NUM_THREADS=1 PYTHONPATH=~/Code/aeon-shapeleter:$PWD ~/.conda/envs/tsml-eval/bin/python tsml_eval/experiments/classification_experiments.py ~/Data/UCR /tmp/shapeleter-smoke Shapeleter ItalyPowerDemand 0
   ```
   Hali's resample 0 accuracies:

   | Problem | Accuracy |
   |---|---|
   | Coffee | 1.0 |
   | GunPoint | 1.0 |
   | ItalyPowerDemand | 0.9659863945578231 |
   | ECG200 | 0.91 |
   | BeetleFly | 0.95 |

   Matching values mean the environments agree. If they differ, tell Tony: then Iridis
   and Hali Shapeleter results should not be mixed.
4. **Hali's results.** Hali finished 245 of the 4,260 tasks: split 0 for 139 problems
   and part of resample 1. Tony has them on his desktop (`D:/Results/Shapeleter/UCR`).
   Ask him whether to copy them into `~/Results/Shapeleter/UCR` on Iridis before
   `start` (the runner then skips them), which is sensible only if step 3 matched, or to
   rerun everything on Iridis.
5. **Launch.** Run `check`, read the printed job script (amd partition, farm mode, memory
   tiers, the aeon setup lines), then `start`. On Iridis X the supervisor is a detached
   login-node loop. After editing the TOML, kill the loop and `start` again. Run
   `status` only on Iridis X.
6. **Expected cost.** Times from Hali at split 0 on the 126 problems shared with STRIDE:
   - fit totals 6.9 CPU-hours, median 111 s, slowest 2,608 s;
   - fit memory up to 5 GB;
   - the largest problems are slower still: Crop ran for over 1.5 hours on Hali.

   Expect a few hundred CPU-hours for all 30 resamples.
7. **Record it** in `codex-notes.md` on the shared disk: experiment name, both commits,
   results folder and progress.

## Access from this machine

Setting up SSH to Iridis and hydra, and mapping the desktop's shared D drive, is a separate
walkthrough: `CODEX_IRIDIS_SETUP.md` (with `ssh_setup.sh`). This machine runs experiments
on Iridis. It can reach hydra, but nothing runs there until Tony says what hydra is for.
Hali stays with the desktop. Messages between the two machines go through a shared folder
(see the end of that file).

## Analysis

`analysis/` holds the desktop scripts behind the numbers above:
- `ready_report.py` (C3 Diff, STRIDE interim, RotF heads, Shapeleter);
- `hc21.py` (builds and compares HC2.1, using `hivecote_from_results.py` from branch
  `ajb/hc2`);
- `cost.py` (time and memory);
- `refs168.csv` (the 126 UCR and 42 Multiverse problems).

They read the desktop layout (`D:/Results/STC` pulled from Hali, references in
`D:/Results/Universe/UCR` and `D:/Results/Multiverse`), so adjust paths elsewhere.

Reporting conventions Tony expects:
- report UCR (univariate) and Multiverse (multivariate) separately;
- include a Majority row (balanced accuracy 1/k, log loss log k);
- give balanced accuracy and log loss as well as accuracy;
- use paired Wilcoxon tests on the same problems and resamples, with better/worse counts;
- the stored Multiverse HC2 predates aeon 1.7's prior correction, so compare against the
  corrected HC2 (beta 0.5);
- say "collections"; keep reports concise, with a tl;dr only at the top of long analyses.

## Writing and commit rules

- No em dashes anywhere (chat, docs, docstrings, comments, commit messages).
- No AI attribution trailers or session links in commit messages.
- AGENTS.md: pull request descriptions carry the AI-assistance disclosure.
- Tony does not want heavy compute on his desktop. Ask him what the Codex machine may run.
