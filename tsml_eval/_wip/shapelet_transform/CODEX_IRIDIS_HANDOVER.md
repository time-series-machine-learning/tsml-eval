# STC handover for Codex on Iridis

Prepared 19 Dec 2026 by Claude (Tony's desktop). Tony will also run STC work on Iridis
from another machine, with Codex. Claude keeps running Hali from the desktop. Read this,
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
5. **Shapeleter on Iridis (Tony, 19 Dec).** The Hali run (`hali_shapeleter_ucr.toml`,
   142 UCR problems, 30 resamples, no train files) was stopped with 245 of 4,260 results:
   split 0 for 139 problems plus some of resample 1, in Hali's
   `~/Results/Shapeleter/UCR` (copy on the desktop in `D:/Results/Shapeleter/UCR`). It
   runs aeon `53e2da1dc` (origin/main with Shapeleter merged, PR #3890) from its own
   checkout `~/Code/aeon-shapeleter`, so the STC runs keep aeon `276368489`. On Iridis,
   ask Tony whether to copy the Hali results in (the runner then skips them) or rerun
   everything there. Fit times from the two clusters are not comparable, so time
   comparisons with STRIDE use split 0 from Hali.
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

## Direct access to Iridis

What the notes say:

- `_tsml_research_resources/soton/iridis/iridis_python.md`:
  - you must be on the Southampton network or the VPN;
  - the group uses PuTTY for SSH and WinSCP for files;
  - the address is `iridis6.soton.ac.uk`;
  - the HPC Community wiki and the "HPC Community" Teams group are the help channels.
- `UNIVERSE_HANDOVER.md` section 3 gives the login hosts:
  - Iridis 6: `ajb2u23@login6001.iridis.soton.ac.uk` (also `login6002`, `login6003`, or
    `iridis6.soton.ac.uk`);
  - Iridis X: `ajb2u23@loginx003.iridis.soton.ac.uk`.
  Iridis 6 and Iridis X share one home directory.
- Always give the user name `ajb2u23` explicitly, or set it in `~/.ssh/config`. A bare host
  sends the local Windows user name and hangs at a password prompt.

What is not written down anywhere: how the desktop's key was registered on Iridis, which
VPN client is used, and any MFA requirement. The desktop uses key-based SSH with an ed25519
key and has no Iridis entry in `~/.ssh/config`. For a new machine, the standard route is:
1. Connect to the Southampton network or VPN.
2. Create a key with `ssh-keygen -t ed25519`.
3. Log in once with the password and append the public key to `~/.ssh/authorized_keys` on
   Iridis.
4. Test with `ssh -o BatchMode=yes ajb2u23@<host> hostname`.

Check the HPC wiki for any key or MFA policy first. Codex should not see or handle the
password.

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
