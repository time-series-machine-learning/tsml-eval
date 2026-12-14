# Handover: Universe benchmark and running jobs on Hali and Hydra

Prepared 14 Dec 2026. Cluster state below was last seen **12 Dec 16:30 UTC**; Iridis shut
down 14 Dec 09:00 and Hali was not reachable from the desktop when this was written.
Committed on `ajb/stc` (14 Dec) so it survives branch switches.

## 1. What the Universe benchmark is

A fresh benchmark of aeon on the 142 UCR problems
(`_tsml_research_resources/dataset_lists/UnivariateClassification142-Bakeoff2024.txt`),
30 resamples, with train files where possible so ensembles (HC2) can be built from
results files. Results will go in a new repo, "the universe" (not created yet).

- **"aeon 1.7" means the current aeon GitHub head**, not a release. Every run so far uses
  aeon `276368489` (main, 8 Dec), from a separate worktree `~/Code/aeon-head` put first on
  `PYTHONPATH` by each config's `[slurm] setup`. The envs' own aeon stays 1.6.0, so the
  version string reads 1.6.0: check `aeon.__file__`, not `__version__`. GitHub main had
  moved 2 commits on by 12 Dec (`3a58b36dd`); keep `276368489` unless Tony decides to move.
- Old UCR results for reference: `D:/Results/UCR` (category folders). Everything is being
  redone; do not mix them in.
- Results layout (tsml-eval standard):
  `<results_dir>/<Category>/<Classifier>/Predictions/<Dataset>/{test,train}Resample<N>.csv`.

### Classifiers

| Group | Classifiers | Train files |
|---|---|---|
| HC2 components | Arsenal, DrCIF (200 trees), DrCIF-500 (HC2's DrCIF), STC-aeon, TDE | own estimates |
| HC2 | HC2 alone, resample 0, for timing only (no train files, no checkpoints) | none; HC2 with train files is built from the components (`build_hc2_from_files.py`) |
| Round 2 | QUANT, MRHydra, RDST, WEASEL_V2, FreshPRINCE, RotationForest | FreshPRINCE own estimate; others 10-fold CV (~11x one fit) |
| Deep | LITETime, InceptionTime | test only, except LITETime resample 0 (10-fold CV, ~750 GPU h) |

## 2. The runner: `_tsml_research_resources/slurm/tsml_slurm.py`

**Branch note:** this file is committed on `ajb/stc`, but `ajb/stc` does NOT contain the
runner (`tsml_slurm.py`, `run_local.py`, `clusters/`, `experiments/`, `HYDRA_NOTES.md`).
They are on `ajb/slurm-runner` and `ajb/fire`; every Universe config is on `ajb/fire`.
Read them with e.g. `git show ajb/fire:_tsml_research_resources/slurm/README.md`, and
run them from the cluster checkouts named below, not from the desktop's `ajb/stc` tree.
Other untracked desktop files (`CLAUDE_HANDOVER.md` for EEG, `CODEX_HANDOVER.md`,
`analysis/`, the TSICL/TSCGlue files) were stashed by GitHub Desktop in
`stash@{0}` ("On ajb/fire"); recover a file with `git show "stash@{0}:<path>" > <path>`.

One controller (standard library only) for every cluster. You declare estimators x
datasets x resamples; it submits only what is missing, retries, raises memory on OOM,
and emails a final report.

```
slurm/
  tsml_slurm.py        controller
  clusters/<c>.toml    facts per cluster (hali, iridis6, iridisx, hydra): partitions,
                       accounts, memory tiers, time limits, supervisor mode
  experiments/*.toml   one file per experiment; [experiment], [estimators], [slurm]
  README.md            full guide (its cluster table is partly out of date, see below)
```

**Commands** (run from the `slurm/` directory, with the env's python, see gotchas):

| Command | Effect |
|---|---|
| `check X.toml` | dry run: constructs every estimator, counts results on disk, prints a job script |
| `start X.toml` | removes STOP, submits, starts the supervisor |
| `status X.toml` | refreshes and prints the report. **Mutates state: run only on the cluster the experiment runs on** (from another login node it marks running tasks Killed and causes duplicates) |
| `stop X.toml` | writes STOP: no new submissions; running jobs finish (`--cancel` kills them) |
| `cancel X.toml --estimator/--dataset/--resample` | cancels matching tasks and marks them terminal |
| `retry X.toml --reason ...` | makes failed tasks eligible again. Never blanket `--reason cancelled` |

**Key behaviour**

- A task is complete when its result files exist; with `train_files = true` it needs
  BOTH train and test. tsml-eval skips a file that already exists, so adding train files
  to an estimator that has test files only builds the train file.
- State lives in `~/tsml-slurm/<experiment name>/` (`state.json`, `report.txt`, `logs/`,
  `supervisor/loop.log`, `STOP`). Same name on two clusters = two independent states.
- **Fingerprints**: the settings that change what a result means (kwargs, flags,
  `train_files`, `extra_args`, paths) are hashed per estimator. Changing them for an
  estimator that already has results in the same experiment is refused: use a new
  experiment name (e.g. `universe-ucr-litetime-train0`). Adding datasets or resamples is fine.
- `pin_commit` is off by default; `start --accept-commit` records a newer repo commit.
- `priority = "resample"`: all of resample 0 first, then 1, ... `resamples` takes an int
  (0..N-1) or an explicit list (used to split ranges between clusters).
- Modes: `array` (one Slurm array task per experiment task: Hali, GPUs) and `farm` (one
  node job runs many tasks: Iridis CPU). Supervisor `slurm` mode = a small self-resubmitting
  job (Hali, Iridis 6); `login` mode = a detached loop on the login node (Iridis X). A login
  supervisor loads its config ONCE: after editing the TOML, kill its loop PID and `start` again.
- Checkpointing: `extra_args = ["-ch", "-chi", "420"]` plus `retry_timeouts = true` resumes
  timed-out tasks. Checkpoints only move between clusters if scikit-learn matches.

## 3. Clusters

| | Hali (UEA) | Iridis 6 / Iridis X (Soton) |
|---|---|---|
| Status | **the only cluster now** | **shut down 14 Dec 09:00** (Slurm reservation "shutdown", 365 days, all nodes) |
| Login | `ssh -o HostKeyAlias=hali.uea.ac.uk ajb@139.222.132.130` (login01; login02 hangs) | Iridis 6 `ajb2u23@login6001.iridis.soton.ac.uk`; Iridis X `ajb2u23@loginX003...` |
| Network | reachable only when the desktop is on the UEA network | only on the Soton network |
| CPU | `compute`, array mode, 7-day limit, max_active up to ~2000, tiers to 480 GB (hmem QoS: max 4 jobs, >480 GB only) | was farm mode; per-user node caps |
| GPU | `gpu` partition, max_active 16, env `tsml-eval-gpu` | H200 `i7_h200`, 2-node cap |
| Env | `~/.conda/envs/tsml-eval` (py 3.12, sklearn 1.9.1, numpy 2.3.5) | sklearn 1.8.0 |

Hali specifics:

- Non-interactive ssh has no Slurm on PATH: wrap commands in `bash -lc "..."`.
- Hali's login nodes alias `python` to a warning; call `~/.conda/envs/<env>/bin/python`.
  The GPU env takes minutes to import TensorFlow on the login node, so `check` is slow.
- Universe runs use worktrees so the EEG jobs are untouched: `~/Code/tsml-eval-fire`
  (branch `ajb/fire`) and `~/Code/aeon-head` (`276368489`). `~/Code/tsml-eval` is on
  `ajb/slurm-runner` and runs EEG work: do not switch its branch.
- Update the worktree with `git -C ~/Code/tsml-eval-fire pull origin ajb/fire` (no upstream set).
- Data: `~/Data/UCR`, all 142 problems (30 copied from `D:/Data/UCR` on 12 Dec, md5
  identical to Iridis). On the desktop the `_eq`/`_nmv` files sit in base-name folders
  (`D:/Data/UCR/PLAID/PLAID_eq_TRAIN.ts`); the clusters use `<name_eq>/<name_eq>_TRAIN.ts`.
- Results: `~/Results/Universe/UCR`.

### Hydra (office workstation, checked 14 Dec 11:45)

- `ssh hydra` (uos-3lwrrh4.ecs.soton.ac.uk, user ajb2u23); needs the **Soton network/VPN**,
  so it is reachable when Hali is not. 64 cores, 187 GB RAM, 4x RTX 2000 Ada 16 GB.
  `/home` is 80 GB and 85% full (13 GB free): do not put big results there.
- **No Slurm.** Experiments use the same TOMLs with `cluster = "hydra"`
  (`clusters/hydra.toml`) and are run by `run_local.py`, not `tsml_slurm.py start`:
  ```
  python run_local.py experiments/hydra_X.toml --dry-run   # what would run
  python run_local.py experiments/hydra_X.toml             # run until done, in tmux/nohup
  python run_local.py experiments/hydra_X.toml --status    # progress, failures
  python run_local.py experiments/hydra_X.toml --retry     # clear failed-for-good, rerun
  ```
  All experiments given in one call share one CPU/memory/GPU budget (default: whole
  machine less 8 GB; `--cpus`, `--memory-gb`, `--gpus`). Memory tiers are reservations,
  not enforced limits. One whole GPU per GPU task (`CUDA_VISIBLE_DEVICES`). State in
  `~/tsml-slurm/<name>/local.json`. Unlike `tsml_slurm.py`, it does not refuse changed
  estimator kwargs. Full notes: `ajb/fire:_tsml_research_resources/slurm/HYDRA_NOTES.md`.
- Current state: **no runs of ours active**; GPUs idle, load ~0. Our last Hydra runs were
  EEG foundation-model probes and TRACE (`~/tsml-slurm/eeg-fm-*`, `eeg-trace-*`, 9-10 Nov),
  finished. Checkouts: `~/Code/tsml-eval` on `ajb/trace` (fffc458), `~/Code/tsml-eval-gpu`
  on `ajb/gpu`, `~/Code/aeon` on `ajb/forecast`. No UCR data on Hydra (`~/Data` has
  EEG, Forecasting, Multiverse, ...). There is no Universe work on Hydra.
- The ~57 `runner.py` forecasting processes (wind farms, 4 days old, 0% CPU) belong to
  **another user, `arb1g19`**: not ours, do not touch. A separate Claude agent on Hydra
  does forecasting and only reads the clusters.
- Could take Universe deep work (4 GPUs) if needed: would need `~/Data/UCR` copied
  from `D:/Data/UCR` in the cluster layout, an aeon-head worktree at `276368489`, a `hydra_universe_*`
  config on a branch with the runner, and results kept off `/home`.

### Hali experiments other than Universe

EEG bake-off runs (configs `hali_eeg_*.toml` on `ajb/slurm-runner`, run from
`~/Code/tsml-eval`; state in `~/tsml-slurm/eeg-*`; the EEG handover is `CLAUDE_HANDOVER.md`
in the stash above). Running on 12 Dec 16:30, three jobs:
`eeg-clin-cv-hc2` (DrCIF-500 on ChildhoodSeizures) and `eeg-gear-components`
(GEAR-DrCIF-500 and GEAR-STC-aeon on ImaginedHandMusicTempo). Do not switch the branch of
`~/Code/tsml-eval` on Hali while they run.

Standing rules: git pull of Tony's repos and `~/Code/aeon` on clusters needs no ask; any
other download (pip, HF, curl) needs Tony's yes each time; never push from a cluster.
Claude commits and pushes tsml-eval from the desktop; no `Co-Authored-By` or session
trailers; no em dashes.

## 4. Current work (as of 12 Dec 16:30)

Configs are all committed on `ajb/fire` (latest `9934ab6`) under `slurm/experiments/`.

### Hali (running/queued; Hali was full, so all pending at 16:30)

| Experiment (config) | Scope | Tasks |
|---|---|---|
| `universe-ucr-hc2-components` (`hali_universe_ucr_hc2_components.toml`) | components, resamples 22-29, train files, checkpoints | 5,680 |
| `universe-ucr-round2` (`hali_universe_ucr_round2.toml`) | round 2, resamples 10-29, train files | 17,040 |
| `universe-ucr-deep` (`hali_universe_ucr_deep.toml`) | LITETime + InceptionTime test, resamples 1-29 | 8,236 |

Start/inspect on Hali:

```
cd ~/Code/tsml-eval-fire/_tsml_research_resources/slurm
~/.conda/envs/tsml-eval/bin/python tsml_slurm.py status experiments/hali_universe_ucr_round2.toml
cat ~/tsml-slurm/universe-ucr-round2/report.txt     # read-only alternative
```

### Iridis (finished by the shutdown; final state unknown)

| Experiment | State at 12 Dec 16:30 |
|---|---|
| Iridis 6 `universe-ucr-hc2-components` (resamples 0-29) | 15,914/21,300; resamples 0-20 complete for every component, 21-22 partial |
| Iridis 6 `universe-ucr-hc2` (timing) | 142/142 resample 0 |
| Iridis X `universe-ucr-round2` | resample 0 complete; 1 upwards running on 8 nodes, 12 h limit; expected to reach ~resample 5 |
| Iridis X `universe-ucr-deep` | LITETime resample 0 done, InceptionTime a few; supervisor STOPped |
| Iridis X `universe-ucr-litetime-train0` | started, 24 h limit; large problems will not have finished |

**Results copied off Iridis**: one snapshot on 12 Dec ~15:00 to
`D:/Results/Universe/UCR` (38,787 files, 11 GB on disk; D has ~92 GB free). The planned
second copy late Sunday 13 Dec was **not** made by this agent. Ask Tony whether he made
one or whether Iridis scratch will be readable again; otherwise results finished after
12 Dec 15:00 on Iridis are lost and must be rerun on Hali.

## 5. Next steps

1. Check Hali progress (from the UEA network); keep it queued. GPU deep work is the
   slowest (max 16 GPUs).
2. Fill the gaps on Hali with new experiments or extended `resamples` lists, after
   comparing what is on `D:` with what is on Hali:
   - components: whatever of resamples 21-22 Iridis did not finish;
   - round 2: resamples between where Iridis stopped (~5) and 9;
   - deep: InceptionTime resample 0; LITETime resample 0 train files not finished
     (new experiment name, `train_files = true`, Hali GPU 2.5-day limit; the largest
     problem needed ~46 h);
   - anything finished on Iridis after the 12 Dec snapshot, unless a later copy exists.
3. Merge Iridis (D:) and Hali results into one tree, check counts (142 x 30 test, plus
   train where applicable), then build HC2 from the component files.
4. Open question for Tony: mixed environments (Iridis sklearn 1.8.0 vs Hali 1.9.1 within
   one classifier's 30 resamples) was accepted on 12 Dec; mention it when results are
   pinned for the universe repo.
5. Create "the universe" repo when Tony gives the go-ahead (layout and contents not decided).

Note: Iridis home had a 512k file soft quota (450k used on 12 Dec); irrelevant now
unless Iridis comes back.
