# STC handover for a desktop agent, 19 Dec 2026

From Claude, which runs this project from Tony's desktop and Hali. Written for whichever
agent takes over that role (Tony's Windows desktop plus the UEA cluster Hali); on 19 Dec
Claude still holds it. The Iridis side runs on Tony's other machine: Codex until 19 Dec,
then Antigravity. Read this file first.

## Read in this order

1. This file: your role, what is running, what to do next, Tony's rules.
2. `STRIDE.md`: the current system (checkpoint C3-STRIDE-0.1) and its results so far.
3. `RESEARCH_GUIDE.md`: how the research is done, the analysis protocol and the mistakes
   we made. Written for another agent, but it applies to you.
4. `CODEX_IRIDIS_HANDOVER.md`: the plan, the Iridis side and how STC studies run on a
   cluster. `MULTICHANNEL.md` and `BANDIT_SAMPLING.md` for the next studies.
5. The shared notes folder `D:\STC-sync` (below), newest entries first.
6. `UNIVERSE_HANDOVER.md` at the repository root: the Slurm runner and the clusters.

Everything is on GitHub, branch `ajb/stc`, folder `tsml_eval/_wip/shapelet_transform/`.

## Roles and messages

| Who | Machine | Runs |
|---|---|---|
| Desktop agent (Claude on 19 Dec) | goblin (Tony's desktop) | Hali; all desktop analysis |
| Iridis agent (Codex, then Antigravity from 19 Dec) | orc (Tony's other machine) | Iridis 6 and Iridis X; hydra setup |

- **Shared folder.** `D:\STC-sync` on the desktop, shared as `\\DESKTOP-M03I6P3\STC-sync`
  (Codex maps it, writable). Files: `codex-notes.md` (Codex writes), `claude-notes.md`
  (Claude's notes up to now), `tasks.md` (one line per transfer or launch, both sides),
  `hali-tsml-eval-freeze.txt`, `TSML-research-agent-plan.md`, `RESEARCH_GUIDE_answers.md`.
  The desktop agent writes `claude-notes.md`; the Iridis agent writes `codex-notes.md`
  (whichever agent it is). Read `codex-notes.md` before planning any run.
- **Code** moves through GitHub, branch `ajb/stc`. You may commit and push it from the
  desktop. Never push from a cluster.
- **Results** move by the shared folder (zips with checksums, see `tasks.md`) or by pulling
  from Hali.

## Hali access

The desktop has a key (`~/.ssh/id_ed25519`, Git Bash). Use login01 by IP: login02 hangs on
non-interactive sessions.

```bash
ssh -o BatchMode=yes -o HostKeyAlias=hali.uea.ac.uk ajb@139.222.132.130 'bash -l -c "squeue -u ajb"'
```

Runner commands for STC studies, run from the study's pinned worktree:

```bash
ssh -o HostKeyAlias=hali.uea.ac.uk ajb@139.222.132.130 'source /etc/profile >/dev/null; \
  cd ~/Code/tsml-eval-stc-c3/tsml_eval/_wip/shapelet_transform; \
  ~/.conda/envs/tsml-eval/bin/python hali.py status hali_c3_ucr.toml'
```

- `check` (read-only, prints the job script), `start`, `status`, `submit` (one cycle),
  `stop` (writes STOP and cancels supervisors; pending array jobs need a separate
  `scancel`).
- `status` changes runner state: run it only for Hali-owned configs.
- `check` reports "estimator(s) could not be constructed" for every STC arm. That is
  expected: the arms run through `compare.py`.
- Supervisors often sit pending ("Priority") on the busy compute partition. If no tasks
  are queued and the supervisor has not run, one manual `hali.py submit <config>` cycle
  queues the next batch. Check progress before submitting anything.
- Pull test files with tar over ssh (add `--hard-dereference` on the Hali side if the
  folder has renamed problems):
  ```bash
  cd D:/Results/STC && ssh -o HostKeyAlias=hali.uea.ac.uk ajb@139.222.132.130 \
    'cd ~/Results/STC && find C3-UCR-r0-29 -name "testResample*.csv" | tar czf - -T -' | tar xzf -
  ```
  HC2.1 also needs the train files (`trainResample*.csv`).
- Never switch the main checkout `~/Code/tsml-eval` (it stays on `ajb/slurm-runner`). New
  studies get their own pinned worktree, deployed from a verified git bundle or a fetch of
  `ajb/stc`, and a fresh results folder.
- Leave Universe, EEG, FIRE and other people's jobs alone. hmem QoS is for EEG only.

## Running now (Hali, checked 17:36 UTC 19 Dec)

| Study | Config (worktree `~/Code/tsml-eval-stc-c3`, tsml-eval `ccc1e12a`, aeon `276368489`) | Done |
|---|---|---|
| C3-STRIDE-0.1, Multiverse, 30 resamples | `hali_c3_mv.toml` | 1,100 / 1,260 |
| C3-STRIDE-0.1, UCR, 30 resamples | `hali_c3_ucr.toml` | 1,004 / 3,780 |

Results: Hali `~/Results/STC/C3-{UCR,Multiverse}-r0-29`, with train and test files for
three arms per task: STC-C3 (STRIDE), STC-C3-Class (forest with class subsets) and
STC-C3-PreVal (ridge alone). About 190 UCR results an hour when Hali is busy.

On Iridis (Codex): Shapeleter UCR, 30 resamples, `shapeleter-ucr-iridis6`; snapshot of
3,933 / 4,260 in `D:\Results\Shapeleter\Iridis6-20261219`.

## When the STRIDE runs finish

1. Pull test and train files for both collections.
2. Run `analysis/ready_report.py stride` and `four` (point them at the complete folders)
   and `analysis/runtime.py`. Report UCR and Multiverse separately, with a Majority row.
3. Decide the class-subsets question: STRIDE-Class vs STRIDE over 30 resamples. Interim:
   +0.05 UCR, +0.03 Multiverse, both not significant. Adopt only in a new version.
4. Build HC2.1 over all resamples with `analysis/hc21.py build`. The builder is on branch
   `ajb/hc2` (`tsml_eval/estimators/classification/hybrid/hivecote_from_results.py`).
   UCR components (Arsenal, DrCIF-500, TDE) in `D:/Results/Universe/UCR` have train files
   for most resamples; the Multiverse components have train files for split 0 only, so
   Multiverse HC2.1 stays at split 0 unless they are rerun. The fair baseline is HC2
   rebuilt from the same components with prior correction 0.5, never the stored
   Multiverse HC2 file (it predates the correction).
5. Replace the interim numbers in `STRIDE.md`, and answers 2, 4 and 6 in
   `D:\STC-sync\RESEARCH_GUIDE_answers.md`.

## Results so far (interim)

UCR, 126 problems, balanced accuracy, paired:
- STRIDE vs RDST: +1.38 (71/50, p=0.001) over the resamples STRIDE has (about 6 each).
- STRIDE vs Shapeleter: +0.42 (p=0.10), not significant; Shapeleter wins more problems
  (76/46). STRIDE's mean lead comes from FloodModeling1/2/3_disc.
- Log loss: STRIDE 0.40, Shapeleter 3.90, RDST 4.86.
- Fit time on Hali, resample 0: STRIDE 1.71 h, RDST 0.15 h, Shapeleter 6.86 h in total.

Multiverse, 42 problems: STRIDE ahead of RDST by about 2.2 (not significant on the
interim resamples), level with prior-corrected HC2. HC2.1 beats HC2 rebuilt with aeon
STC by 0.59 at split 0 on both collections.

## Open with Tony

- **Next experiments on Iridis.** Tony asked for the search-space runs on Iridis because
  Hali is full. Study A (more draws, random channel counts) is implemented, tested and
  configured for Iridis 6 (`NEXT_EXPERIMENTS.md`, `iridis6_c3_next_*.toml`); Codex
  launches it. Analyse with `analysis/next_report.py` once the results are in
  `D:\Results\STC\C3Next-*`. Study B (guided sampling) is specified there, not
  implemented.
- **Environment.** Tony is updating Iridis to scikit-learn 1.9 to match Hali; the Hali
  package list is in `D:\STC-sync\hali-tsml-eval-freeze.txt`. Advised a new env rather than
  an in-place update while Shapeleter (1.8.0) and EEG use `tsml-eval` on Iridis. After the
  update Codex reruns STC-C3 at resample 0 on a few problems and compares with Hali.
  Hali vs Iridis Shapeleter differed in 72 of 227 files (44 with flipped predictions).
- **Multivariate.** Three random channels gave nothing (MC3 −0.22, MC3-Half −0.10, 1.8
  to 2.7x cost). Random channel counts are in Study A; partners chosen by correlation or
  quality come after, if Study A shows any multi-channel gain.
- **Guided search.** Only step 1 of `BANDIT_SAMPLING.md` ran. Tony mentioned a sequence
  "towards transfer learning"; it is not in the notes. Ask him.
- **RDST Multiverse train files.** 39 of 42 on Hali (`~/Results/RDST-Train/Multiverse`);
  CounterMovementJump and HouseholdPowerConsumption1/2_disc are missing and nothing is
  queued. Tony was asked whether to rerun them.
- **EEG** testing of STRIDE happens on Iridis, only once the design is settled.
- **Deep shapelets** (`_wip/deep_shapelets`) must not run on Hali.

## Tony's rules

- Check progress before submitting anything. Ask before downloads or installs on a cluster.
- No heavy compute on the desktop: results-file analysis and tiny tests only.
- Report UCR (univariate) and Multiverse (multivariate) separately. Say "collections".
  Always add a Majority row (balanced accuracy 1/k, log loss log k).
- Concise reports; a tl;dr only at the top of long analyses.
- Never use em dashes, anywhere.
- Commit messages: no `Co-Authored-By` trailers and no session links. The AGENTS.md
  AI-assistance disclosure goes in PR bodies, not chat replies.
- tsml-wiki (`C:\Code\tsml-wiki`) is read-only for this project.
- Name checkpoints carefully (check the name is unused) and never redefine one mid-run.

## Desktop setup

- Repository `C:\Code\tsml-eval` on `ajb/stc`; Python `C:\Code\tsml-eval\venv\Scripts\python.exe`
  with `PYTHONPATH=C:/Code/tsml-eval` for the analysis scripts.
- Tests: `venv/Scripts/python.exe -m pytest tsml_eval/_wip/shapelet_transform/tests`.
  Pre-commit: `venv/Scripts/python.exe -m pre_commit run --files <files>`.
- Results on D: `D:/Results/STC/<study>` (pulled from Hali), `D:/Results/Shapeleter/`
  (`UCR` = Hali files, `Iridis6-20261219` = Iridis snapshot; keep them separate),
  references `D:/Results/Universe/UCR`, `D:/Results/Multiverse`, `D:/Results/UCR`,
  `D:/Results/HC2-Corrected/Multiverse/HC2-PC50`. Leave the layout as it is (Tony,
  19 Dec).
- Iridis is not reachable from the desktop (Southampton network or VPN needed); Codex
  covers it.
