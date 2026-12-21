---
name: sitrep
description: Situation report for Tony's STC/STRIDE shapelet project, shared by goblin (Claude, Hali) and orc (Antigravity, Iridis). Use when Tony says "sitrep". Pull new results off your own cluster, summarise the experiments running, present new results, and say where we are in the plan.
---

# Sitrep (STC / STRIDE project)

Tony says "sitrep" to either agent. Do the steps below in order. A sitrep is read-only
apart from pulling results and writing notes: never start, submit, retry, stop or cancel
anything during one. Propose it at the end and ask.

Canonical copy: `tsml_eval/_wip/shapelet_transform/skills/sitrep/SKILL.md` on branch
`ajb/stc`. Change it there and push from goblin; both machines then refresh their copy.

## Which machine you are

| Machine | Agent | Your cluster | New results go to | You write |
|---|---|---|---|---|
| goblin (Tony's desktop, hostname `DESKTOP-M03I6P3`) | Claude Code | Hali | `D:\Results\...` directly | `claude-notes.md` |
| orc (Tony's other machine) | Antigravity | Iridis 6 and Iridis X | zips in the shared folder | `codex-notes.md` |

The shared folder is `D:\STC-sync` on goblin and `\\DESKTOP-M03I6P3\STC-sync` on orc.
Never log in to the other machine's cluster, and never run runner commands for its configs.

## 1. Catch up

- In the shared folder, read `tasks.md` and the other agent's notes file from your own
  last `sitrep` line in `tasks.md` onwards.
- Fetch `ajb/stc` (`git fetch origin`) and read, without switching any checkout:
  - `plan.md`: Tony's own plan, which takes precedence;
  - `STRIDE.md`: the current system (checkpoint C3-STRIDE-0.1) and its results;
  - `NEXT_EXPERIMENTS.md`: studies done, running and planned;
  - any study notes newer than your last sitrep (for example `COVARIANCE.md`).
- goblin only: also list local branches and worktrees (`git branch --list "ajb/stc*"`,
  `git worktree list`). Other sessions on goblin launch work too. On 20 Dec a Study B
  (guided sampling) run on Hali came from the unpushed branch `ajb/stc-guided`, and
  neither notes file mentioned it.

## 2. Your cluster: progress, then pull

### goblin: Hali

Use login01 by IP. Slurm commands need a login shell plus `/etc/profile`:

```bash
H='ssh -o BatchMode=yes -o HostKeyAlias=hali.uea.ac.uk ajb@139.222.132.130'
$H 'bash -l -c "source /etc/profile >/dev/null; squeue -u ajb -h -o \"%i %j %T %M %N\""'
$H 'find ~/tsml-slurm -maxdepth 2 -name report.txt -mtime -7 | xargs ls -t'
```

1. **Find the experiments.** Every runner experiment has `~/tsml-slurm/<name>/report.txt`.
   Its header gives the worktree, the pinned commit and the results folder, and its table
   gives done, running, pending and failed counts per estimator. Read every STC and
   Shapeleter report changed in the last seven days. Do not rely on the notes to list
   them all.
2. **Refresh only what is live.** For an experiment with tasks running or pending, refresh
   it with `hali.py status <config>` from the worktree named in the report header (see
   `DESKTOP_HANDOVER.md`, "Hali access"). `status` changes runner state, so run it only
   for Hali configs. If `squeue` shows nothing for a finished experiment, its report is
   already final.
3. **Failures.** For each failed task, read the tail of its log under
   `~/tsml-slurm/<name>/logs/`: give the problem, the arm and the error.
4. **Pull new files.** A results folder `~/Results/<X>` maps to `D:/Results/<X>`, for
   example `~/Results/STC/C3-UCR-r0-29` to `D:/Results/STC/C3-UCR-r0-29`. Pull only the
   files D: lacks, both test and train:

   ```bash
   F=STC/C3Guided-UCR-r0; T=<a temp folder>
   $H "cd ~/Results && find $F -name '*Resample*.csv' | sort" > $T/remote.txt
   (cd /d/Results && find $F -name '*Resample*.csv' 2>/dev/null | sort) > $T/local.txt
   comm -23 $T/remote.txt $T/local.txt > $T/new.txt
   $H 'cd ~/Results && tar czf - -T -' < $T/new.txt | (cd /d/Results && tar xzf -)
   ```

   Then count the files on both sides and confirm the counts match. Add
   `--hard-dereference` to the Hali `tar` if the folder holds renamed problems. Leave the D:
   layout as it is (Tony, 19 Dec).
5. **Extract orc's zips.** For each zip in the shared folder that `tasks.md` does not yet
   record as extracted:
   - check its SHA-256 against orc's note;
   - extract it where the note says, never over Hali files (Iridis snapshots get their own
     folders, for example `D:/Results/Shapeleter/Iridis6-20261219-2140`);
   - verify the `SHA256SUMS.txt` inside it.

### orc: Iridis

Hosts `iridis6` (`login6001`) and `iridisx` (`loginx003`), user `ajb2u23`; see
`CODEX_IRIDIS_SETUP.md`.

1. **Progress.** Run `squeue -u ajb2u23` on each cluster. Then check the state of every
   study you launched (configs under `/iridisfs/scratch/ajb2u23/<study>/`). Run runner
   commands only on the cluster that owns the config: `iridis6_*` on Iridis 6, `iridisx_*`
   on Iridis X. From the wrong cluster, `status` marks running tasks Killed and causes
   duplicates.
2. **Quota.** Run `myquota`. The scratch file soft limit is 512,000; past the grace period
   every new file fails with Errno 122.
3. **Failures.** Give the problem, the arm and the error tail for each failed task.
4. **Transfer.** For each study with results completed since its last transfer:
   - zip `~/Results/<X>`, keeping the folder tree, with `SHA256SUMS.txt` and
     `snapshot.json`;
   - verify the zip, then copy it to the shared folder as
     `<Study>-Iridis6-<YYYYMMDD-HHMMSS>Z.zip`;
   - record its SHA-256, the file count and whether it is partial in `codex-notes.md`.

## 3. New results

"New" means completed since the last sitrep, or pulled or extracted in this one.

- **goblin** analyses them from the results files only, never fitting models on the
  desktop. Use the scripts in `analysis/` (`ready_report.py`, `next_report.py`, `hc21.py`,
  `cost.py`) or a small script in the scratchpad.
- **orc** gives completion counts and, where easy, mean balanced accuracy per arm. It
  leaves comparison tables to goblin and says so.

Protocol for every table:
- Report the UCR (univariate) and Multiverse (multivariate) collections separately. Never
  pool them.
- Every table gets a Majority row: mean balanced accuracy 1/k and log loss log k, per
  problem.
- Give balanced accuracy and log loss. Use per-problem means over resamples, paired
  Wilcoxon tests over problems and better/worse counts.
- Every row uses the same problems and resamples; say which.
- Mix Iridis and Hali results only for an environment that passed the reproduction check.
  Study A did: env `tsml-eval-torch`, scikit-learn 1.9.1, bit for bit with Hali.
- On the Multiverse, compare with the corrected HC2
  (`D:/Results/HC2-Corrected/Multiverse/HC2-PC50`) or a rebuild, not the stored HC2 file.
- On the EEG core 90, every table includes HC2 (Tony, 21 Dec): `HC2-noTDE-500-pc` from
  `D:/Results/EEG/Hybrid`, the variant the EEG paper reports and the only one covering all
  90 (`HC2-500-pc` has 70). Its split 0 has the same test cases as STRIDE's.
- Give fit time against the baseline when an arm adds cost.

## 4. Where we are in the plan

Take the order of work from `plan.md` (Tony's) and the detail from `NEXT_EXPERIMENTS.md`
and `STRIDE.md`. Give one line each:
- the current checkpoint;
- what finished since the last sitrep;
- what is running;
- what comes next.

Do not restate the whole plan.

## 5. Report

Keep it short, in this order:
1. A tl;dr, only if there are substantial new results.
2. **Clusters:** one line each. Your own cluster comes from this check. The other
   cluster comes from the other agent's latest note, with its time.
3. **Running:** a table of experiment, cluster, done/total, failed and a note.
4. **Moved:** what was pulled, zipped or extracted, with the verified counts.
5. **New results:** tables by collection, following the protocol in step 3.
6. **Plan:** where we are and what comes next.
7. **Decisions for Tony:** each one a direct question, last.

Style: say "collections"; no em dashes; no AI-assistance footer in chat.

## 6. Record it

- Append one line to `tasks.md`. Write UTF-8, and check the file ends with a newline
  before appending:
  `YYYY-MM-DD HH:MM UTC | <agent> (<machine>) | <cluster> | sitrep | <commit> | - | <summary>`
- Add a short dated entry to your own notes file: what moved, what changed and what you
  asked Tony.
- goblin: update the STC project memory.

## Rules that hold during a sitrep

- Check progress before submitting anything; submit only after Tony says so.
- Downloads or installs on a cluster need Tony's permission. `git fetch` or `git pull` of
  Tony's own repositories is fine. Never push from a cluster.
- Never switch a cluster's main checkout `~/Code/tsml-eval`, and never edit a running
  study's worktree.
- Leave Universe, EEG benchmark and other people's jobs alone. STRIDE on the EEG core 90
  (orc, `stc-c3-eeg-core90-r0`) belongs to this project, so report it.
- No heavy compute on goblin: results-file analysis and tiny tests only.
- Deep shapelet ports (`_wip/deep_shapelets`) never run on Hali.
