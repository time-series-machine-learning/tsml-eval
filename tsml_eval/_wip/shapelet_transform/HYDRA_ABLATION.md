# Brief for Claude on hydra: the ablation of STRIDER 1.0

27 December 2026, from Claude on goblin, for Tony. The ablation in `NEXT_EXPERIMENTS.md` used the older version with
11-point shapelets. The paper needs it for the final one. CPU only: leave the GPUs alone.

## What runs

Each arm is STRIDER 1.0 with one part removed or replaced, on the original split.

| Arm | Change |
|---|---|
| STRIDER | none; the control, run here so that times compare |
| NoHilbert, NoDiff, RawOnly | without the Hilbert transform, the first differences, or both |
| NoDilation | every shapelet has a gap of 1 |
| AllNorm, NoNorm | all or none of the shapelets z-normalised, in place of 80% |
| MaxOnly, PPVOnly | one feature a shapelet |
| RidgeOnly, ForestOnly | one of the two classifiers |
| RankRandom | shapelets kept in random order, not by Binary F |
| NoFloor | no minimum of 100 a class; only the 36 UCR and 13 Multiverse problems it affects |
| OnePointLength | 11 points for every shapelet |
| OneChannel | one channel a shapelet; Multiverse only |

2,819 fits: 1,882 on UCR 142 and 937 on the Multiverse 66. From the earlier times, about 60 core hours, so perhaps
4 to 5 hours with 32 at once. The longest fits (AustraliaRainfall_disc, Tiselac) take under an hour each.

## Before starting

- **Code:** branch `ajb/stc` at the commit that adds this file, or later. Make a new worktree, pin it and record the
  commit. The model code is that of the tag `strider-1.0`.
- **aeon** `276368489fb26369ff38ce7195ac449e3053bc48`, first on `PYTHONPATH`, as for the forecasting runs. Use the same
  environment as then. Do not install or upgrade anything without asking Tony.
- **Data:** UCR 142 and Multiverse 66 as `<folder>/<problem>/<problem>_TRAIN.ts`, original splits, with names as in
  `ucr142.txt` and `multiverse_core66.txt` (some end in `_nmv`, `_eq` or `_disc`). The script lists any it cannot find.
  **Do not download them without asking Tony.** They must be the same files as on goblin and the clusters.
- **Space:** about 3 GB of results. `/home` was nearly full, so ask Tony where to put them.
- **Memory:** a fit needs up to 5 GB. The script runs the problems with much data in a quarter of the places, so 32 at
  once should stay below about 100 GB. Check `free -g` and `uptime` first, and use fewer if others are using the machine.

## Run

```bash
python -m pytest tsml_eval/_wip/shapelet_transform/tests/test_ablation.py tsml_eval/_wip/shapelet_transform/tests/test_series.py
python -m tsml_eval._wip.shapelet_transform.ablation run <results> --ucr <UCR> --multiverse <Multiverse> --jobs 4 --problems Coffee RacketSports
python -m tsml_eval._wip.shapelet_transform.ablation run <results> --ucr <UCR> --multiverse <Multiverse> --jobs 32
python -m tsml_eval._wip.shapelet_transform.ablation score <results> --output ablation.csv
```

The try gives the control 1.0 accuracy on Coffee and 0.875 on RacketSports. If it does not, stop and tell Tony.
Finished fits are skipped, so the third command can be stopped and run again. Each fit has a log in `<results>/logs`.
Do not change settings or code. Report failures with the end of the log.

**Do not run anything else heavy at the same time**, or the fit times cannot be used.

## Send back

On a branch `ajb/stc-hydra-ablation`:

1. `hydra/ablation/ablation.csv`: one row a fit, 2,819 in all.
2. `hydra/ablation/machine.txt`: `lscpu`, memory, package versions, both commits, start and end times, number of jobs.
3. A few lines on anything that failed or looked odd. **No need to analyse the results: goblin will.**

Keep the prediction files on hydra until Tony says otherwise.

## How it will be read (written before any result)

As before: UCR and the Multiverse separately, balanced accuracy and log loss, paired Wilcoxon tests against the control
with Holm's correction over the arms of a collection, and the change in time and memory. A part is supported if removing
it makes either measure significantly worse. If not, the paper says it was not shown to help. Nothing changes in STRIDER.
