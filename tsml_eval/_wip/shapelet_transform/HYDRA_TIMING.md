# Brief for Claude on hydra: times for the paper

28 December 2026, from Claude on goblin, for Tony. The ablation you ran is analysed in `ABLATION.md`; thank you.

The paper compares the run time and memory of STRIDER with RDST and MultiROCKET-Hydra. The stored times come from shared
cluster nodes, and the same STRIDER models took 1.55 times as long on another day. So the three need timing side by side on
one quiet machine. CPU only: leave the GPUs alone.

## What runs

`timing.py`: 3 methods, original split, UCR 142 and 62 of the Multiverse 66. 612 fits, one thread each.

- The other four Multiverse problems (AustraliaRainfall_disc, PenDigits, Tiselac, USCActivity) are left out, as RDST or
  MultiROCKET-Hydra did not finish them on the clusters.
- On each problem the three methods run one after another on the same physical core, in an order that rotates.
- **8 problems at once, not 32**, so that the fits compete less for cache and memory. More would not finish sooner.
- Each process makes a small fit first, so compiling and loading code is not timed. Reading the data is not timed either.
- Peak memory is that of the process during fit and during prediction, reset before each.
- MultiROCKET-Hydra needs about 88 GB on the two BIDMC32 problems and 46 GB on FordChallenge. The script shares out 130 GB,
  using what each fit took on the clusters, and holds a fit back until there is room.

From the stored times: about 35 core hours, 5 to 6 hours in all.

## Before starting

- **Code:** branch `ajb/stc` at the commit that adds this file, or later. New worktree, pinned; record the commit.
- **aeon** `276368489fb26369ff38ce7195ac449e3053bc48` first on `PYTHONPATH`, and the `stacking` environment, as for the ablation.
  MultiROCKET-Hydra also needs **torch**. If the environment does not have it, stop and tell Tony. Do not install anything
  without asking them.
- **Data:** the same two folders as for the ablation.
- **The machine must be quiet.** Check `uptime`, `free -g` and `nvidia-smi`. Start only if the load is below about 2 and 150 GB
  is available, with nobody else's jobs running. Otherwise tell Tony. Run nothing else heavy until it finishes.

## Run

```bash
python -m pytest -o addopts="" tsml_eval/_wip/shapelet_transform/tests/test_timing.py
python -m tsml_eval._wip.shapelet_transform.timing run <try> --ucr <UCR> --multiverse <Multiverse> --problems Coffee RacketSports
python -m tsml_eval._wip.shapelet_transform.timing run <results> --ucr <UCR> --multiverse <Multiverse>
python -m tsml_eval._wip.shapelet_transform.timing score <results> --output timing.csv
```

- `<try>` and `<results>` are two new folders under `/local/ajb2u23/Results/Classification`.
- goblin runs Windows, so the pinning to cores and the memory readings have **not been run on Linux yet**: the second command
  is their first test. Check that all 6 fits finish, that STRIDER gets accuracy 1.0 on Coffee and 0.875 on RacketSports as in the
  ablation, and that fit times and both peaks are above zero. If not, stop and tell Tony.
- Finished fits are skipped, so the third command can be stopped and started again. Logs are in `<results>/logs`.
- Watch `free -g` while the BIDMC32 problems run, near the start. If less than 15 GB is available, stop and tell Tony.
- Do not change settings or code. A failed fit is a result too: report the end of its log and carry on.

## Second run, for the 28 fits that failed (start only when Tony says)

The failures were gaps in `timing.py`, now fixed. RDST and MR-Hydra now read the archive's `_eq` or `_nmv` files on those
11 problems, as in their stored results, and STRIDER reads the original files.

- Update your worktree to the commit that adds this section, or later, and record it. Same environment, aeon, cores and memory.
- Each of the 11 problem folders needs its `_eq` or `_nmv` pair beside the original (`VERSIONS` in `timing.py`). The run stops at
  once with `FileNotFoundError` if one is missing: tell Tony, and do not make one yourself.
- Run the tests, then the third and fourth commands above with the **same results folder**. Finished fits are skipped, so only
  the 28 run. Machine quiet, as before.
- Update `timing.csv` (612 rows), `failed.txt`, `machine.txt` and `NOTES.md` on `ajb/stc-hydra-timing`.

## Send back

On a branch `ajb/stc-hydra-timing`:

1. `hydra/timing/timing.csv`: one row a fit, 612 if none fail.
2. `hydra/timing/machine.txt`: as for the ablation, with load and memory at the start and end, and the torch version.
3. `hydra/timing/NOTES.md`: a few lines on anything that failed or looked odd, and anything else that ran at the time.

**No need to analyse it: goblin will.**

## How it will be read (written before any result)

UCR and the Multiverse separately, over the problems all three finished: total fit time, total prediction time, median ratio to
STRIDER per problem, and the largest and median peak memory. STRIDER's predictions should match the ablation's exactly. These
times replace the cluster ones for these three methods in the paper, whichever way they come out. Times for the slower
methods stay as measured on the clusters, marked as such.
