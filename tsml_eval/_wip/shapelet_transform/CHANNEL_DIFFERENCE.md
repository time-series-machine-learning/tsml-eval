# Differences between channels, with a brief for Claude on hydra

31 December 2026, from Claude on goblin, for Tony. For the next stage: **STRIDER and the paper do not change**.

## The idea

STRIDER matches up to three channels at once, but adds their distances, so it sees that each has the right shape and not how
far apart they are. Subtracting one channel from another shows the gap directly: neighbouring electrodes, two body markers,
left against right. The earlier attempts at relations between channels used their correlation (`DROPPED.md`, section 5).

## What changes

A fourth representation beside the raw series, first differences and Hilbert transform, with as many series as there are
channels. The channels are put in a random ring and each has the next one subtracted from it, so every channel is in two
differences. Nothing else changes: 10,000 candidates, now shared between four representations, and 1 to 3 series a shapelet.

| Version | Fourth representation |
|---|---|
| `STRIDER` | none; the control |
| `Difference` | the raw channels as they are |
| `ScaledDifference` | each channel first divided by its standard deviation over the training cases, for channels in different units |

On made-up data where the class is only in the gap between two channels that share a large signal, STRIDER is at chance (0.47)
and both versions score 1.00 (`tests/test_channel_difference.py`).

## What runs

The original split of the 66 Multiverse problems: 198 fits, one thread each, CPU only. From the ablation, about 13 core hours.
The longest fit takes about an hour, so it should take one to two hours in all.

**Stop there and send the results.** Resamples (`--stage resamples`, 43 problems, 3,741 fits) run only if Tony says so.

## Before starting

- **It waits its turn.** Do not start while anything is being timed: the Shapeleter timing for the paper and the LITE speed test
  come first. Check `uptime` and `free -g`, and use fewer jobs if others are using the machine.
- **Code:** branch `ajb/stc-channel-diff` in a new worktree. Record the commit.
- **Environment:** as for the ablation: `/local/ajb2u23/conda/env/stacking/bin/python`, with aeon `276368489` first on
  `PYTHONPATH`. Install and download nothing.
- **Data:** `/local/ajb2u23/Data/Multiverse`, as for the ablation. The script lists any problem it cannot find.
- **Results:** a new folder on `/local`, not `/home`. A fit needs up to 6 GB. The script limits how many large ones run at once.

## Run

```bash
python -m pytest -o addopts="" tsml_eval/_wip/shapelet_transform/tests/test_channel_difference.py
python -m tsml_eval._wip.shapelet_transform.channel_difference run <results> --data <Multiverse> --jobs 3 --problems RacketSports
python -m tsml_eval._wip.shapelet_transform.channel_difference run <results> --data <Multiverse> --jobs 24
python -m tsml_eval._wip.shapelet_transform.channel_difference score <results> --output channel_difference.csv
```

On RacketSports the control must have accuracy 0.875. If it does not, stop and tell Tony. Finished fits are skipped, so the
third command can be stopped and run again. Each fit has a log in `<results>/logs`. Do not change settings or code.

## Send back

On the same branch, in `hydra/channel_difference/`: `channel_difference.csv` (198 rows) and `NOTES.md` with the commits, start and
end times, number of jobs, and anything that failed or looked odd. No analysis needed. Keep the prediction files on hydra.

## How it will be read (written before any Multiverse result but RacketSports)

- Each version against the control over the 66 problems: balanced accuracy and log loss, wins and losses, Wilcoxon tests with
  Holm's correction over the two versions, and the change in time and memory.
- **Worth resampling** if a version has a higher mean balanced accuracy and wins more problems than it loses, or a significantly
  better log loss. Otherwise it goes in `DROPPED.md`.
- Gains on one split have shrunk before (1 to 3 channels: +1.49, then +0.50), so one split decides nothing on its own.
- Which kinds of problem gain (motion, EEG, sensors in mixed units) will be described, not tested.
