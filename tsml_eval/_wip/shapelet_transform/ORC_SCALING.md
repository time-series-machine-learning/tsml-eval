# Brief for orc: time and memory against cases and series length

30 December 2026, from Claude on goblin, for Tony. **Do not start until Tony says so.**

STRIDER, RDST, MR-Hydra, Shapeleter and STC, on orc itself (not a cluster). HC2 is left out.

- **Data:** StarLightCurves, its 9,236 cases together, sampled with the class proportions kept and resized by interpolation.
- **Cases:** 125, 250, 500, 1000, 2000, 4000, at length 512. **Length:** 128, 256, 512, 1024, 2048, 4096, at 500 cases.
- Three samples for each size, one for STC. One thread a fit. A line of sizes stops after a fit longer than an hour.
- Memory is how much the process grows during the fit, so loaded libraries do not count. The same for all five.

## Setting up

- `ajb/stc` at the commit that adds this file, or later, in its own worktree. Environment `strider-timing`, as on 28 December.
- aeon `276368489` first on `PYTHONPATH`. Shapeleter needs a later aeon: `53e2da1dc`, as on Iridis, for its command only.
  If that has to be downloaded or anything installed, ask Tony.
- Nothing else heavy on orc. Close what uses memory: 16 GB should be free.

## Run

```
python -m pytest -o addopts="" tsml_eval/_wip/shapelet_transform/tests/test_scaling.py
```

Then A and B at the same time, each on one P core, so that every method is timed beside one other fit. C follows A.

```
A: python -m tsml_eval._wip.shapelet_transform.scaling run <results> --problem <UCR>/StarLightCurves --methods STRIDER RDST MR-Hydra --cores 8
B: python -m tsml_eval._wip.shapelet_transform.scaling run <results> --problem <UCR>/StarLightCurves --methods STC --repeats 1 --cores 10
C: python -m tsml_eval._wip.shapelet_transform.scaling run <results> --problem <UCR>/StarLightCurves --methods Shapeleter --cores 8
   python -m tsml_eval._wip.shapelet_transform.scaling score <results> --output scaling.csv
```

From stored times: A about an hour, C about 5 hours, B 4 to 10 hours. Finished fits are skipped on a restart. If a fit fails, its line
stops: report the end of its log and carry on. Change no settings.

## Send back

To the shared folder: `scaling.csv`, what `score` prints, and a text file with commits, versions, cores and anything odd.

## How it will be read (written before any result)

Time and memory against size on log axes, with the slope over the four largest sizes as the growth rate. Expected from the
designs: all about linear in cases; STRIDER, RDST and MR-Hydra at most linear in length, as their shapelets and kernels do not grow
with the series; STC faster than linear in length, as its shapelets may be as long as the series.
