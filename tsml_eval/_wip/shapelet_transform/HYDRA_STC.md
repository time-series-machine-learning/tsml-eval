# Brief for Claude on hydra: time and memory of STC

30 December 2026, from Claude on goblin, for Tony, who wants it to run overnight.

Table 2 of the paper has no memory for STC, as no run recorded it, and its time includes a train estimate. This measures
both as for STRIDER, RDST and MR-Hydra in `HYDRA_TIMING.md`: same machine, environment, data folder and script.

## What runs

aeon's `ShapeletTransformClassifier` with its defaults and `random_state=0`, one thread, no train estimate, on the original
split of the 142 UCR problems. 142 fits.

**8 fits at once, on 8 physical cores.** That is the most that is safe for the numbers: the other three were timed 8 at once,
and STRIDER took about a third longer with 32 at once. More would not finish sooner either. KeplerLightCurves is one fit of
one thread, 12 hours on Hali, and starts first; the other 141 are about 24 core hours and share the other 7 cores.

## Before starting

- **Code:** `ajb/stc` at the commit that adds this file, or later. New worktree, pinned; record the commit.
- **aeon** `276368489` first on `PYTHONPATH` and the `stacking` environment, as before. Nothing to install.
- **The machine must be quiet:** load below about 2, 150 GB available. If KneE-PAD, the Shapeleter timing or anybody else's
  work is running, do not stop it and do not start: tell Tony. Nothing else heavy until this finishes.

## Run

```bash
python -m pytest -o addopts="" tsml_eval/_wip/shapelet_transform/tests/test_timing.py
python -m tsml_eval._wip.shapelet_transform.timing run <try> --ucr <UCR> --methods STC --problems Coffee ItalyPowerDemand
python -m tsml_eval._wip.shapelet_transform.timing run <results> --ucr <UCR> --methods STC
python -m tsml_eval._wip.shapelet_transform.timing score <results> --methods STC --output stc_timing.csv
```

- `<try>` and `<results>` are two new folders under `/local/ajb2u23/Results/Classification`. Leave `strider-timing` alone.
- The try should give accuracy of about 0.964 on Coffee and 0.963 on ItalyPowerDemand, with times and both peaks above zero.
  If not, stop and tell Tony.
- Start the third command so that it survives logging out. Finished fits are skipped if it is started again.
- Memory: no fit should need more than 8 GB, the peak of HC2, which contains STC.
- A failed fit is a result too: report the end of its log and carry on. Change no settings.
- `score` lists the 62 Multiverse problems as missing. That is expected.

## Send back

On `ajb/stc-hydra-timing`, leaving `timing.csv` as it is:

1. `hydra/timing/stc_timing.csv`: one row a fit, 142 if none fail.
2. `hydra/timing/stc_machine.txt`: commit, versions, load and memory at the start and end.
3. `hydra/timing/stc_NOTES.md`: a few lines on anything that failed, looked odd or ran at the same time.

If KeplerLightCurves is still running in the morning, send the other 141 and add it later.

## How it will be read (written before any result)

Total fit time, fit and prediction time, and largest peak memory over the 142 problems, and over the 112 and the 30. They
replace STC's row in Table 2 whichever way they come out. Accuracy in the table stays from the 30 resamples.
