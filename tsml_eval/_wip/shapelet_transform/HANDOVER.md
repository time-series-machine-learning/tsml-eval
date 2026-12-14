# Shapelet transform handover for desktop Codex

14 December 2026 · `tsml-eval` · `ajb/stc` · Python 3.12

Continue in a writable **tsml-eval** checkout. Work only on the transforms in
`tsml_eval/_wip/shapelet_transform/`. Leave the older `_wip/shapelets/` work,
aeon, STC, RotationForest and the experiment registry untouched.

## Bring the work across

The source session could read the user's `ajb/stc` checkout but could only write
inside the aeon workspace. It prepared this new package in a separate checkout
of `tsml-eval` at `363ed1cb3961cac7f89bf5e755d65679ae2ac1ab`. Nothing was
pushed. The patch adds just this package, including this note and its tests.

1. Extract the transfer ZIP. Open the **tsml-eval repository root** as the
   desktop Codex workspace. Check `git status -sb` and use the existing
   `ajb/stc` branch. If the branch exists only on the original machine, create
   it locally at the base commit above after checking for a remote branch.
2. If the package is already present, check its state and skip reapplying the
   patch. Otherwise, from the repository root, set the path below to the
   extracted patch. Apply only after the check succeeds.

```powershell
$patch = 'C:\path\to\tsml-eval-stc-handover\ajb-stc.patch'
git apply --check $patch
if ($LASTEXITCODE -eq 0) { git apply $patch }
git status --short --untracked-files=all -- tsml_eval/_wip/shapelet_transform
```

3. Activate the tsml-eval environment. Run the package tests explicitly.
   The repository excludes `_wip` from default test discovery and releases.

```powershell
python -m pytest -o addopts= --noconftest -q tsml_eval/_wip/shapelet_transform/tests
```

## What to compare

```python
from tsml_eval._wip.shapelet_transform import (
    BatchShapeletTransform,
    FixedRandomShapeletTransform,
)

params = dict(n_shapelet_samples=1000, max_shapelets=128, n_jobs=4, random_state=42)
fixed = FixedRandomShapeletTransform(**params)
batch = BatchShapeletTransform(quality_measure="information_gain", **params)
```

- `FixedRandomShapeletTransform` is the corrected Joblib baseline. The source
  was the **working copy** of aeon's `RandomShapeletTransform` based on
  `b49998751`. That bare commit predates the fixes. The package retains the
  aeon licence in `LICENSE.aeon`.
- `BatchShapeletTransform` inherits the local fixed class. It draws randomness
  in Python and makes one Numba call per candidate batch. Scoring uses
  `prange`, selection is greedy in stable score order and training distance
  rows are reused. Inference parallelises case–shapelet pairs. Keep candidate
  scoring inside Numba when adding measures.
- `_shapelet_quality.py` implements the shared tie-aware binary information
  gain. The batch class also accepts `f_statistic` (multiclass ANOVA),
  `binary_f` (source class versus rest) and `auc` (`abs(2 * AUC - 1)`).
  Both transforms currently output minimum mean squared distance after local
  z-normalisation. For shorter queries they normalise the query and slide it
  over the template.

The nine fixes cover tied distances and constant features
([aeon #4162](https://github.com/aeon-toolkit/aeon/issues/4162)), inclusive
sampling bounds, touching windows, heap validity after pruning, channel-aware
deduplication, short queries, finite contract caps, empty `(n_cases, 0)`
outputs and float32 cache consistency. Shifted moments also improve stability
on large-offset data.

## Checks at transfer

- The target environment used aeon 1.6.0 from its own virtual environment,
  Numba 0.61.2, NumPy 2.2.6 and scikit-learn 1.7.2. The batch class uses
  aeon's private `_NUMBA_PARALLEL_LOCK`. Check that import if changing versions.
- 40 package tests passed. Three Joblib backend tests hit Windows
  `WinError 5` creating a multiprocessing pipe. Rerun those on the desktop.
  Each class passed all 24 aeon estimator checks.
- Each port matched its corresponding aeon working copy exactly in ten
  comparisons across multichannel float32 and unequal-length data, including
  all four batch measures. Checks covered retained records, template values,
  cached training matrices and recomputed transforms.

## Next experiment on Hydra

First build a small transform-only driver that can replay identical candidate
descriptors. **Equal seeds across these two classes do not imply equal draws.**
The generator, tie handling, rounding and selection rules differ. Separate the
cost of scoring identical candidates from end-to-end fits and report retained
widths. The original proposal calls the historical aeon reference R0 and
describes a proposed R1. Record the actual class and revision for every run.

1. Check distances by exhaustive enumeration and scores against legal split
   points. Check serial versus parallel winners, cached outputs, flat windows,
   duplicate labels, ragged cases and pickling.
2. Time cold compilation separately from warm `fit`, `fit_transform` and
   held-out `transform`. Pilot the four H1 workloads at one worker, then use
   available worker counts from 1, 2, 4, 8, 16 and 32. Record CPU affinity,
   elapsed time, peak memory and throughput. Keep other thread pools serial.
3. Compare quality measures on the same distance vectors. Later use a frozen
   dictionary to compare max response, proportion of positive values (PPV)
   and both together. Fit PPV thresholds only on training data. Then test
   dilation and optional normalisation. These are future experiments. No
   Hydra jobs have run for this transfer.

The ZIP's `research/` directory contains the full
`2026-12-13-shapelet-transform-hydra.md` proposal and the nine original
bug reports. Treat those as historical reproductions. The reports target
the pre-fix aeon code. They are separate from the package patch.

> This pull request includes code written with the assistance of AI.
> The code has **not yet been reviewed** by a human.
