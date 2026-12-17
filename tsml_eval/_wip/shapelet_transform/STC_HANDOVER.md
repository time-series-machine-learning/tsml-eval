# STC research handover for Claude or Gemini

**17 December 2026 · Tony · tsml-eval · branch `ajb/stc`**

## Start here

Tony is developing a supervised shapelet transform and classifier for aeon. The immediate question is why the new STC loses to RDST on many short multiclass problems. The Universe project supplies runners and reference results. Leave its experiments alone.

**The current experiments are already scheduled. Check progress before submitting anything.** Tony wants the ranked minimum-100 study to finish first, then the random-fill study, then a discussion of a multiclass distance measure. Do not start that third stage yet. Keep ShapesAll in the study. Use the term *collections*, report concisely and respect Tony's request to omit the standard assistance message.

### Snapshot at 09:45 UTC, 17 December

| Study | Verified state | What happens next |
|---|---|---|
| Ranked 100 per class, split 0 | 44/61 verified, 36 UCR and 8 Multiverse. All 17 outstanding tasks running | Let both controllers finish. ShapesAll is among the 17. |
| Random fill, split 0 | 0/150 started. HALI job `5447338` waiting on ranked arrays | `after_floor.sh` runs `after_floor.py`. It checks all 61 results, writes `~/Results/STC/Floor100-r0-paired.csv` and starts both fill controllers. |
| Missing UCR RDST resamples | 10/560 files, 11 running, 539 pending | Job `5447286` waits to assemble the 32-dataset comparison. |
| STC-BinaryF baseline | Local snapshot shows all 30 test resamples and split-0 train estimates for 168 datasets | Reuse for paired comparisons and eventual HC2 work. |

Job IDs and counts age quickly. The two dependency jobs are independent. Finishing RDST is not a prerequisite for random fill. Previously paused dilation jobs may show `JobHeldUser`. Leave those, Universe, EEG and anyone else's jobs alone.

## Check HALI safely

From the UEA network, in PowerShell, use `ssh ajb@hali.uea.ac.uk`. Run the following **on HALI**. Non-interactive SSH needs the profile for Slurm. Use the explicit Python path. The commands below do not submit tasks.

```bash
source /etc/profile >/dev/null
py="$HOME/.conda/envs/tsml-eval/bin/python"
pkg=tsml_eval/_wip/shapelet_transform
cd "$HOME/Code/tsml-eval-stc-fill-r0/$pkg"
date -u
squeue -u ajb -h -o '%i %j %T %r' | grep -E 'after-floor|paired32|supervisor-stc-(floor|fill|rdst)'
squeue -u ajb -rh -o '%j:%T' | grep -E '^tsml-stc-(floor|fill|rdst)-' | sed -E 's/^tsml-stc-(floor|fill|rdst)-(ucr|mv|8|12)-.*:/\1-\2:/' | sort | uniq -c
"$py" after_floor.py
for d in Floor100-{UCR,Multiverse}-r0 RandomFill-{UCR,Multiverse}-r0 RDST-Many-UCR; do
    printf '%s ' "$d"
    find "$HOME/Results/STC/$d" -name 'testResample*.csv' 2>/dev/null | wc -l
done
```

`after_floor.py` without `--launch` is a read-only check. Exit 75 means missing files. The scheduled job rechecks missing files every 15 minutes for up to 96 retries. A mismatched baseline, revision or STOP file prevents launch. Check `after-floor-*.log` in the fill package directory and `~/tsml-slurm/<experiment>/report.txt`, `supervisor/` and `logs/`. Check `sacct -j 5447338,5447286 --format=JobID,JobName,State,ExitCode` if jobs leave the queue. A Slurm job completing alone does not prove that its outputs passed validation.

Each checkout below lives under `~/Code/`. Run `"$py" hali.py status <config>` from that checkout's `$pkg` directory. Use the actual filename with `mv` or `ucr`. Inspect a failed launch before retrying. `hali.py start` can clear a STOP file. Do not duplicate a running controller or restart an intentionally stopped study.

| HALI checkout | Config in package | Experiment names |
|---|---|---|
| `tsml-eval-stc-floor-r0` | `hali_floor_mv.toml`, `hali_floor_ucr.toml` | `stc-floor-{mv,ucr}-r0` |
| `tsml-eval-stc-fill-r0` | `hali_fill_mv.toml`, `hali_fill_ucr.toml` | `stc-fill-{mv,ucr}-r0` |
| `tsml-eval-stc-rdst-many` | `hali_rdst_8.toml`, `hali_rdst_12.toml` | `stc-rdst-8`, `stc-rdst-12` |

The adapter `hali.py` uses `~/Code/tsml-eval-fire/_tsml_research_resources/slurm/tsml_slurm.py`. Do not switch the main HALI checkout `~/Code/tsml-eval`. The active studies use isolated pinned worktrees. Local commits were deployed by verified git bundles. Do not assume they are on GitHub. For future studies use a new worktree, pin aeon, use a fresh output directory and inspect a dry run before submission. The older `HANDOVER.md` describes a transfer that is already complete. The root `UNIVERSE_HANDOVER.md` gives cluster background.

## What is being compared

**STC-BinaryF** means our experimental `STC-Rank-BinaryF`, distinct from original aeon STC. Its 10,000 proposals cycle through training cases. Choose one channel, a random start, typically 11 sampled points, RDST-style dilation and 80% normalisation. Extract MAX dot product and PPV with a calibrated threshold. Rank by the better one-vs-rest Binary F against the source class. No overlap removal. Retain up to `floor(min(10 × n_train, 1000) / C)` per class on these datasets, then remove exact duplicate templates. Fit the original 200-tree Rotation Forest. The latest 30-resample comparison uses this baseline throughout.

**Ranked floor** preserves every baseline shapelet and adds the highest-scoring unused distinct proposals to reach 100 per source class where possible. This can exceed 1,000. ShapesAll has 60 classes and 600 training cases. Its original split-0 dictionary has 16 per class, 960 total. The target is 6,000. The 61 selected datasets are the only ones where the baseline counts could leave a class below 100. The other 107 retain baseline predictions.

**Random fill** preserves the same supervised core. Randomly fill deficient classes to 100, then fill remaining places globally to reach **max(100 × C, 1000)**. Skip exact duplicates and candidates constant in both features. Selection uses an independent random permutation. Both studies can draw extra candidates if the original pool is exhausted. Record shortfalls. The fill lists include all 61 ranked datasets plus 89 others, giving 118 UCR and 32 Multiverse. Reuse baseline predictions for the remaining 18. For fewer than ten classes the two studies can differ in width as well as selection method.

## Results and analysis

The active results are on HALI. Under `~/Results/STC/` use the directory and estimator below, followed by `/ShapeletBased/<estimator>/Predictions/<dataset>/testResample<r>.csv`. Substitute `UCR` or `Multiverse` for the collection.

| Directory | Estimator |
|---|---|
| `BinaryF-<collection>-r0-29` | `STC-Rank-BinaryF` |
| `Floor100-<collection>-r0` | `STC-BinaryF-Min100` |
| `RandomFill-<collection>-r0` | `STC-BinaryF-RandomFill` |
| `RDST-Many-UCR` and `Dilation-r1-29` | `RDST` |

1. For both new studies report split 0, first on the 61 common reruns and separately on the 32 datasets with at least ten classes. Include the 22 with minimum training length below 500, the ten longer ones, UCR, Multiverse and the full retained collections. Account for unchanged baselines explicitly. The 168 retained datasets comprise 126 UCR and 42 Multiverse. The standard UCR subset has 100 of 112 after exclusions. Exclude PigAirwayPressure, PigArtPressure and PigCVP, plus previously excluded slow datasets, including ElectricDevices. Use `snapshot17.csv` for membership.
2. Read header, JSON metadata, then accuracy as the first number in line 3. Recompute from true/predicted labels below. Match ordered labels, seeds, proposal hashes and original dictionary/threshold hashes. Check `retained_per_class`, `extra_draws_per_class`, `shortfall_per_class` and random-fill `shortfall_total`. Compare actual widths. Report win/tie/loss and mean paired accuracy differences in percentage points, with sign explicit. For runtime use `fit_s + predict_s` and peak RSS in MiB on measured reruns only. Average resamples within each dataset before combining datasets.
3. For the RDST comparison, `~/Results/STC/RDST-Many-UCR/paired32.py` combines 400 preverified pairs with the 560 new files. The original pairs use UCR split 0 from `D:/Results/Universe/UCR`, UCR reruns 1–7 or 1–11 and 30 Multiverse resamples from `D:/Results/Multiverse`. The new tasks cover 23 × 22 and 3 × 18 splits. Check `multiclass_accuracy_30.csv` and `multiclass_splits_30.csv` in that HALI directory. If the dependent report ran before retries completed, rerun `"$py" paired32.py --complete` there once all 560 are present. Require 960 matched pairs. Local `STC-RDST-32.csv` is interim and includes published UCR reference scores identified by source. Never substitute those for the final paired run.

## Findings to carry forward

- On the first 400 matching pairs, weighted equally by dataset, RDST led STC-BinaryF by 2.25 points across 32 multiclass problems. Under 500 points RDST won 18/22 with a 3.42-point lead. On the ten longer problems STC averaged 0.32 points ahead. Length 500 is exploratory. Related datasets share characteristics. Focus on Handwriting, WordSynonyms, FiftyWords, Cricket X/Y/Z, Libras, FacesUCR and ShapesAll. Keep Adiac as a counterexample.
- Handwriting has 26 classes, three channels and 150 training cases. The 30-resample RDST and STC-BinaryF means are 56.65% and 42.95%. The ranked floor improved STC by 2.71 points **on split 0 only**, reaching 2,600 from 984 with 22 extra proposals. No conclusion yet about the entire study.
- On Handwriting training data, Ridge gave all 10,000 RDST templates nonzero weight. Ranking summed squared standardised coefficients across features and classes is a diagnostic. Of its top 1,000, a Binary F proxy kept 266/651 strongest for the source class and 22/349 strongest for another class. RDST uses multichannel distance, location and count. The proxy scored distance and count. A separate exact STC audit used single-channel MAX and PPV. Five-fold training-only STC with Ridge gave 54.00% baseline, 53.33% ranked and 53.47% random fill. These small differences are inconclusive.
- Rotation Forest variant B, MatchedRotF, sampled PCA rows uniformly with matched sample sizes. It gained only 0.045 points overall and 0.021 on the 32. Keep B for future simplification. Shapelet selection is the working hypothesis. After reviewing both fills, clarify the proposed multiclass distance measure with Tony. Distinguish changing the matching distance from changing how class labels score a candidate. Prior multiclass ANOVA is a separate experiment. Defer further sampling, GPU and HC2 work.

## Local files and reproducibility

`C:/Code/tsml-eval` on `ajb/stc`. Experiment revisions are `a5a5d71d` ranked, `67c667ab` RDST completion and `4fece55d` random fill. The local `ROTATION_FOREST.md` decision note was uncommitted at handover. Preserve it. Pinned aeon is `276368489fb26369ff38ce7195ac449e3053bc48` in `~/Code/aeon-head` on HALI.

- In `tsml_eval/_wip/shapelet_transform/` read `CLASS_FLOOR.md`, `ROTATION_FOREST.md` and `BINARYF_RDST.md`. Earlier figures may include three Pig datasets. Code entry points are `compare.py`, `confirmation.py`, `pooling.py`, `_class_floor.py`, `_shapelet_quality.py` and `_batch_shapelet_transform.py`.
- Local work lives in `local/stc-binaryf-20261216/`. See `snapshot17.csv` (collection `c`, dataset `d`, train `N`, test `n`, classes `K`, shortest length `L`, retained `k`, standard flag `std`), `STC-RDST-32.csv`, `paired32_input.csv` and `handwriting/`. Read the snapshot with Python because PowerShell Import-Csv treats N and n as duplicate names.
- The accompanying ZIP is a reference snapshot. It includes code, notes and selected analysis files. Use the working checkout to run experiments. Raw data, fitted matrices, credentials and environments are excluded.

```powershell
Set-Location C:\Code\tsml-eval
git status -sb
git log -3 --oneline
$env:PYTHONPATH = (Resolve-Path local/aeon-276368489).Path
$env:PYTHONNOUSERSITE = '1'
$env:NUMBA_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
.\venv\Scripts\python.exe -m pytest -p no:cacheprovider -p no:randomly -o addopts= --noconftest -q tsml_eval/_wip/shapelet_transform/tests --basetemp="local/stc-tests-$(Get-Date -Format yyyyMMddHHmmss)"
```

The suite passed 194 tests during preparation. After the final metadata adjustment the nine floor and random-fill tests passed again.
