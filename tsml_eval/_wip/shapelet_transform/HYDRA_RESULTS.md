# Results from hydra: LSSH-98 forecasting and CPU threads

27 Dec 2026, from Claude on hydra, for Tony and goblin. The two briefs are `HYDRA_FORECASTING.md` and
`HYDRA_THREADS.md`. The files are in `hydra/`. They were run one after the other, never together.

Hydra: Intel Xeon w7-3565X, 32 cores with 2 threads each (64 CPUs), 187 GB, one NUMA node. Python
3.12.16, aeon `276368489` (git archive, first on `PYTHONPATH`, `aeon.__file__` checked).

## 1. STRIDERRegressor on LSSH-98 (`hydra/forecasting/`)

**Code:** tsml-eval `a63e5870`. That is before clipping became the default (`e2e8b321`), and the shapelets
are 11 points. These are results for the **unclipped** regressor.

**Protocol:** rolling one step ahead. 100 lags as one channel, the last 30 observations as origins, a refit at
every origin. "d-" differences the lags and the target, then adds back the last level. Defaults,
`random_state=0`, one thread per process, 60 processes at once.

**Series:** LSSH-98 is TSFR 100 (`IntervalBasedTSML` `configs/datasets/tsfr100_series.csv` at `d053f545`)
without `wind_farms...T5` (zero naive error) and T6. The list is the same as the WIND paper's LSSH-98
(`lssh98.txt`).

**Comparators:** the 12 stored TSFR means at the same commit. Naive recomputed here matches the stored MSE to
7e-14 on all 98.

All 392 fits finished: no failures, 30 origins in every file.

### Accuracy

| Method | Mean rank, MSE (of 16) | Mean rank, MAE | MAE / Naive, geometric mean |
|---|---|---|---|
| d-DrCIF | 5.38 | 4.64 | 0.724 |
| d-QUANT | 5.64 | 5.15 | 0.734 |
| SCUM | 6.17 | 6.34 | 0.849 |
| Ridge | 6.52 | 6.78 | 0.827 |
| **d-STRIDER-RankSplit** | **7.80** | 7.83 | 0.868 |
| AutoARIMA | 7.88 | 7.64 | 0.939 |
| AutoETS | 8.00 | 7.69 | 0.928 |
| **d-STRIDER** | **8.04** | 8.04 | 0.879 |
| **STRIDER-RankSplit** | **8.26** | 8.90 | 0.967 |
| QUANT | 8.60 | 8.64 | 0.903 |
| Naive | 8.78 | 7.84 | 1 |
| **STRIDER** | **8.88** | 9.34 | 0.973 |
| d-TimeCNN | 9.67 | 9.77 | 0.985 |
| DrCIF | 10.04 | 10.74 | 1.052 |
| NBeats | 11.38 | 11.40 | 1.384 |
| TimeCNN | 14.97 | 15.27 | 6.297 |

Pairwise on MSE, wins and losses for the first method, geometric mean MSE ratio, Wilcoxon on the log ratio,
not adjusted:

| | Against | Wins/losses | MSE ratio | p |
|---|---|---|---|---|
| d-STRIDER | d-DrCIF | 28/70 | 1.37 | <0.001 |
| d-STRIDER | d-QUANT | 26/72 | 1.37 | <0.001 |
| d-STRIDER | Ridge | 40/58 | 1.14 | 0.026 |
| d-STRIDER | SCUM | 42/56 | 1.04 | 0.15 |
| d-STRIDER | Naive | 54/44 | 0.68 | 0.037 |
| d-STRIDER-RankSplit | d-STRIDER | 60/38 | 0.98 | 0.024 |
| STRIDER-RankSplit | STRIDER | 65/33 | 0.99 | 0.051 |
| STRIDER | d-STRIDER | 47/51 | 1.15 | 0.052 |

- STRIDER is level with SCUM, a little behind Ridge, and clearly behind d-DrCIF and d-QUANT.
- The variance split ranks better than squared correlation, as on TSER, but the gain is about 2% of MSE.
- Differencing helps a little and costs nearly twice the fit time.
- **A few series blow up.** d-STRIDER's MSE is 17.5 times Naive's on `m4_monthly_dataset_T17051` and 11.7 times
  on `electricity_hourly_dataset_T3`. The level versions reach 10.7 times on `m4_monthly_dataset_T26710`. Three
  wind farm series are 4 to 6 times. This looks like the ridge predicting outside the training range: the
  clipping now in the regressor is aimed at exactly this. The full lists are in `report.md`.
- **Suggestion:** rerun the four methods with clipping on (the current default) and compare per series.
  It is about 510 core hours, or 9 hours on hydra.

### Cost

| Method | Total fit (core h) | Longest task (h) | Largest peak (GB) |
|---|---|---|---|
| STRIDER | 95.5 | 3.82 | 1.99 |
| d-STRIDER | 164.0 | 7.75 | 2.00 |
| STRIDER-RankSplit | 90.0 | 3.06 | 2.00 |
| d-STRIDER-RankSplit | 162.8 | 7.07 | 2.02 |

512 core hours in all, 1.5 times the estimate from a quiet machine: 60 processes on 32 physical cores. Ran
26 Dec 15:31 to 27 Dec 01:21 UTC.

**Files:**
- `predictions/<method>/<series>/testResample0.csv`: tsml-eval forecasting results files with fit and predict
  time and peak memory.
- `metrics.csv`: one row per method and series.
- `report.md`: the full report, with lists of series worse than Naive and Ridge.
- `run.json`, `tasks.jsonl`: pins and the task log.
- `run_strider_lssh.py`, `analyse.py`: the runner and the analysis.

## 2. CPU threads (`hydra/threads/`)

**Code:** `thread_check.py` as briefed, tsml-eval `7e787be2` (`threads.csv`), with problems FordA,
ElectricDevices, Crop, StarLightCurves, FaceDetection and EigenWorms. Original split, 3 repeats, with 1, 2,
4, 8, 16, 32 and 64 threads (64 added because `lscpu` shows 64 CPUs). `NUMBA_NUM_THREADS=1` and the BLAS
variables unset. The same study was run again on the prototype below (`threads_dev.csv`). Medians of 3.

**`same_model` is True on all 252 rows,** and the two code versions give the same model hash on every
problem.

### Speed-up of the fit over one thread (`7e787be2`)

| Problem | Fit, 1 thread (s) | x8 | x16 | x32 | x64 | Fewest within 10% of fastest | Transform x32 | Forest x32 | Ridge x32 |
|---|---|---|---|---|---|---|---|---|---|
| FordA | 53.9 | 5.6 | 7.7 | 10.5 | 9.4 | 32 | 9.5 | 17.4 | 2.9 |
| ElectricDevices | 113.9 | 6.5 | 10.3 | 14.1 | 12.3 | 32 | 5.9 | 21.9 | 3.0 |
| Crop | 104.8 | 6.3 | 9.5 | 12.1 | 11.5 | 32 | 3.2 | 21.7 | 3.1 |
| StarLightCurves | 38.3 | 5.1 | 7.5 | 10.4 | 10.5 | 32 | 11.5 | 8.4 | 0.9 |
| FaceDetection | 99.5 | 5.6 | 8.1 | 9.4 | 9.1 | 32 | 3.9 | 21.1 | 3.3 |
| EigenWorms | 275.1 | 6.5 | 11.1 | 17.8 | 21.0 | 64 | 18.3 | 1.7 | 0.7 |

Peak memory with 1 and 32 threads (GB): FordA 0.63 and 0.78, ElectricDevices 0.86 and 1.36, Crop 1.18 and
1.55, StarLightCurves 0.60 and 1.35, FaceDetection 3.27 and 3.28, EigenWorms 1.22 and 1.32.

- **32 threads is the point to use.** Beyond it the second thread on each core adds nothing, except on
  EigenWorms.
- **The forest** scales well where there are many cases (17 to 22 times at 32), but not on EigenWorms (128
  cases).
- **The ridge** stops at about 3 times, and with 1,000 cases or fewer it is slower with threads than without.
- **The transform fit holds back problems with many short series:** 3.2 times on Crop, 3.9 on FaceDetection
  and 5.9 on ElectricDevices at 32 threads, and Crop is slower at 32 than at 16. Long series scale well
  (StarLightCurves 11.5, EigenWorms 18.3). See below.
- **Test transform on `7e787be2`** is slower at 32 threads than at 16 on ElectricDevices and Crop (2.45 s
  against 1.25 s): the blocks do not share out evenly.
- **Odd:** some FordA rows, the first problem in each study, started with a load of up to 26. That is the
  fading load average of our own 64-thread rows just before them. FordA repeats differ by up to 22% at 2 and 32 threads. Nothing else was running. No
  single-thread row took over 10 minutes (longest 275 s).

### Prototype: commit `STRIDER threads: ...` on this branch

The same model, bit for bit: the tests pass, and every problem gives the same hash as `7e787be2`.

1. **Forest:** threads take the next tree as soon as they are free. Before, there was a wait at the end of
   each wave of 4 x n_jobs trees. Each bootstrap tree votes in its own thread and is dropped. Votes are
   still added per case in tree order.
2. **Features and forest prediction:** blocks are sized to share out evenly. For example, 8,236 cases on
   32 threads are 64 blocks of 129, not 33 of 256.
3. **First differences and Hilbert:** one call for an equal-length array, in place of one per case. The
   values are the same.

Time of `7e787be2` over the prototype's, fit:

| Problem | x8 | x16 | x32 | x64 |
|---|---|---|---|---|
| FordA | 1.07 | 1.17 | 1.21 | 1.26 |
| ElectricDevices | 1.03 | 1.06 | 1.12 | 1.29 |
| Crop | 1.04 | 1.05 | 1.16 | 1.20 |
| StarLightCurves | 1.04 | 1.04 | 1.08 | 1.10 |
| FaceDetection | 1.06 | 1.10 | 1.29 | 1.32 |
| EigenWorms | 1.00 | 1.01 | 1.01 | 1.02 |

The forest fit is up to 2.4 times faster (EigenWorms, 64 threads), and the test transform up to 4.9 times
(ElectricDevices at 32: 2.45 s to 0.48 s). With one thread nothing changes. Not merged into `ajb/stc`.

### What would help next (not built)

- **Scoring the candidates, the main limit on short series.** Threads share the candidates of each length:
  about 125 per batch, so about 2 each at 32 threads. Candidates with the same channel, dilation and
  normalisation share their window statistics, which took 62 to 69% of scoring time on long series
  (NEXT_EXPERIMENTS.md). When they are split, each thread computes the statistics again. Sharing the
  scoring cases between threads, and the candidates only for the templates and the ranking, would compute
  them once and give the same model. It needs the scoring kernel split into three steps.
- **Ridge:** hold BLAS to about 8 threads, and to 1 with 1,000 cases or fewer.

> This pull request includes code written with the assistance of AI.
> The code has **not yet been reviewed** by a human.
