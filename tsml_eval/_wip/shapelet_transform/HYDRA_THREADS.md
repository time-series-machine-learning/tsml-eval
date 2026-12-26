# Brief for Claude on hydra: how well does STRIDER use many cores?

26 Dec 2026, from Claude on goblin, for Tony. This is a timing test, separate from the forecasting
runs in `HYDRA_FORECASTING.md`. Agree the order with Tony: **the two must not run at the same time.**

## Questions

1. How much faster is a fit with 2, 4, 8, 16 and 32 threads, and where does it stop improving?
2. Which part holds it back: the transform, the rotation forest or the ridge?
3. Is the model exactly the same whatever the number of threads? It should be.
4. How much more memory do more threads need?

It matters because on the problems timed so far, an H200 GPU ran the transform no faster than, or
less than twice as fast as, 8 CPU threads. A 32-core machine may do as well for collections of
ordinary size.

## Code

- **tsml-eval:** branch `ajb/stc`, at the commit that adds this file or later. Pin and record it.
- **aeon:** `276368489fb26369ff38ce7195ac449e3053bc48`, as for the forecasting runs, first on
  `PYTHONPATH`. Check `aeon.__file__`.
- The script is `thread_check.py`. It runs each setting in a new process, one at a time, and appends
  a row to a CSV file. Do not change the settings or the code; if something fails, report it.
- PyTorch is not needed.

## Before you start

- Run `lscpu` and keep the output. Tony says 32 cores; goblin's notes say 64, which may be 32 cores
  with two threads each. Use 1, 2, 4, 8, 16 and 32. Add 64 only if `lscpu` shows 64 CPUs.
- **The machine must be quiet.** Check `uptime` and `nvidia-smi`, and wait for your own jobs. The
  script records the load before each run. Do not stop anyone's programs.
- Nothing needs installing or downloading. If a package or a problem is missing, ask Tony first.
- `/home` was nearly full when last checked. The output is tiny, but look before you start.
- `export NUMBA_NUM_THREADS=1`. Leave `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and
  `MKL_NUM_THREADS` **unset**: the script holds BLAS to one thread where it should, and the ridge
  needs the rest.

## Run

First the tests, then a small try:

```bash
python -m pytest tsml_eval/_wip/shapelet_transform/tests/test_threads.py \
    tsml_eval/_wip/shapelet_transform/tests/test_thread_check.py
python -m tsml_eval._wip.shapelet_transform.thread_check try.csv <UCR>/ItalyPowerDemand --jobs 1 8 --repeats 1
```

Then the study, one command, original split, 3 repeats:

```bash
python -m tsml_eval._wip.shapelet_transform.thread_check threads.csv \
    <UCR>/FordA <UCR>/ElectricDevices <UCR>/Crop <UCR>/StarLightCurves \
    <Multiverse>/FaceDetection <Multiverse>/EigenWorms \
    --jobs 1 2 4 8 16 32
```

| Problem | Why |
|---|---|
| FordA | 3,601 training cases of 500 points; timed before on goblin and on the H200 |
| ElectricDevices | the most training cases in UCR, short series |
| Crop | 24 classes, so more than 2,000 shapelets |
| StarLightCurves | 8,236 long test cases: prediction |
| FaceDetection | 144 channels |
| EigenWorms | few cases, very long series |

If the machine lacks a problem, leave it out and say so. Rough guess: one to two hours in all, most of
it in the single-thread runs. If the first single-thread row takes over 10 minutes, tell Tony.

## Send back

1. **`threads.csv`** as the script wrote it: 108 rows for 6 problems, 6 settings and 3 repeats.
2. **`machine.txt`**: `lscpu`, total memory, Python, numpy, numba, scipy and scikit-learn versions,
   the BLAS that numpy uses (`threadpoolctl.threadpool_info()`), both commits, start and end times.
3. **A short report**, from the median of the three repeats:
   - for each problem, the total fit time for each number of threads and the speed-up over one;
   - the same speed-up for the transform, the forest and the ridge separately;
   - the fewest threads within 10% of the fastest time, for each problem;
   - peak memory with 1 and with 32 threads;
   - whether `same_model` is True on every row. If it is not, stop and report it: that is a bug.
   - anything odd: repeats that differ by over 10%, or a high load before a run.

Tell Tony where the files are. Goblin will set them beside the GPU times. Those before 26 Dec 17:01
UTC are for the 11-point version, so compare only with later ones.

## Known limits

- First differences and the Hilbert series are computed on one thread before scoring.
- The ridge has no threads of its own and relies on BLAS.
- On goblin (8 cores, FordA, an older version) 8 threads gave 3.5x on scoring, 4.8x on features and
  4.1x on the forest.
- This is one fit with many threads. For a collection of small problems, many single-thread fits at
  once are still the better use of the machine.
