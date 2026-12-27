# STRIDER CPU threads on hydra (HYDRA_THREADS.md)

Xeon w7-3565X, 32 cores / 64 CPUs, 187 GB. tsml-eval 7e787be2 (threads.csv) and local prototype ba16df92 (threads_dev.csv, not pushed); aeon 276368489. Original split, 3 repeats, medians. Runs 27 Dec 01:31-03:16 and 03:16-04:56 UTC. Details in machine_*.txt.

same_model is True on all 252 rows, and both code versions give the same model hash on every problem.

## threads: fit seconds and speed-up over one thread

| problem | fit 1 (s) | fastest (s) | fewest threads within 10% | x2 | x4 | x8 | x16 | x32 | x64 | transform x32 | forest x32 | ridge x32 | test 1 (s) | test 32 (s) | GB 1 | GB 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FordA | 53.9 | 5.1 | 32 | 1.8 | 3.3 | 5.6 | 7.7 | 10.5 | 9.4 | 9.5 | 17.4 | 2.9 | 3.5 | 0.67 | 0.63 | 0.78 |
| ElectricDevices | 113.9 | 8.1 | 32 | 1.9 | 3.6 | 6.5 | 10.3 | 14.1 | 12.3 | 5.9 | 21.9 | 3.0 | 6.2 | 2.45 | 0.86 | 1.36 |
| Crop | 104.8 | 8.7 | 32 | 1.9 | 3.6 | 6.3 | 9.5 | 12.1 | 11.5 | 3.2 | 21.7 | 3.1 | 11.0 | 3.88 | 1.18 | 1.55 |
| StarLightCurves | 38.3 | 3.6 | 32 | 1.7 | 3.1 | 5.1 | 7.5 | 10.4 | 10.5 | 11.5 | 8.4 | 0.9 | 39.5 | 4.44 | 0.6 | 1.35 |
| FaceDetection | 99.5 | 10.6 | 32 | 1.9 | 3.3 | 5.6 | 8.1 | 9.4 | 9.1 | 3.9 | 21.1 | 3.3 | 6.6 | 2.41 | 3.27 | 3.28 |
| EigenWorms | 275.1 | 13.1 | 64 | 1.9 | 3.5 | 6.5 | 11.1 | 17.8 | 21.0 | 18.3 | 1.7 | 0.7 | 42.6 | 3.19 | 1.22 | 1.32 |

## threads_dev: fit seconds and speed-up over one thread

| problem | fit 1 (s) | fastest (s) | fewest threads within 10% | x2 | x4 | x8 | x16 | x32 | x64 | transform x32 | forest x32 | ridge x32 | test 1 (s) | test 32 (s) | GB 1 | GB 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FordA | 53.3 | 4.2 | 32 | 1.8 | 3.4 | 5.9 | 8.8 | 12.5 | 11.7 | 12.1 | 21.9 | 2.7 | 3.4 | 0.31 | 0.64 | 0.96 |
| ElectricDevices | 113.4 | 7.2 | 32 | 1.9 | 3.7 | 6.7 | 10.9 | 15.7 | 15.7 | 8.8 | 23.3 | 3.1 | 6.1 | 0.48 | 0.86 | 1.34 |
| Crop | 104.6 | 7.5 | 32 | 1.9 | 3.6 | 6.6 | 10.0 | 14.0 | 13.8 | 7.1 | 23.2 | 3.1 | 10.8 | 1.09 | 1.18 | 1.61 |
| StarLightCurves | 38.3 | 3.3 | 32 | 1.7 | 3.2 | 5.3 | 7.9 | 11.2 | 11.6 | 11.6 | 13.9 | 1.0 | 39.2 | 1.93 | 0.6 | 1.07 |
| FaceDetection | 97.7 | 8.3 | 32 | 1.9 | 3.4 | 5.8 | 8.8 | 11.8 | 11.7 | 5.9 | 23.2 | 3.3 | 6.7 | 0.74 | 2.99 | 3.01 |
| EigenWorms | 273.1 | 12.8 | 64 | 1.9 | 3.5 | 6.5 | 11.1 | 17.9 | 21.3 | 18.1 | 3.2 | 0.7 | 42.4 | 3.2 | 1.17 | 1.3 |

## Findings

- 32 threads is the sweet spot: fit 9-18x faster (original code). 64 (hyper-threads) adds nothing except on EigenWorms.
- Forest scales well (17-22x at 32) where there are many cases; little on EigenWorms (128 cases).
- Ridge stops at about 3x (BLAS) and gets slower with threads on 1,000 cases or fewer (StarLightCurves 0.9x, EigenWorms 0.7x at 32).
- Transform fit is the limit on many short series: 3.2x (Crop), 3.9x (FaceDetection), 5.9x (ElectricDevices) at 32, worse than at 16 for Crop. Long series scale (StarLightCurves 11.5x, EigenWorms 18x). Consistent with candidates split too finely between threads, each recomputing shared window statistics.
- Original code: test transform gets slower from 16 to 32 threads on ElectricDevices and Crop (uneven blocks). Prototype fixes it (ElectricDevices test 2.45 s -> 0.48 s at 32).
- Prototype: fit 1.1-1.3x faster at 32-64 threads, same model; forest up to 2.4x (EigenWorms, 64 threads); test transform up to 4.9x.
- Odd: the first FordA rows of each study ran with load up to 26, the decaying load average of our own previous run; FordA repeats differ by up to 22% at 2 and 32 threads. Nothing else was running. No single-thread row over 10 minutes (longest 275 s).
