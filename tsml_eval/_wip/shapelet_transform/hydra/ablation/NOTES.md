# STRIDER 1.0 ablation on hydra: notes

- Code `ajb/stc` at `bb14dc90`; aeon `276368489`; Python 3.12, environment `stacking`, `NUMBA_NUM_THREADS=1`.
- 32 fits at once, 16:44 to 21:00 on 27 December 2026 (4 h 16 min); 59 core hours of fit and predict.
  Nothing else heavy ran on the machine during the run.
- 2,819 of 2,819 fits finished, none failed; `score` reports none missing. No fit log has a warning or error.
- Data: UCR 142 from `UCR142.zip` (Tony's copy); the 112 problems also in hydra's older UCR folder are
  byte-identical. Multiverse 66 from hydra's own folder. Within each collection and problem, `labels_md5` is the
  same for every arm.
- The brief's checks passed first: 75 tests (pytest run with `-o addopts=""`, as the environment lacks the timeout,
  xdist and rerun plugins), and the control gave 1.0 on Coffee and 0.875 on RacketSports.
- Odd only in small ways: the longest fit was 66 minutes (AllNorm, AustraliaRainfall_disc), a little over the hour
  the brief expected; the largest peak memory was 4.3 GB (NoDilation, STEW).
- Prediction files and logs stay on hydra in `/local/ajb2u23/Results/Classification/strider-ablation`.
