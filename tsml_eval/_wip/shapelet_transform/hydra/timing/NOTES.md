# Timing on hydra: notes

- Code `ajb/stc` at `614a6259`; aeon `276368489`; environment `stacking` (torch 2.14.1, already there). 8 fits at once on
  cores 24 to 31, 11:37 to 15:30 on 28 December 2026 (3 h 53 min). Load 0.2 and 169 GB available at the start; the
  lowest available during the run was 91 GB. Nothing else heavy ran: another user had an idle Claude session.
- Checks first: 9 tests passed (`-o addopts=""`); the try on Coffee and RacketSports finished all 6 fits with times and
  both peaks above zero, and STRIDER gave 1.0 and 0.875, as in the ablation. First run of the pinning and the memory
  readings on Linux: they work, and the fit and predict peaks differ, so the reset works.
- **All 612 finished.** 584 in the first run; 28 failed there from two gaps in `timing.py`, not the models, and were
  rerun on 29 December, 19:38 to 19:50, with the machine quiet (load 0.2), same code, cores and settings
  (`run_fix.sh`, `rerun.txt`). `timing.py` was not changed; the rerun reads a folder that gives these problems the
  `_eq` or `_nmv` versions under their usual names, so the rows keep the usual problem names:
  - Unequal length, 6 problems, all three methods (18 fits), now on `_eq`: AsphaltObstaclesCoordinates,
    AsphaltRegularityCoordinates, CharacterTrajectories, CounterMovementJump, JapaneseVowels, SpokenArabicDigits. The
    first run failed at the warm-up, line 90, which reads `X_train.shape[1]` of a list.
  - Missing values, 5 problems, RDST and MR-Hydra (10 fits), now on `_nmv`: BeijingPM10Quality_disc,
    BeijingPM25Quality_disc, BenzeneConcentration_disc, HouseholdPowerConsumption1_disc and 2_disc. aeon refuses missing
    values for these two. **STRIDER's 5 fits on these are from the first run, on the original data with its own
    interpolation**, so on these 5 the methods did not see the same data.
  - The `_eq` and `_nmv` files are those already in hydra's Multiverse folder. `aeon.datasets.load_classification` with
    `load_equal_length` / `load_no_missing` downloads the same files from Zenodo for 10 of the 11. **Not for
    BenzeneConcentration_disc: Zenodo's version, original and `_nmv`, has 7 channels; hydra's (and so goblin's and the
    clusters', which STRIDER used) has 8.** The rerun used hydra's 8-channel `_nmv`.
  - Logs of the failed first attempts are in `logs_first_run` on hydra.
- Another user's job (arb1g19, 63 processes) filled every core on 28 December from about 17:40; the rerun waited until
  it had stopped using the CPU. It did not overlap the first run, which ended at 15:30.
- STRIDER's predictions match the ablation's on all 198 problems both have. Its fit times are a median 0.75 of the
  ablation's (8 at once against 32).
- The memory share is first come, first served, so a large fit at the head of the queue holds the others back: early on,
  only 2 of the 8 places ran for some time while MR-Hydra on BIDMC32 waited for room. Each fit's own time is not affected.
- Longest fit 68 minutes (RDST, FordChallenge); largest peak 59.5 GB (MR-Hydra, FordChallenge).
- Prediction files and logs stay on hydra in `/local/ajb2u23/Results/Classification/strider-timing`.
