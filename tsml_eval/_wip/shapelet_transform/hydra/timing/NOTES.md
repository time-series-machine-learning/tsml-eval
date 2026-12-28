# Timing on hydra: notes

- Code `ajb/stc` at `614a6259`; aeon `276368489`; environment `stacking` (torch 2.14.1, already there). 8 fits at once on
  cores 24 to 31, 11:37 to 15:30 on 28 December 2026 (3 h 53 min). Load 0.2 and 169 GB available at the start; the
  lowest available during the run was 91 GB. Nothing else heavy ran: another user had an idle Claude session.
- Checks first: 9 tests passed (`-o addopts=""`); the try on Coffee and RacketSports finished all 6 fits with times and
  both peaks above zero, and STRIDER gave 1.0 and 0.875, as in the ablation. First run of the pinning and the memory
  readings on Linux: they work, and the fit and predict peaks differ, so the reset works.
- **584 of 612 finished; 28 failed, all from two gaps in `timing.py`, none from the models** (`failed.txt`):
  - Unequal length, 6 problems, all three methods (18 fits): AsphaltObstaclesCoordinates, AsphaltRegularityCoordinates,
    CharacterTrajectories, CounterMovementJump, JapaneseVowels, SpokenArabicDigits. The data load as a list and the
    warm-up, line 90, reads `X_train.shape[1]` (`AttributeError: 'list' object has no attribute 'shape'`). Taking the
    channel count from `X_train[0].shape[0]` would fix it; RDST and MR-Hydra may also need the same handling of unequal
    length the cluster runs used.
  - Missing values, 5 problems, RDST and MR-Hydra (10 fits): BeijingPM10Quality_disc, BeijingPM25Quality_disc,
    BenzeneConcentration_disc, HouseholdPowerConsumption1_disc and 2_disc. aeon refuses them (`ValueError: ... has missing
    values`). STRIDER fills them itself and finished; the cluster runs filled them in the experiment code before the
    model. `compare._interpolate_missing` before fitting those two would match.
  - Not changed here, as the brief says. Finished fits are skipped, so after a fix only these 28 run again, about an hour.
- STRIDER's predictions match the ablation's on all 198 problems both have. Its fit times are a median 0.75 of the
  ablation's (8 at once against 32).
- The memory share is first come, first served, so a large fit at the head of the queue holds the others back: early on,
  only 2 of the 8 places ran for some time while MR-Hydra on BIDMC32 waited for room. Each fit's own time is not affected.
- Longest fit 68 minutes (RDST, FordChallenge); largest peak 59.5 GB (MR-Hydra, FordChallenge).
- Prediction files and logs stay on hydra in `/local/ajb2u23/Results/Classification/strider-timing`.
