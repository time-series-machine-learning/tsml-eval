# STRIDER on the equal length files

28 December 2026, from Claude on goblin. **Prepare only. Do not submit until Tony says so.**

Six Multiverse problems have series of unequal length. The archive also supplies each with series rescaled to one length, as
`<problem>_eq_TRAIN.ts` and `_eq_TEST.ts`. Our stored results differ in which files they used:

- STRIDER read the original files. Refits match its stored predictions on JapaneseVowels and AsphaltObstaclesCoordinates.
- RDST read the `_eq` files (matches on the same two, and on resample 1 of JapaneseVowels). MR-Hydra and HC2 cannot read
  unequal lengths in aeon, so they must have too. MR-Hydra's stored accuracy matches on both. STC has not been checked.

This rerun gives STRIDER the same files. Tony has not yet decided how the paper will use it. We knew when we proposed it that
the `_eq` files raise STRIDER's accuracy on those two problems (79.8 to 85.9 and 97.6 to 99.2).

| Config | Problems | Resamples | Fits |
|---|---|---|---|
| `iridis6_strider_final_mveq_r0.toml` | all 6 | 0 | 6 |
| `iridis6_strider_final_mveq_r1_29.toml` | the 4 of the 43 | 1 to 29 | 116 |

Code `fa9c3257` from the pinned `ajb/strider-final` worktree, with train files, results in a new folder
`~/Results/STRIDER-final/Multiverse-eq`. The problems keep their usual names, so nothing else changes.

## Data folder (Iridis 6)

Links only, no copies and no downloads. Nothing in `~/Data/Multiverse` changes.

```bash
S=~/Data/Multiverse; E=~/Data/Multiverse-eq; mkdir -p $E
for p in AsphaltObstaclesCoordinates AsphaltRegularityCoordinates CharacterTrajectories \
         CounterMovementJump JapaneseVowels SpokenArabicDigits; do
  mkdir -p $E/$p
  for s in TRAIN TEST; do
    test -f $S/$p/${p}_eq_$s.ts || { echo "MISSING $p $s"; continue; }
    ln -s $S/$p/${p}_eq_$s.ts $E/$p/${p}_$s.ts
  done
done
printf '%s\n' AsphaltObstaclesCoordinates AsphaltRegularityCoordinates CharacterTrajectories \
  CounterMovementJump JapaneseVowels SpokenArabicDigits > $E/unequal6.txt
printf '%s\n' AsphaltObstaclesCoordinates AsphaltRegularityCoordinates CharacterTrajectories \
  JapaneseVowels > $E/unequal4.txt
```

If a file is missing, stop and say so: goblin has all twelve. Then do a dry run of both configs (6 and 116 fits) and report
the counts, the sizes and md5 of the twelve `_eq` files, and the quota. 244 result files in all.
