# STC timing on hydra: notes

- `HYDRA_STC.md`, code `ajb/stc` at 5c3d0b07, aeon `276368489`, environment `stacking`. 8 fits at once on cores 24 to 31,
  18:39 on 30 December to 03:17 on 31 December 2026.
- **All 142 finished, none failed.** The score step lists the 62 Multiverse problems as missing, as expected.
- Checks first: 17 tests passed, with the `kneepad` environment (same main versions), as `stacking` has no pytest. The try
  on Coffee and ItalyPowerDemand gave the expected accuracies within 0.002, with times and both peaks above zero.
- It was started by a script that waited for KneE-PAD to end, then for load below 2 with 150 GB available. Load at the start
  0.11. No job of ours ran beside it, and 166 GB or more stayed available. Load during the night was not recorded.

Hours of one core on UCR, and largest peak GB (fit or predict). The other three are from `timing.csv`, on the same machine
with 8 at once, on 28 December.

| | 142: fit | predict | both | GB | 112: fit | predict | both | GB | 30: fit | predict | both | GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| STC | 24.33 | 1.13 | 25.46 | 2.2 | 6.40 | 0.54 | 6.94 | 2.2 | 17.93 | 0.60 | 18.52 | 0.5 |
| STRIDER | 0.53 | 0.10 | 0.63 | 1.3 | 0.30 | 0.08 | 0.39 | 1.3 | 0.23 | 0.02 | 0.25 | 0.6 |
| RDST | 0.37 | 0.40 | 0.77 | 10.0 | 0.23 | 0.31 | 0.54 | 10.0 | 0.14 | 0.10 | 0.24 | 2.6 |
| MR-Hydra | 0.60 | 0.72 | 1.32 | 16.4 | 0.36 | 0.53 | 0.90 | 16.4 | 0.24 | 0.18 | 0.42 | 5.6 |

- KeplerLightCurves is 8.4 of STC's 24.3 fit hours, and AsphaltRegularityUni_eq 4.7. Without KeplerLightCurves the fit total is 15.9.
- The largest STC peak, 2.16 GB, is on Crop, in prediction. Its largest fit peak is 0.72 GB, also on Crop.
- Prediction files and logs stay on hydra in `/local/ajb2u23/Results/Classification/stc-timing`.
