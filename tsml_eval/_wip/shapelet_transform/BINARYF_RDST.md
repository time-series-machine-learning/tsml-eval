# Where RDST beats MAX + PPV + Binary F

Exploratory split 0 comparison, 16 December 2026. All 171 ordered test
label sequences match. Accuracy differences are RDST minus Binary F in
percentage points, averaged equally across datasets. The RDST references
are Universe UCR on D and the HALI Multiverse split-zero rerun. Binary F
uses the verified split-zero files in the 30-resample study. The local
per-dataset table is in local/stc-binaryf-20261216/rdst-by-dataset.csv.

| Group | Datasets | RDST wins / ties / losses | Mean gap |
| --- | ---: | ---: | ---: |
| All | 171 | 79 / 17 / 75 | -0.13 |
| UCR | 129 | 60 / 12 / 57 | +0.05 |
| Retained standard UCR | 103 | 49 / 12 / 42 | +0.28 |
| Multiverse | 42 | 19 / 5 / 18 | -0.68 |
| Fewer than 100 training cases | 50 | 18 / 10 / 22 | +0.45 |
| At least 100 training cases | 121 | 61 / 7 / 53 | -0.37 |
| Length below 500, at least 10 classes | 22 | 17 / 0 / 5 | +3.03 |
| Length below 500, fewer than 10 classes | 92 | 44 / 10 / 38 | +0.10 |
| Length at least 500 | 57 | 18 / 7 / 32 | -1.72 |

Length is the shortest training series. The short multiclass group shows
+2.93 on 17 UCR and +3.39 on five Multiverse problems. Restricting it to
at least 100 train cases and 950 retained templates gives 14 RDST wins
in 17 and +3.22 points. The group includes related datasets. These cutoffs
were explored on split 0. Freeze them for resamples 1–29, average within
each dataset first, and check sensitivity to related datasets.

## Check on resamples 1–7

All 1,197 pairs matched on ordered test labels. Use the HALI UCR dilation
RDST runs and the Multiverse archive on D. Average the seven differences
per dataset before comparing. These splits reuse cases across resamples.

| Group | Datasets | RDST wins / ties / losses | Mean gap |
| --- | ---: | ---: | ---: |
| All | 171 | 101 / 5 / 65 | +0.42 |
| Fewer than 100 training cases | 50 | 29 / 3 / 18 | +0.98 |
| At least 100 training cases | 121 | 72 / 2 / 47 | +0.20 |
| Length below 500, at least 10 classes | 22 | 18 / 0 / 4 | +3.48 |
| Length below 500, fewer than 10 classes | 92 | 60 / 3 / 29 | +0.46 |
| Length at least 500 | 57 | 23 / 2 / 32 | -0.81 |

The short multiclass gap is +3.14 on UCR and +4.66 on Multiverse.
It remains +3.69 for the 17 with at least 100 training cases and 950
retained templates on split zero. Handwriting (+14.91), WordSynonyms
(+9.18) and FiftyWords (+7.94) are useful examples. Adiac (-7.01)
is a counterexample. The 37 datasets retaining fewer than 500 templates
on split zero show +0.93 versus +0.10 for the 112 retaining at least 950.
These associations cannot isolate the effect of topping up.

## Proposed top-up tests

1. For the 50 datasets below the 100-case cap threshold, preserve every
   supervised shapelet and fill to 1,000 unique templates from the unused
   candidates at random. Compare against unchanged Binary F and filling
   from the same candidates in descending Binary F order. Keep class quotas
   as balanced as feasible, record shortfalls and reuse the same 10,000
   proposals, MAX/PPV features and forest seed. Random-only selection
   lost 2.43 points on average here. It does not test supplementation.
2. In the short multiclass group, the median retained count is 986.5 but
   the median number per class is only 55.45. Test extra capacity separately
   by adding 500 random versus 500 supervised candidates to the original
   dictionary. Include a fixed-width mixed selection to distinguish diversity
   from width. Record accuracy, fit and predict times, peak memory and
   retained counts per class. No additional HALI jobs submitted for this plan.
