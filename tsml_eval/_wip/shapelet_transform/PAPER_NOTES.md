# Notes for writing the STRIDER paper

27 December 2026, for **kobold**, the agent that writes the paper with Tony. Read this first, then `FINAL.md`. The working
notes are long and written as we went: use them for evidence, not wording.

**All numbers below are provisional.** Every experiment is being rerun with the final code (tag `strider-1.0`).
Take the paper's numbers only from `D:/Results/STRIDER-final`, and leave a visible placeholder until they exist.

## Decisions already made (Tony)

- **Name:** STRIDER, no number. **S**hapelet **T**ransform with **R**andom **I**nformative **D**ilated shapelets,
  **E**nsembling **R**idge and rotation forest.
- **Venue:** arXiv, then TMLR, which judges whether the claims are supported and of interest, not novelty.
- **Aim:** as good as the best shapelet methods on univariate problems, better on multivariate, the same method for
  regression, and fast with little memory.
- **Collections:** UCR (112 and the extra 30), Multiverse core 66, TSER 58, MONSTER 28. EEG core 90 goes in only if
  it adds something.
- **Design closed on 27 December.** Do not propose new variants. No forecasting, no transfer learning.
- HIVE-COTE with STC replaced by STRIDER is **HC2.1**.
- On MONSTER, compare only with the seven methods in the MONSTER paper. Orc is rerunning them on our copies of the data,
  fold 0 first. No MR-Hydra there.

## The method, exactly

Check wording against `_strider_classifier.py`, `_class_floor.py`, `pooling.py` and `_strider_regressor.py`.

1. **Series.** Three versions of each channel: raw, first differences (padded with a leading zero), and the
   **negated Hilbert transform**. Our older notes say "Hilbert envelope": that is wrong, there is no envelope.
2. **Candidates.** 10,000 random draws, split evenly on average between the three versions. Each has 5, 11, 23 or 47
   points, equally likely among those that fit; a random dilation (RDST's rule); 80% are z-normalised, 20% are not.
   On multivariate problems it spans 1 to 3 channels, the number drawn uniformly, all from one version.
3. **Two features.** Slide the shapelet along a series with a dot product. MAX is the best response; PPV is the share
   of positions above a cutoff. The cutoff is drawn between the 90th and 95th percentiles of the responses in
   another training case of the same class (any other case for regression).
4. **Ranking.** Binary F: the ANOVA F of the shapelet's own class against the rest, the better of its two features,
   on at most 1,000 training cases shared between classes.
5. **Kept.** At most min(10 n, 2,000) shapelets, shared between classes, then topped up to at least 100 a class. So
   many-class problems can keep more than 2,000.
6. **Classifier.** The plain mean of the probabilities of a rotation forest (200 trees, groups of 3 features, one half
   sample of cases a tree) and a prevalidated ridge (leave-one-out). Train estimates come almost free.
7. **Data handling.** Missing values are interpolated; unequal lengths are supported.

**Regression** differs in the ranking (variance removed by the best single split), has no class floor, uses squared
error in both heads, and clips the ridge to the range of the training targets.

## Protocol to state

- UCR and TSER: 30 resamples, the first being the original split.
- **Multiverse: the original split on all 66, and 30 resamples only on the 43 problems without signs of subject
  overlap.** Resampling mixes subjects between train and test, which raised accuracy by 0.131 on the other 23. Never
  average resamples over all 66. The rule finds the effect, not the subjects.
- MONSTER: its five supplied folds. `S2Agri-17` and `S2Agri-34` are trained on 1,000,000 of about 47 million cases.
- Never pool collections. Report UCR as 112, extra 30 and 142.
- Accuracy, balanced accuracy and log loss, with ranks and Wilcoxon tests over problems. State the correction for
  multiple tests; the working notes often have none.
- **Every table has a Majority row, MR-Hydra (except MONSTER), fit time and memory.** Say where one is missing.
- HC2 on the Multiverse must be the corrected version. HC2 on EEG is always without TDE.

## Provisional results

Accuracy / balanced accuracy / log loss.

| UCR 142, 30 resamples | All | Fit time, one split | Peak memory |
|---|---|---|---|
| STRIDER | 87.64 / 85.68 / 0.386 | 0.6 h | 0.6 GB |
| MR-Hydra | 87.14 / 84.95 / 4.442 | 0.8 h | 10.6 GB |
| HC2 | 87.92 / 86.01 / 0.399 | 57 h | 7.6 GB |
| HC2.1 (11-point STRIDER) | 88.25 / 86.58 / 0.380 | 25 h | |
| Majority | 34.47 / 28.82 / 1.551 | | |

- STRIDER beats MR-Hydra on balanced accuracy (p=0.005) and loses to HC2 (p=0.019); its log loss beats both.
- **Shapeleter is the closest rival.** With our ridge head it beats 11-point STRIDER on UCR 112 (0.21 balanced
  accuracy, p=0.012). On all 142 STRIDER has the higher mean (+0.28) but Shapeleter wins on more problems (80 to
  55) and has the better mean rank (4.79 to 5.50); p=0.14. STRIDER has the better log loss and was about 33 times
  faster (0.45 h against 14.8 h). Say this plainly.
- HC2.1 beats HC2 on UCR 142: +0.57 balanced accuracy, p<0.001, for under half the time.

**Multiverse 66, original split:** STRIDER 79.30 / 76.04 / 0.523; Majority 41.75 / 30.18 / 1.436. On the 61 problems
that all of 16 methods finished (11-point STRIDER): HC2.1 80.10 / 78.22, HC2 79.70 / 76.84, STRIDER 78.67 / 76.04,
MR-Hydra 77.65 / 74.31. STRIDER is level with HC2 (p=0.50) and better than MR-Hydra (p=0.009) and every other method
in that table; HC2.1 beats it.

**TSER 58, original split:** STRIDER's mean RMSE is 0.563 of predicting the training mean. It ranks 5.28 on RMSE, just
ahead of FreshPRINCE (5.38, no significant difference). It beats MR-Hydra on 45 shared problems (33 to 12, p=0.002).
On MAE it does less well: the interval methods lead.

**MONSTER, fold 0, 28 datasets:** STRIDER 82.50, Quant 81.48, ConvTran 79.87, Hydra 78.74. Best mean rank on accuracy
and log loss, but not significantly better than Quant or ConvTran on accuracy, or than Quant on log loss.

**EEG core 90 (11-point STRIDER):** 50.61 balanced accuracy against 52.55 for HC2 without TDE (p<0.001) and 49.69 for
MR-Hydra. Log loss is barely better than the majority class. EEG is where STRIDER is weakest.

## Claims the evidence supports, and those it does not

| Claim | Status |
|---|---|
| Among the best single-representation classifiers on UCR, at about 1% of HC2's time | Supported |
| Level with HC2 on multivariate problems | Not significantly different. That is not proof of equality |
| 1 to 3 channels beat one | Log loss yes; balanced accuracy on the original split (p=0.004), not on resamples (p=0.09) |
| Four lengths beat 11 points | Log loss on UCR only. Adopted for flexibility, not accuracy |
| Hilbert, differences and class floor help | UCR log loss only. **Not shown to help on the Multiverse** |
| Dilation, both normalisations, both features, both classifiers matter | Mostly supported on both. The forest helps log loss, not balanced accuracy |
| Best on MONSTER | Best mean and rank, not significant against the top two |
| "State of the art" | Avoid. HC2 and HC2.1 are ahead |

**Limits to admit**
- **We chose the design by looking at test results** on UCR, the Multiverse and TSER, mostly on the original split.
  Resamples of those problems are not independent confirmation. MONSTER played no part in the design, so it is the
  cleanest evidence, but 8 of its 28 datasets are also in the Multiverse 66, with other splits: CrowdSourced,
  FordChallenge, STEW, Skoda, Tiselac, UCIActivity, USCActivity and WISDM. Report the other 20 on their own as well.
- The ablation so far used 11-point STRIDER on the original split. A rerun with the final version is prepared for hydra
  (`HYDRA_ABLATION.md`). Use the old one only as a placeholder.
- Times come from different clusters. STRIDER, HC2 and others ran on one thread, MONSTER on an H200 GPU with several
  CPU cores. The published MONSTER times are from other hardware, but the reruns will be from ours.
- The deep shapelet results are from our ports, not the authors' code, on one split. UniShape and VQShape were
  pretrained on UCR training data. SAST and RSAST were not finished.
- No location features: STRIDER does not know where in a series a match occurs.

## A useful story

Finding better shapelets hardly helps: guided search, four times the draws, other ranking measures and pruning gave
nothing consistent. What helped was what is computed from random shapelets and how it is classified. `DROPPED.md` has
the full list with numbers, and would make a good appendix.

## Suggested tables and figures

1. Summary table for each collection, with time and memory. 2. Critical difference diagrams for UCR 142, Multiverse 66,
TSER and MONSTER. 3. Accuracy against fit time. 4. The ablation. 5. A diagram of the method. 6. Scatter plots against
MR-Hydra and HC2. 7. Threads and GPU. 8. Dropped ideas (appendix).

## Where things are

| What | Where |
|---|---|
| Final results | `D:/Results/STRIDER-final/<collection>/ShapeletBased/STRIDER/Predictions/<problem>/testResample<k>.csv` |
| Tables as they stand (11-point STRIDER) | `D:/Results/STRIDER-final/provisional-tables` |
| Published MONSTER scores by fold | `provisional-tables/monster_published.csv`; has errors, so accuracy = 1 - error |
| Rerun plan and progress | `FINAL.md`; `D:/STC-sync/tasks.md` |
| History and versions | `STRIDE.md` |
| Studies and ablation | `NEXT_EXPERIMENTS.md` ("Ablation, result", "Mixed lengths over 30 resamples") |
| Dropped ideas | `DROPPED.md` |
| Regression, MONSTER, threads, GPU | `REGRESSION.md`, `MONSTER.md`, `HYDRA_THREADS.md`, `GPU_TRANSFORM.md` |
| Related work | `C:/Code/tsml-wiki/classification/shapelet_based` (stc, rdst, shapeleter, sast, rsast and others). Read only |

The three names in `monster_published.csv` that differ from ours are explained in `MONSTER.md`. It also has
TimeSen2Crop, which we leave out: the Multiverse paper excluded it for labelling problems.

## Style

- No em dashes. No AI attribution lines or session links in anything that leaves this machine.
- Balanced accuracy differences in percentage points. "Better/worse" counts beside each p.
- Read each cited paper before describing it. The wiki is a guide, not a source.
- Do not run experiments. Ask Tony, or the agent on goblin that runs this project, for missing numbers.

## Still open

- The rerun, then final tables, HC2.1 rebuilt from the final STRIDER files, and MONSTER over five folds.
- The ablation of the final version (hydra), the MONSTER comparators (orc), and whether EEG goes in.
- Tony has not confirmed the 1,000,000-case limit for the two large S2Agri sets; it was our suggestion.
- The aeon version of STRIDER follows the paper.
