# Doing TSML research with Tony: a guide built from the STRIDE project

Written 19 Dec 2026 by Claude, from the shapelet transform (STC) project, for an agent
learning to do time series machine learning research with Tony Bagnall. It covers how the
work is done: protocol, analysis, mistakes we made and caught, and how Tony likes to work.
It is project practice, not field knowledge. Field knowledge (algorithms, papers, what is
established) is in the TSML wiki, whose `AGENTS.md` keeps research agendas out of the wiki;
that is why this guide lives in the project repository.

## How to use this guide

1. Read the wiki first for background: `index.md`, then
   `classification/shapelet_based/`, `shared/dilated-shapelets.md`,
   `shared/critical-difference-testing.md`, `concerns/benchmark-methodology-validity.md`
   and `concerns/multivariate-channel-strategy.md`.
2. Read this guide, then `STRIDE.md` (the current system) and the study notes it links.
   Every notes file in this folder records one question, its arms, its result and the
   decision taken.
3. Treat every number here as a claim to check. The results files are the evidence; this
   guide is a summary of them. Results are not in git: they are on the clusters and Tony's
   desktop (paths below). If you cannot see a results file, say so rather than repeating a
   number from a notes file as if you had checked it.
4. The exercises at the end are for practice and evaluation. Their answers are kept
   outside this repository.

## Where things are

| What | Where |
|---|---|
| Code and study notes | tsml-eval, branch `ajb/stc`, folder `tsml_eval/_wip/shapelet_transform/` |
| Experiment entry point | `compare.py` (STC arms), `_quality_study.py` (arm definitions), `tsml_eval/experiments/classification_experiments.py` (any registered classifier) |
| Cluster runner | `_tsml_research_resources/slurm/tsml_slurm.py` (branch `ajb/slurm-runner`); `hali.py` here adapts it for STC arms |
| Analysis scripts | `analysis/` here (`ready_report.py`, `runtime.py`, `hc21.py`, `cost.py`) |
| Estimators | aeon (`aeon/classification/shapelet_based/`, `aeon/transformations/collection/shapelet_based/`) |
| Results | Hali `~/Results/STC/<study>`; desktop `D:/Results/STC/<study>`; references `D:/Results/Universe/UCR`, `D:/Results/Multiverse`, `D:/Results/UCR` |
| Field knowledge | tsml-wiki |

## The research loop

Every study in this project followed the same loop. Keep to it.

1. **State the question and the claim it could support.** For example, "does a floor of
   100 shapelets per class narrow the multiclass gap to RDST?" (`CLASS_FLOOR.md`). Write
   it in a notes file before running anything.
2. **Pick the baseline and change one thing.** Each arm differs from its baseline in one
   component, with everything else (seeds, dictionary budget, head, normalisation)
   fixed. When two things change at once you cannot attribute the result.
3. **Check the change does what you think before spending cluster time.**
   - With the new option off, the code must reproduce the old results exactly. The
     multi-channel code reproduced C1 bit for bit with one channel (`MULTICHANNEL.md`).
   - A small synthetic problem should show the effect you expect, and nothing else.
   - Run the full test suite, not just the new tests (see "Mistakes" below).
4. **Screen on resample 0, confirm on 30 resamples.** Resample 0 (the supplied train/test
   split) is cheap and good for discarding ideas. Claims in a paper need all 30.
5. **Run pinned.** A fixed commit of tsml-eval and of aeon, in its own worktree, writing to
   a fresh results folder. Never edit code that a running experiment uses.
6. **Analyse paired, on the same problems and resamples, with a Majority row.** Details in
   "Analysis protocol".
7. **Record the decision and why** in the notes file, including negative results. "No
   gain, dropped" is a result. Then update the handover or checkpoint document.

## What the project did: a worked example

Starting point: aeon's STC trailed RDST and other leading classifiers on UCR. The goal set
by Tony: a shapelet classifier "as good on univariate but better at multi and possibly
regression". Each row is one study; the notes file has the detail.

| Study | Question | Outcome | Lesson |
|---|---|---|---|
| Dilated shapelets, MAX and PPV pooling (`POOLING.md`, `DILATION.md`) | Do RDST's ingredients help a quality-ranked shapelet transform? | Kept | Borrow proven parts, then test which ones carry the gain |
| Binary F ranking (`BINARYF_RDST.md`) | Rank shapelets by the better of two one-vs-rest F scores? | Kept, but RDST still led by 2.25 points on 32 multiclass problems | A remaining gap points to the next question (multiclass) |
| Class floor (`CLASS_FLOOR.md`) | At least 100 shapelets per class? | Kept in C1 | Design the arm so only the targeted problems change |
| Dictionary budget | Just draw more? | Lost 0.40 points on 50 small problems, runtime +67% | More is not free and not always better |
| Hilbert envelope channels | Add an amplitude representation? | Kept in C1 | |
| First differences (`C3Diff`) | Add a derivative representation? | No significant change on either collection | Negative results get recorded and the idea dropped |
| Rotation Forest variants (`ROTATION_FOREST.md`) | Does the PCA sampling explain the gap? | MatchedRotF +0.045 points: not the cause | Ruling out explanations is progress |
| Alpha | A shortcut meant to be faster with no loss | Dropped | Judge an idea by its stated purpose |
| Head ensemble | Ridge, SVMs, MLP, forests as heads | SimpleRotF and the prevalidated ridge, as a straight vote | A cheap head with a free train estimate was enough |
| STRIDE 0.1 (`STRIDE.md`) | Checkpoint the system | Above RDST on UCR, level with HC2 on Multiverse so far | Freeze a named checkpoint before changing more |
| HC2.1 (`analysis/hc21.py`) | Does STRIDE improve HIVE-COTE 2 in place of STC? | +0.59 on both collections at split 0 | Probabilities matter as much as accuracy for ensembles |
| Multi-channel shapelets (`MULTICHANNEL.md`) | Three channels per shapelet? | −0.22 and −0.10, at 1.8 to 2.7x the cost | Plausible ideas often do nothing; measure cost too |
| Shapeleter comparison | How does aeon's newest shapelet classifier compare? | Tied on balanced accuracy; STRIDE about 4x faster with usable probabilities | Look past the mean (see "Mistakes") |

Tony stopped tuning on UCR once further changes gave small, unstable gains: "I think we
are as far as we get on UCR without just p hacking". Knowing when to stop is part of the
method.

## Analysis protocol

- **Collections.** Call them collections. UCR (univariate) and the Multiverse
  (multivariate) are always reported separately, never pooled. This project uses 126 UCR
  and 42 Multiverse problems, after excluding the slowest problems and the three Pig
  problems; say which set you used.
- **Resamples.** Resample 0 is the supplied split; resamples 1 to 29 are seeded stratified
  resamples. Average over resamples within a problem first, then compare across problems.
  The problem is the unit of analysis, not the (problem, resample) pair.
- **Common set.** Compare arms only on problems and resamples every arm has. Say how many
  problems and resamples per problem, and list what is missing and why.
- **Measures.** Balanced accuracy first, then accuracy, log loss and mean ranks. Always
  include a Majority row: balanced accuracy 1/k and log loss log k for k classes.
- **Paired tests.** For two arms: the mean difference, problems better/worse (ties left
  out), and the Wilcoxon signed-rank p-value over problems. For several arms: mean ranks
  and a critical difference diagram (`shared/critical-difference-testing.md` in the wiki).
  Many pairwise tests on the same data inflate false positives; say how many you ran.
- **Look past the mean.** Report the median difference, the biggest wins each way, and the
  mean without the top few problems. Check consistency across resamples (how many of the
  30 per-resample means favour each arm).
- **Effect size against cost.** A significant 0.06 points is not a reason to change
  anything if it costs 20% more fit time.
- **Timing and memory.** Run single-threaded (`n_jobs` 1, `NUMBA_NUM_THREADS=1`) so
  wall-clock time approximates CPU time. Compare times within one cluster: for the same
  Shapeleter tasks, Iridis 6 fit times were about 1.18x Hali's. Report fit and predict
  time and fit memory, as totals and medians. Classifiers that produce a train estimate
  can record fit time and memory as −1 in the usual field; check before averaging.
- **Exploratory cutoffs.** A threshold found while exploring (for example, "series
  shorter than 500") is a hypothesis for the next experiment, not a finding.

## Mistakes we made or nearly made

These are the most useful part of the guide. Each one happened in this project.

1. **Wrong version of a baseline.** We first reported STRIDE above HC2 on the Multiverse.
   The stored HC2 results predated HC2's prior correction. Against HC2 rebuilt with the
   correction, STRIDE was 0.26 behind (not significant). Before claiming a win over a
   reference, find out which version produced its results.
2. **A mean carried by three problems.** STRIDE's 0.43-point lead over Shapeleter came from
   FloodModeling1/2/3_disc (+19, +40, +26). Without them Shapeleter led by 0.25 and won
   more problems (75 to 45).
3. **Significance on one split that did not hold.** On the Multiverse at split 0, STRIDE
   led RDST by 3.08 (p=0.007). With about 8 resamples per problem the lead was 2.18
   (p=0.14). Do not claim from split 0.
4. **Gains that shrink inside an ensemble.** Class subsets in the forest gained 0.12
   (p<0.001) as a single head, but only 0.03 to 0.05 (not significant) inside the STRIDE
   vote. Test a component where it will actually be used.
5. **Significant but negligible.** SimpleRotF trailed aeon's sqrt-Gini RotF by 0.06 points
   (p=0.001, over 30 resamples) while fitting about 20% faster. We kept SimpleRotF.
6. **A demonstration with a confound.** A synthetic problem meant to show that multi-channel
   shapelets catch coincident patterns first let single-channel shapelets score 0.9,
   because the classes also differed in their per-channel marginals. With those matched,
   single-channel scored 0.55 and multi-channel 1.0. Make sure only the intended
   difference separates the classes.
7. **Hard probabilities.** Shapeleter outputs 0/1 probabilities, so its log loss is about
   4 and it cannot be used as is in a probability ensemble such as HIVE-COTE.
8. **Different environments, different results.** The same Shapeleter tasks on Hali
   (scikit-learn 1.9.1) and Iridis (1.8.0) gave different predictions in 44 of 227 files.
   Do not mix results from different environments in one comparison, and record versions.
9. **Tests that depend on argument order.** Adding parameters to an internal function
   broke a test that read its arguments by position. Run the full suite after any
   signature change.
10. **Names.** A checkpoint first called C2 clashed with an existing arm name, so it became
    C3-STRIDE-0.1. Check a name is unused, and never redefine a named checkpoint while
    its runs are in progress. Put a new variant in a new arm.

## Running experiments responsibly

- **Clusters are shared.** Check what is running before submitting. Leave other people's
  jobs, and other projects' jobs (EEG, Universe benchmarks), alone. Respect node caps
  (4 nodes per user on Iridis 6) and file quotas (512,000 files soft on Iridis scratch).
- **Runner state belongs to one cluster.** `tsml_slurm.py status` changes state: run it
  only on the cluster that owns the experiment.
- **Downloads and installs** on a cluster need Tony's permission each time. Pulling Tony's
  own repositories is fine. Never push from a cluster.
- **Heavy compute does not go on Tony's desktop.** It is for results-file analysis and
  tiny tests.
- **Smoke test before a long run**, and compare with a known result where one exists (for
  example, Hali's resample 0 predictions for the same problem).

## Working with Tony

- He sets direction; you propose, with a recommendation, and do not change the plan
  without asking. When he asks a yes/no research question ("is STRIDE significantly better
  than RDST?"), answer it first, then give the evidence: difference, better/worse, p, number
  of problems and resamples.
- Be concise. Put a tl;dr at the top of long analyses only. Avoid filler and flattery.
- Never use em dashes in anything you write.
- Say what you did not check. "Not significant" and "not yet run" are useful answers.
- Distinguish split 0 from resamples, UCR from Multiverse, and interim from final, every
  time.
- Record decisions and their reasons in the project notes, so the next agent (or you,
  after a context reset) can carry on.

## Exercises

Each exercise uses real results from this project. A good answer states the evidence
(files, problems, resamples), the test, the numbers and the caveats. Answers are kept
outside the repository so they can be used for evaluation. Copy the named results to
where you can read them first, and ask Tony if you cannot find them.

1. Using `RotFHeads-UCR-r0-29`, should STRIDE's forest use class subsets? What further
   evidence would settle it?
2. Compare STRIDE and Shapeleter on UCR. Is either better? Show how the conclusion changes
   with the summary you choose.
3. Reproduce the Majority row for UCR and explain why it is needed.
4. STRIDE's Multiverse lead over RDST changed between split 0 and the interim resamples.
   Explain the change and say what you would report.
5. Build HC2.1 from results files and compare with HC2 rebuilt from the same components.
   Which HC2 version is the fair baseline, and why?
6. Estimate the full CPU cost of a 30-resample UCR run of STRIDE and of Shapeleter from
   partial results. State your assumptions.
7. The three-channel shapelets did not help. Propose the next multivariate experiment,
   with its arms, controls, expected cost and the result that would make you drop it.
8. Find a problem where STRIDE and RDST differ by more than 5 points and explain the
   difference from the data and the algorithms.
9. Given Shapeleter results from two clusters that differ, decide whether they can be
   combined, and justify it.
10. Write the methods paragraph for a paper reporting STRIDE: collections, resamples,
    measures, tests, timing.
