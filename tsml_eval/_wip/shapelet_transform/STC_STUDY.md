# STC on Hali, resamples 0 to 29

Each dataset and resample gets one single-CPU task. All three variants use
the same train/test split, the resample ID as seed, 10,000 candidates in batches of 100,
default shapelet quotas, information gain and the same 200-tree Rotation Forest
configuration. The reference follows aeon `276368489`, the Universe revision.
The original [laptop notes](HANDOVER.md) describe the two local transforms.

| Comparison | Question |
| --- | --- |
| STC-Fixed vs STC | How does the combined set of corrections affect accuracy and time? |
| STC-Batch vs STC-Fixed | How does the batched implementation compare with the corrected baseline? |
| STC-Batch vs STC | What would change relative to the current reference? |

[The driver](compare.py) implements the two stages of default STC explicitly
to time them. The reference regression test checks probability equality with
aeon's classifier. All three variants warm up on synthetic data before timing.
Run order is randomised deterministically by dataset and resample. Candidate streams, selection
and retained widths can differ, so these measurements cannot isolate the effect
of parallelisation. Transform time includes training `fit_transform` and held-out
`transform`. Total time includes the forest and excludes data loading and warm-up.

## Supplied split

The Hali worktree `~/Code/tsml-eval-stc` is pinned to `371d3ec7`. Keep it at
that revision while jobs are active. The adapter uses the Slurm controller
and dataset list in the adjacent `tsml-eval-fire` worktree. It writes the
reference predictions last so the controller only sees a complete comparison.
Use the adapter for this study. The standard controller alone does not recognise
the custom task.

Read progress on Hali with `cat ~/tsml-slurm/stc-ucr-r0/report.txt`.
Task logs are under `~/tsml-slurm/stc-ucr-r0/logs/STC/<dataset>/`.
The supervisor handles retries. The submitted command from the STC worktree was
`~/.conda/envs/tsml-eval/bin/python tsml_eval/_wip/shapelet_transform/hali.py start`.

## Remaining resamples

The separate Hali worktree `~/Code/tsml-eval-stc-r1-29` uses the same controller,
dataset list and aeon revision. [The follow-up configuration](hali_resamples.toml)
requests 4,118 tasks, starting at 1 and stopping before 30. Each task uses
`stratified_resample_data` before label encoding, as in tsml-eval classification.
Results live in `~/Results/STC/UCR-r1-29`. No task can overwrite resample 0.

Run from `~/Code/tsml-eval-stc-r1-29/tsml_eval/_wip/shapelet_transform` on Hali.
The launch command is `~/.conda/envs/tsml-eval/bin/python hali.py start hali_resamples.toml`.
Read progress with `cat ~/tsml-slurm/stc-ucr-r1-29/report.txt`.
The supervisor requests a new cycle after 15 minutes. Each cycle tops up to
500 pending or running study tasks, subject to a budget of 2,000 tasks
across the user's compute queue at submission time. Other studies submit
independently. Slurm decides when queued tasks and supervisors start.

## Analysis of resample 0

Keep the result tree separate from Universe. On the desktop, from a checkout
containing [analyse.py](analyse.py), run the following after copying the
`~/Results/STC/UCR-r0` tree and the Universe dataset list.

```powershell
.\venv\Scripts\python.exe -m tsml_eval._wip.shapelet_transform.analyse D:/Results/STC/UCR-r0 local/tsml-eval-fire/_tsml_research_resources/dataset_lists/UnivariateClassification142-Bakeoff2024.txt
```

The analysis requires all 142 triplets. It writes `stc-by-dataset.csv` and
`stc-paired.csv`. Each dataset has equal weight. Accuracy differences are
candidate minus reference in percentage points. Intervals are marginal 95%
bootstrap intervals on the mean difference, with 10,000 paired dataset draws.
Use two-sided Wilcoxon signed-rank tests with Holm adjustment across the three
contrasts at 5%. A non-significant result does not establish equivalence.
Speedups are medians of reference seconds divided by candidate seconds per
dataset. One split cannot quantify sensitivity to resampling.

> This pull request includes code written with the assistance of AI.
> The code has **not yet been reviewed** by a human.
