# STC on Hali, resample 0

Each of the 142 UCR datasets gets one single-CPU task. All three variants use
the supplied train/test split, seed 0, 10,000 candidates in batches of 100,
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
Run order is randomised deterministically by dataset. Candidate streams, selection
and retained widths can differ, so these measurements cannot isolate the effect
of parallelisation. Transform time includes training `fit_transform` and held-out
`transform`. Total time includes the forest and excludes data loading and warm-up.

## Running and inspecting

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

## Analysis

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
