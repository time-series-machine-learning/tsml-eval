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

## Related experiments

The [selector screen](QUALITY.md) and [batch transform profile](PROFILE.md)
use the structured implementation. Neither measures the effect of the fixes
relative to the aeon reference. Keep those results separate from the paired
three-way comparisons above.

## Universe CPU pause on 14 December 2026

To give STC priority on Hali, both Universe CPU supervisors were stopped.
The 927 unstarted Round 2 tasks withdrawn from Slurm are listed in
`~/tsml-slurm/universe-ucr-round2/stc-deferred-20261214.tsv`. Running tasks
and the GPU study were left in place.

At 16:42 UTC the 929 pending HC2 tasks ranked ahead of the next STC
resamples. Slurm confirmed a user hold on those 710 arrays. Held tasks
count towards the compute queue budget. The three running HC2 tasks
continued. Restarting a supervisor alone does not release a Slurm hold.

To resume HC2 on Hali, first verify that the saved IDs still identify
your held `tsml-universe-ucr-hc2-components` arrays. Then release those
arrays with `scontrol release` using the comma-separated list from
`paste -sd, ~/tsml-slurm/universe-ucr-hc2-components/held-for-stc-20261214.txt`.

When resuming Universe, check the compute queue budget first. From
`~/Code/tsml-eval-fire/_tsml_research_resources/slurm`, use the controller's
`start` command with `experiments/hali_universe_ucr_round2.toml` and
`experiments/hali_universe_ucr_hc2_components.toml` separately. Each removes
its own STOP file and reconciles existing results and queued work. Use the
saved task list to check for any deferred tasks reported as terminal.

## Slurm backfill on 14 December 2026

The first four paired tasks started when Slurm could use gaps of at least
two hours. All four finished in 54–68 seconds. For the remaining queue,
the scheduling estimates came from completed one-CPU STC-aeon jobs in
Hali accounting since 12 December. Only elapsed times were used.

For 65 datasets with at least two runs and a maximum of 120 seconds, the
Slurm minimum was two hours. For another 32 with a maximum of 300 seconds,
it was six hours. The other 45 kept the original request. Backfill can
shorten the actual allocation from seven days. No classifier time contract
was used. Check the Slurm state if a task finishes without results.

These settings cover the submitted arrays listed in
`~/tsml-slurm/stc-ucr-r0/stc-backfill-20261214.tsv`. The file records array
ID, job name, maximum historical seconds and requested minimum time.
At 16:40 UTC a single controller cycle added 394 resample tasks using
the pinned `96202dc3` checkout. The same minimum times were applied to
the 97 eligible arrays in this refill. Their record is
`~/tsml-slurm/stc-ucr-r1-29/stc-backfill-5407603-5407744.tsv`.
Subsequent automatic submissions use the controller defaults.

## Pause for the [retained shapelet study](WIDTH_STUDY.md)

On 14 December 2026 the resample 0 supervisor was restarted at 16:56 UTC
and its jobs continued throughout. The follow-up and quality supervisors
have STOP files. Slurm holds cover the 409 waiting follow-up tasks and all
142 quality tasks. The 63 follow-ups already running were left to finish.
The holds count towards the queue budget.

To resume either study later, check queue capacity and verify the saved IDs
against the study name and `JobHeldUser` state in Slurm. The ID files are
`~/tsml-slurm/<study>/paused-for-width-20261214.txt`. Release only verified
IDs with `scontrol release`, retaining any array task suffix. Then from
`tsml_eval/_wip/shapelet_transform` in the corresponding Hali worktree, run
`~/.conda/envs/tsml-eval/bin/python hali.py start <config>` to clear its STOP
file and reconcile completed results.

| Study | Worktree under ~/Code | Config |
| --- | --- | --- |
| stc-ucr-r1-29 | tsml-eval-stc-r1-29 | hali_resamples.toml |
| stc-quality-r0 | tsml-eval-stc-quality | hali_quality.toml |
