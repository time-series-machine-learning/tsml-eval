# Where the batch transform spends time

The first optimisation target is window matching in
`_online_shapelet_distance`. It accounts for at least 92% of serial candidate
processing across the four workloads. On long series it exceeds 99%.
Measure how many taps each window visits before early abandonment and how
work varies across threads before changing the matching algorithm.

## Desktop pilot, 14 December 2026

The two runs used 1, 2, 4 and 8 workers in opposite orders on an eight-core
i7-9700K. The transform is BatchShapeletTransform at `26fe724b` with
information gain, batch size 100 and seed 42. Python 3.12.10, NumPy 2.2.6,
Numba 0.61.2 and aeon `276368489` were used. Each workload has four classes
and 128 separate queries. Public call times below are means in seconds
after warm-up. The desktop was shared and absolute timings varied between
runs. Treat these figures as a guide to bottlenecks.

| Workload | Train cases × channels × length | Draws | Retained | Fit and transform train (1 / 2 / 4 / 8 workers) | Transform queries (1 / 8 workers) |
| --- | --- | ---: | ---: | --- | --- |
| Dispatch | 32 × 1 × 80 | 500 | 32 | 0.076 / 0.036 / 0.030 / 0.033 | 0.017 / 0.008 |
| Matching | 128 × 1 × 1,024 | 1,000 | 128 | 38.661 / 17.107 / 8.709 / 5.466 | 6.151 / 0.662 |
| Selection | 1,024 × 3 × 96 | 2,000 | 256 | 7.087 / 5.719 / 2.391 / 1.440 | 0.146 / 0.029 |
| Ragged | 128 × 4 × 64–768 | 1,000 | 128 | 7.328 / 3.751 / 1.948 / 1.386 | 1.153 / 0.169 |

## Inside candidate processing

The profiler replays identical draws serially in separate compiled calls
for preparation, window matching, IG scoring and selection. It checks the
ordered winners, normalised templates and training matrix against the
production transform. Public fits also have to agree on the held-out matrix
across worker counts. Replay uses extra scratch storage and excludes input
packing and final output construction. Its percentages describe the four
timed stages only. Pairs below give the forward and reverse runs, respectively.

| Workload | Window matching (%) | IG scoring (%) | Selection (%) |
| --- | ---: | ---: | ---: |
| Dispatch | 93.22 / 92.08 | 2.28 / 2.81 | 0.29 / 0.46 |
| Matching | 99.86 / 99.80 | 0.02 / 0.03 | <0.01 / <0.01 |
| Selection | 98.10 / 98.06 | 1.72 / 1.77 | 0.03 / 0.02 |
| Ragged | 99.70 / 99.63 | 0.08 / 0.12 | <0.01 / <0.01 |

The [training-only screen](QUALITY.md) illustrates the end-to-end limit.
With IG, the median share of STC time in the transform was 9.65% across
eight small datasets, ranging from 1.8% on Chinatown to 54.2% on
ShapeletSim. This uses the ratio of mean transform to mean total seconds
within each dataset. Rotation Forest took most of the time on seven of
the eight. Use the paired Hali measurements to see how that balance
changes with problem size.

## Reproduce

Run from the repository root with the pinned aeon source on the Python
path, `NUMBA_NUM_THREADS=8` and other numerical thread pools limited to one.
Use new output paths for each run.

```sh
python -m tsml_eval._wip.shapelet_transform.profile_batch forward.jsonl --workers 1 2 4 8
python -m tsml_eval._wip.shapelet_transform.profile_batch reverse.jsonl --workers 8 4 2 1
```

The first JSON line records affinity and warm-up time. Subsequent lines give
stage seconds and pairs of `fit_transform` and held-out `transform` seconds
for each worker count. Use `--repeats` to repeat public timings, or
`--draw-cap` for a quick diagnostic.

## Comparing distance execution batches

The current [batch transform](_batch_shapelet_transform.py) separates two
settings. `batch_size=100` means selection runs after 100 candidates, or
after the remaining draws at the end. `execution_batch_size=32` splits
each full training batch into blocks of 32, 32, 32 and 4. All scores go
back to their original slots before selection. Inference also limits each
call to 32 fitted templates. A larger execution block never crosses a
training selection boundary. Changing the logical batch size can change
the winners. With a time contract, throughput can change the draw count.

Leave `execution_batch_size=None` for the default fused CPU fit. A positive
integer uses the same [distance function](_shapelet_distance.py) in staged
training and inference. It consumes packed series and templates and writes
one distance per case and template. The caller handles labels, scores,
cache slots and selection. The new execution path runs on CPU. The existing
Hali studies use their original pinned versions.

Use the same inputs and worker counts for both timings. The serial replay
now calls the production preparation, distance and scoring functions. The
figures above describe the original pilot at `26fe724b` with its separate
profiling helpers.

```sh
python -m tsml_eval._wip.shapelet_transform.profile_batch fused.jsonl --workers 1 2
python -m tsml_eval._wip.shapelet_transform.profile_batch staged.jsonl --workers 1 2 --execution-batch-size 32
```
