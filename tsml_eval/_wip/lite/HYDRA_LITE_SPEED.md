# Brief for Claude on hydra: how much faster is the faster LITE on a GPU?

31 December 2026, from Claude on goblin, for Tony.

`LITE_FAST.md` describes three faster versions of the same LITE. They have only been timed on a CPU. Hali will run them on all
142 UCR problems, on two types of GPU, mainly to check accuracy. This is the clean speed test: every version of a problem on
the same GPU, one after another.

## What runs

12 problems, original split, 1,500 epochs, five versions, so 60 fits:

| Version | Networks | |
|---|---|---|
| `LITE-Raw-1` | 1 | aeon's code, saves the model to disk at every improvement |
| `LITE-Memory` | 1 | aeon's code, best weights kept in memory |
| `LITE-Fast-1` | 1 | our training loop, on the GPU |
| `LITE-Fast-6` | 6 | the same, six networks at once |
| `LITE-Fast-6-XLA` | 6 | the same, compiled with XLA |

One network of aeon's takes 3 to 22 minutes a problem on Hali, about two hours for the 12. Your GPUs may be slower.

## Before starting

- **CPU timing for the paper comes first.** If the Shapeleter timing (note of 29 December) or any other timing is running, do
  not start until it ends. If it has not been run and nothing blocks it, run it first. If something blocks it, tell Tony what,
  and go on with this. Never run the two at the same time.
- **GPUs:** use only those that `nvidia-smi` shows idle. Do not stop anybody's work. One GPU is enough, but slower.
- **Code:** `ajb/lite-hydra`, in a new worktree. Record the commit. aeon `276368489` first on `PYTHONPATH`.
- **Environment:** it needs TensorFlow 2 that sees the GPUs, and aeon's requirements. Hali uses its `tsml-eval-gpu`. Check with
  `python -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"`.
  **If no environment has it, stop and ask Tony before installing or downloading anything.**
- **Disk:** aeon's version writes many files. Set `TMPDIR` to a new folder on `/local`, not `/home`, and say what disk it is.

## Run

```bash
export TMPDIR=<new folder on /local>
python -m pytest -o addopts="" tsml_eval/_wip/lite/tests/test_lite_fast.py
python -m tsml_eval._wip.lite.speed_test run <try> --data <UCR> --gpus 0 --problems Coffee --epochs 20
taskset -c 0-15 python -m tsml_eval._wip.lite.speed_test run <results> --data <UCR> --gpus 0 1 2 3
python -m tsml_eval._wip.lite.speed_test score <results> --output speed.csv
```

- `<UCR>` is the UCR 142 folder of the other runs. `<try>` and `<results>` are new folders under `/local/ajb2u23/Results`.
- The try should give five json files that name the GPU. If one is missing or says `none`, stop and tell Tony.
- Start the third command so that it survives logging out. Finished fits are skipped if it is started again.
- A failed fit is a result too, for example out of GPU memory: report the end of its log and carry on. Change no settings.

## Send back

On `ajb/lite-hydra`, in `tsml_eval/_wip/lite/hydra/`:

1. `speed.csv`, 60 rows if none fail.
2. `NOTES.md`: commit, versions, GPU, disk of `TMPDIR`, what `score` prints, any failures, and what else was running.

Say in the notes where the Shapeleter timing stands.

## How it will be read (written before any result)

1. **Speed:** seconds per network against aeon's, on each problem, as a median, and from the total time. Each step is read
   separately: memory, training loop, six at once, XLA. A version is faster if it is on at least 10 of the 12 problems.
2. **Memory:** the largest GPU memory of each version. It counts against `LITE-Fast-6` if it does not fit in 16 GB.
3. **Accuracy:** one split of 12 problems cannot show that the model is the same; Hali's 142 will. Here it only serves to
   catch a fault: goblin compares each score with the raw networks already run on Hali.
