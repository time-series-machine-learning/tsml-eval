"""Use the Universe Slurm controller for one STC task per dataset and split.

Run this file with the tsml-eval environment's Python on Hali. Only this
process and its supervisor use the paired entry point. The controller and
the classifier registry in the Universe checkout remain unchanged.
"""

import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIRE = Path.home() / "Code" / "tsml-eval-fire" / "_tsml_research_resources" / "slurm"
RESAMPLES = {
    "stc-ucr-r0": (0,),
    "stc-ucr-r1-29": tuple(range(1, 30)),
    "stc-quality-r0": (0,),
    "stc-width-r0": (0,),
    "stc-dilation-r0": (0,),
    "stc-dilation-r1-29": tuple(range(1, 30)),
    "stc-multiverse-r0": (0,),
}


def paired_module(experiment):
    """Use the controller's STC job arguments for the three-way comparison."""
    if (
        experiment.task != "stc-comparison"
        or experiment.resamples != RESAMPLES.get(experiment.name)
        or experiment.extra_args
        != {
            "stc-quality-r0": ("--quality",),
            "stc-width-r0": ("--matched-width",),
            "stc-dilation-r0": ("--dilation",),
            "stc-dilation-r1-29": ("--confirm-dilation",),
            "stc-multiverse-r0": ("--multiverse",),
        }.get(experiment.name, ())
        or experiment.n_jobs != 1
        or [e.name for e in experiment.estimators] != ["STC"]
    ):
        raise ValueError("Unexpected STC experiment or resample range")
    return "tsml_eval._wip.shapelet_transform.compare"


def configure(runner):
    """Require all outputs from each paired intervention before completion."""
    if __package__:
        from ._quality_study import CONFIRM_ARMS, DILATION_ARMS, SELECTORS, WIDTH_ARMS
    else:
        from _quality_study import CONFIRM_ARMS, DILATION_ARMS, SELECTORS, WIDTH_ARMS

    original = runner.result_files

    def result_files(experiment, task):
        names = {
            "stc-quality-r0": SELECTORS,
            "stc-width-r0": WIDTH_ARMS,
            "stc-dilation-r0": DILATION_ARMS,
            "stc-dilation-r1-29": CONFIRM_ARMS,
            "stc-multiverse-r0": CONFIRM_ARMS,
        }
        if experiment.name not in names:
            return original(experiment, task)
        return [
            path
            for name in names[experiment.name]
            for path in original(experiment, replace(task, estimator=name))
        ]

    runner.result_files = result_files
    runner.SCRIPT_PATH = Path(__file__).resolve()
    runner.TASKS["stc-comparison"] = runner.TASKS["classification"]
    runner._entry_module = paired_module


if __name__ == "__main__":
    sys.path.insert(0, str(FIRE))
    import tsml_slurm

    # The self-submitting supervisor must re-enter this adapter too. The
    # controller supplies "submit <config> --chain" to its own script path.
    configure(tsml_slurm)
    args = sys.argv[1:]
    # Preserve the original shorthand for resample 0. For 1-29, supply
    # hali_resamples.toml explicitly. Supervisors always pass the absolute path.
    if (
        args
        and not args[0].startswith("-")
        and (len(args) == 1 or args[1].startswith("-"))
    ):
        args.insert(1, str(HERE / "hali.toml"))
    sys.exit(tsml_slurm.main(args))
