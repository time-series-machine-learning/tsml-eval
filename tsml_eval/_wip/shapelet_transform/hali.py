"""Use the Universe Slurm controller for one STC task per dataset and split.

Run this file with the tsml-eval environment's Python on Hali. Only this
process and its supervisor use the paired entry point. The controller and
the classifier registry in the Universe checkout remain unchanged.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIRE = Path.home() / "Code" / "tsml-eval-fire" / "_tsml_research_resources" / "slurm"
RESAMPLES = {"stc-ucr-r0": (0,), "stc-ucr-r1-29": tuple(range(1, 30))}


def paired_module(experiment):
    """Use the controller's STC job arguments for the three-way comparison."""
    if (
        experiment.task != "stc-comparison"
        or experiment.resamples != RESAMPLES.get(experiment.name)
        or experiment.n_jobs != 1
        or [e.name for e in experiment.estimators] != ["STC"]
    ):
        raise ValueError("Unexpected STC experiment or resample range")
    return "tsml_eval._wip.shapelet_transform.compare"


if __name__ == "__main__":
    sys.path.insert(0, str(FIRE))
    import tsml_slurm

    # The self-submitting supervisor must re-enter this adapter too. The
    # controller supplies "submit <config> --chain" to its own script path.
    tsml_slurm.SCRIPT_PATH = Path(__file__).resolve()
    # Give the task a distinct name so running the TOML without this adapter
    # fails validation instead of silently running only the reference.
    tsml_slurm.TASKS["stc-comparison"] = tsml_slurm.TASKS["classification"]
    tsml_slurm._entry_module = paired_module
    args = sys.argv[1:]
    # Preserve the original shorthand for resample 0. For 1-29, supply
    # hali_resamples.toml explicitly. Supervisors always pass the absolute path.
    if args and not args[0].startswith("-") and (
        len(args) == 1 or args[1].startswith("-")
    ):
        args.insert(1, str(HERE / "hali.toml"))
    sys.exit(tsml_slurm.main(args))
