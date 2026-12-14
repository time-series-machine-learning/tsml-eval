"""Use the Universe Slurm controller for one paired STC task per dataset.

Run this file with the tsml-eval environment's Python on Hali. Only this
process and its supervisor use the paired entry point. The controller and
the classifier registry in the Universe checkout remain unchanged.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIRE = Path.home() / "Code" / "tsml-eval-fire" / "_tsml_research_resources" / "slurm"


def paired_module(experiment):
    """Use the controller's STC job arguments for the three-way comparison."""
    if (
        experiment.task != "stc-comparison"
        or experiment.name != "stc-ucr-r0"
        or experiment.resamples != (0,)
        or experiment.n_jobs != 1
        or [e.name for e in experiment.estimators] != ["STC"]
    ):
        raise ValueError("Expected only the STC resample 0 comparison")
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
    config = str(HERE / "hali.toml")
    if args and args[0] not in ("-h", "--help") and config not in args:
        args.insert(1, config)
    sys.exit(tsml_slurm.main(args))
