"""Use the Universe Slurm controller for one STC task per dataset and split.

Run this file with the tsml-eval environment's Python on Hali. Only this
process and its supervisor use the paired entry point. The controller and
the classifier registry in the Universe checkout remain unchanged.
"""

import os
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The runner's folder. Hali uses a worktree of ajb/fire; elsewhere (Iridis) set
# TSML_SLURM_DIR to the _tsml_research_resources/slurm folder of a runner checkout.
FIRE = Path(
    os.environ.get(
        "TSML_SLURM_DIR",
        Path.home() / "Code" / "tsml-eval-fire" / "_tsml_research_resources" / "slurm",
    )
)
RESAMPLES = {
    "stc-ucr-r0": (0,),
    "stc-ucr-r1-29": tuple(range(1, 30)),
    "stc-quality-r0": (0,),
    "stc-width-r0": (0,),
    "stc-dilation-r0": (0,),
    "stc-dilation-r1-29": tuple(range(1, 30)),
    "stc-multiverse-r0": (0,),
    "stc-steps-ucr-r0": (0,),
    "stc-steps-mv-r0": (0,),
    "stc-mixed-ucr-r0": (0,),
    "stc-mixed-mv-r0": (0,),
    "stc-occurrence-ucr-r0": (0,),
    "stc-occurrence-mv-r0": (0,),
    "stc-adaptive-ucr-r0": (0,),
    "stc-adaptive-mv-r0": (0,),
    "stc-pool-ucr-r0": (0,),
    "stc-pool-mv-r0": (0,),
    "stc-calib-ucr-r0": (0,),
    "stc-calib-mv-r0": (0,),
}


# Fast kernels against the original code and RDST, timed on one node per task.
SPEED_EXPERIMENTS = ("stc-speed-ucr-r0-29", "stc-speed-mv-r0-29")
TRAIN_EXPERIMENTS = ("stc-binaryf-train-ucr-r0", "stc-binaryf-train-mv-r0")
# Regression arms whose two heads are saved from the same fit.
REGRESSION_EXPERIMENT = "strider-tser-lengths-r0"
REGRESSION_ARMS = ("STRIDER-LenSet", "STRIDER-Split", "STRIDER-LenSet-Split")


def paired_module(experiment):
    """Use the controller's STC job arguments for the three-way comparison."""
    if experiment.name == REGRESSION_EXPERIMENT:
        if (
            experiment.task != "regression"
            or experiment.resamples != (0,)
            or experiment.extra_args
            or experiment.n_jobs != 1
            or experiment.train_files
            or tuple(e.name for e in experiment.estimators) != REGRESSION_ARMS
        ):
            raise ValueError("Unexpected regression experiment")
        return "tsml_eval._wip.shapelet_transform.regression_heads"
    if experiment.name in SPEED_EXPERIMENTS:
        if (
            experiment.task != "stc-comparison"
            or experiment.resamples != tuple(range(30))
            or experiment.extra_args
            or experiment.n_jobs != 1
            or not experiment.train_files
            or [e.name for e in experiment.estimators] != ["STC-C3"]
        ):
            raise ValueError("Unexpected speed experiment")
        return "tsml_eval._wip.shapelet_transform.speed"
    train = experiment.name in TRAIN_EXPERIMENTS
    if experiment.name in ("stc-rdst-8", "stc-rdst-12"):
        start = int(experiment.name.split("-")[-1])
        if (
            experiment.task != "stc-comparison"
            or experiment.resamples != tuple(range(start, 30))
            or experiment.extra_args
            or experiment.n_jobs != 1
            or [e.name for e in experiment.estimators] != ["RDST"]
        ):
            raise ValueError("Unexpected STC reference configuration")
        return "tsml_eval._wip.shapelet_transform.compare"
    if train or experiment.name in ("stc-binaryf-ucr-r0-29", "stc-binaryf-mv-r0-29"):
        if (
            experiment.task != "stc-comparison"
            or experiment.resamples != ((0,) if train else tuple(range(30)))
            or experiment.extra_args != (("--binaryf-train",) if train else ())
            or experiment.n_jobs != 1
            or [e.name for e in experiment.estimators] != ["STC-Rank-BinaryF"]
        ):
            raise ValueError("Unexpected Binary F resampling experiment")
        return "tsml_eval._wip.shapelet_transform.compare"
    heads_train = experiment.name in ("stc-heads-train-ucr-r0", "stc-heads-train-mv-r0")
    simple = experiment.name in ("stc-simple-rotf-ucr-r0", "stc-simple-rotf-mv-r0")
    ablation = experiment.name in (
        "stc-rotf-ablation-ucr-r0",
        "stc-rotf-ablation-mv-r0",
    )
    tree_class = experiment.name in ("stc-tree-class-ucr-r0", "stc-tree-class-mv-r0")
    ensemble = experiment.name in (
        "stc-head-ensemble-ucr-r0",
        "stc-head-ensemble-mv-r0",
    )
    if (
        heads_train
        or simple
        or ablation
        or tree_class
        or ensemble
        or experiment.name in ("stc-heads-ucr-r0", "stc-heads-mv-r0")
    ):
        # Heads read the saved split-0 checkpoint features, not raw series.
        # The train experiments set train_files, so the runner passes -tr and
        # waits for trainResample0.csv as well.
        if __package__:
            from .heads import (
                ABLATION_HEADS,
                ENSEMBLE_HEADS,
                SIMPLE_HEADS,
                STAGE_ONE,
                TRAIN_HEADS,
                TREE_CLASS_HEADS,
            )
        else:
            from heads import (
                ABLATION_HEADS,
                ENSEMBLE_HEADS,
                SIMPLE_HEADS,
                STAGE_ONE,
                TRAIN_HEADS,
                TREE_CLASS_HEADS,
            )
        if ablation:
            expected = ABLATION_HEADS
        elif tree_class:
            expected = TREE_CLASS_HEADS
        elif ensemble:
            expected = ENSEMBLE_HEADS
        elif simple:
            expected = SIMPLE_HEADS
        else:
            expected = TRAIN_HEADS[:1] if heads_train else STAGE_ONE
        if (
            experiment.task != "stc-comparison"
            or experiment.resamples != (0,)
            or experiment.extra_args
            or experiment.n_jobs != 1
            or experiment.train_files
            != (heads_train or simple or ablation or tree_class or ensemble)
            or {e.name for e in experiment.estimators} != set(expected)
            or experiment.data_dir.name != "Transforms"
        ):
            raise ValueError("Unexpected head experiment")
        return "tsml_eval._wip.shapelet_transform.heads"
    sampling = experiment.name in ("stc-uniform-ucr-r0", "stc-uniform-mv-r0")
    rotf = experiment.name in ("stc-caserotf-ucr-r0", "stc-caserotf-mv-r0")
    extra = experiment.name in ("stc-extra-ucr-r0", "stc-extra-mv-r0")
    floor = experiment.name in ("stc-floor-ucr-r0", "stc-floor-mv-r0")
    fill = experiment.name in ("stc-fill-ucr-r0", "stc-fill-mv-r0")
    credit = experiment.name in ("stc-credit-ucr-r0", "stc-credit-mv-r0")
    hilbert = experiment.name in ("stc-hilbert-ucr-r0", "stc-hilbert-mv-r0")
    diffs = experiment.name in ("stc-diff-ucr-r0", "stc-diff-mv-r0")
    alphas = experiment.name in ("stc-alpha-ucr-r0", "stc-alpha-mv-r0")
    checkpoint = experiment.name in ("stc-c1-ucr-r0-29", "stc-c1-mv-r0-29")
    # C1 on the problems excluded earlier as slow, without saving transforms.
    slow = experiment.name in ("stc-c1-slow-ucr-r0-29", "stc-c1-slow-mv-r0-29")
    # C2 writes a train file on every split, so the runner must ask for it.
    c2 = experiment.name in ("stc-c2-ucr-r0-29", "stc-c2-mv-r0-29")
    # C2 with two simple rotation forest heads on the same features per task.
    rotf_heads = experiment.name in (
        "stc-rotf-heads-ucr-r0-29",
        "stc-rotf-heads-mv-r0-29",
    )
    # C3: the vote head on the C1 transform over 30 resamples, and on the Diff
    # representations at split 0. Both write train files for every output.
    fill_c3 = experiment.name in ("stc-c3-ucr142-r0-29", "stc-c3-mv66-r0-29")
    c3 = fill_c3 or experiment.name in ("stc-c3-ucr-r0-29", "stc-c3-mv-r0-29")
    c3_eeg = experiment.name == "stc-c3-eeg-core90-r0"
    c3_diff = experiment.name in ("stc-c3-diff-ucr-r0", "stc-c3-diff-mv-r0")
    # C3 with multi-channel shapelets, Multiverse only (UCR has one channel).
    c3_mc = experiment.name == "stc-c3-mc-mv-r0"
    # Next studies (NEXT_EXPERIMENTS.md), split 0 with a same-cluster STC-C3
    # baseline: more draws on both collections, random channel counts on the
    # Multiverse only.
    c3_next = experiment.name in ("stc-c3-next-ucr-r0", "stc-c3-next-mv-r0")
    # Bigger dictionaries from the same draws, UCR split 0, with STC-C3 beside.
    c3_dict = experiment.name == "stc-c3-dict-ucr-r0"
    # Low-memory STRIDE 0.2, alone and scoring on a sample, with 0.2 beside.
    c3_lean_dict = experiment.name == "stc-c3-lean-k2000-ucr-r0"
    c3_lean = c3_lean_dict or experiment.name == "stc-c3-lean-ucr-r0"
    # Study C, dynamic caps: leave-one-out stopping on both collections, the
    # channel-scaled maximum (alone and with stopping) on the Multiverse only.
    c3_stop = experiment.name in ("stc-c3-stop-ucr-r0", "stc-c3-stop-mv-r0")
    # Study C over resamples 1-29, vote output only: Stop on UCR, Stop and
    # Stop-MaxD on the Multiverse, read against C3-STRIDE-0.1's STC-C3.
    # One to three random channels per shapelet, run the same way on the Multiverse.
    c3_mcr3_r = experiment.name == "stc-c3-mcr3-mv-r1-29"
    c3_stop_r = c3_mcr3_r or experiment.name in (
        "stc-c3-stop-ucr-r1-29",
        "stc-c3-stop-mv-r1-29",
    )
    c3_cov = experiment.name == "stc-c3-cov-mv-r0"
    c3_mcr3ts = experiment.name in (
        "stc-c3-mcr3ts-eeg-core90-r0",
        "stc-c3-mcr3ts-mv66-r0",
    )
    c3_mcr3_d20k = experiment.name == "stc-c3-mcr3-d20k-mv-r0"
    # Univariate wrap-up: the STC-C3 transform with 500 trees in SimpleRotF
    # (--c3-trees writes only STC-C3-T500), all 30 resamples, with train files.
    # The split-0 version runs on the fast kernels, read against the STC-C3-Fast
    # files of stc-speed-ucr-r0-29.
    c3_trees = experiment.name in ("stc-c3-t500-ucr-r0-29", "stc-c3-t500-ucr-r0")
    # First differences beside raw and Hilbert, all 30 resamples, vote only.
    # STRIDE 0.4 is run the same way on UCR 142 and Multiverse core 66.
    c3_v4 = experiment.name in (
        "stc-c3-lean-s1000-k2000-ucr-r0-29",
        "stc-c3-lean-s1000-k2000-mv66-r0-29",
    )
    # STRIDE 0.4 with 1 to 3 channels per shapelet, Multiverse core 66.
    c3_v4_channels = experiment.name == "stc-c3-lean-s1000-k2000-mcr3-mv66-r0-29"
    # STRIDER 1.0 with one channel and with 1 to 3 channels, EEG core 90, split 0.
    c3_v4_eeg = experiment.name == "stc-c3-lean-s1000-k2000-mcr3-eeg-core90-r0"
    # STRIDER 1.0 with the corrected pooling kernels, both collections, split 0.
    c3_kernels = experiment.name in (
        "stc-strider-kernels-ucr-r0",
        "stc-strider-kernels-mv66-r0",
    )
    # STRIDER 1.0 with other ranking measures or shapelets across representations.
    c3_select = experiment.name == "stc-strider-select-ucr-r0"
    # STRIDER with several shapelet lengths in place of 11 points.
    c3_lengths_mv = experiment.name == "stc-strider-lengths-mv66-r0"
    c3_lengths = c3_lengths_mv or experiment.name == "stc-strider-lengths-ucr-r0"
    # Ablation of STRIDER, split 0. The floor runs only where it adds shapelets.
    c3_ablation = experiment.name in (
        "stc-strider-ablation-ucr-r0",
        "stc-strider-ablation-mv66-r0",
        "stc-strider-ablation-floor-ucr-r0",
        "stc-strider-ablation-floor-mv-r0",
    )
    c3_diff_r = (
        c3_v4
        or c3_v4_channels
        or experiment.name == "stc-c3-diff-hilbert-ucr-r0-29"
    )
    resampled = checkpoint or slow or c2 or rotf_heads or c3 or c3_diff_r
    resampled = resampled or experiment.name == "stc-c3-t500-ucr-r0-29"
    if (
        c3_eeg
        or c3_v4_eeg
        or c3_kernels
        or c3_select
        or c3_lengths
        or c3_ablation
        or c3_diff
        or c3_mc
        or c3_next
        or c3_dict
        or c3_lean
        or c3_stop
        or c3_stop_r
        or c3_cov
        or c3_mcr3ts
        or c3_mcr3_d20k
        or floor
        or fill
        or credit
        or hilbert
        or diffs
        or alphas
        or resampled
        or c3_trees
        or extra
        or rotf
        or sampling
        or experiment.name in ("stc-rank-ucr-r0", "stc-rank-mv-r0")
    ):
        if __package__:
            from ._quality_study import (
                ALPHA_ARMS,
                CHECKPOINT_ARMS,
                CHECKPOINT_THREE,
                CHECKPOINT_THREE_ABLATION_ARMS,
                CHECKPOINT_THREE_ABLATION_CHANNEL_ARMS,
                CHECKPOINT_THREE_DICTIONARY_ARMS,
                CHECKPOINT_THREE_DIFF_ARMS,
                CHECKPOINT_THREE_DIFF_HILBERT,
                CHECKPOINT_THREE_DRAW_ARMS,
                CHECKPOINT_THREE_LEAN_ARMS,
                CHECKPOINT_THREE_LEAN_BOTH,
                CHECKPOINT_THREE_LEAN_CHANNELS,
                CHECKPOINT_THREE_LEAN_DICTIONARY,
                CHECKPOINT_THREE_MCR3_D20K,
                CHECKPOINT_THREE_LENGTH_ARMS,
                CHECKPOINT_THREE_LENGTH_CHANNEL_ARMS,
                CHECKPOINT_THREE_MULTICHANNEL_ARMS,
                CHECKPOINT_THREE_RANDOM_CHANNEL_ARMS,
                CHECKPOINT_THREE_RESAMPLED_STOP,
                CHECKPOINT_THREE_SELECT_ARMS,
                CHECKPOINT_THREE_STOP_ARMS,
                CHECKPOINT_TWO,
                CLASS_FLOOR,
                CREDIT_FLOOR,
                EXTRA_TREES,
                HILBERT_FLOOR,
                RANDOM_FILL,
                RANKS,
                REPRESENTATION_ARMS,
                ROTF_ARMS,
                UNIFORM_CASE,
            )
        else:
            from _quality_study import (
                ALPHA_ARMS,
                CHECKPOINT_ARMS,
                CHECKPOINT_THREE,
                CHECKPOINT_THREE_ABLATION_ARMS,
                CHECKPOINT_THREE_ABLATION_CHANNEL_ARMS,
                CHECKPOINT_THREE_DICTIONARY_ARMS,
                CHECKPOINT_THREE_DIFF_ARMS,
                CHECKPOINT_THREE_DIFF_HILBERT,
                CHECKPOINT_THREE_DRAW_ARMS,
                CHECKPOINT_THREE_LEAN_ARMS,
                CHECKPOINT_THREE_LEAN_BOTH,
                CHECKPOINT_THREE_LEAN_CHANNELS,
                CHECKPOINT_THREE_LEAN_DICTIONARY,
                CHECKPOINT_THREE_MCR3_D20K,
                CHECKPOINT_THREE_LENGTH_ARMS,
                CHECKPOINT_THREE_LENGTH_CHANNEL_ARMS,
                CHECKPOINT_THREE_MULTICHANNEL_ARMS,
                CHECKPOINT_THREE_RANDOM_CHANNEL_ARMS,
                CHECKPOINT_THREE_RESAMPLED_STOP,
                CHECKPOINT_THREE_SELECT_ARMS,
                CHECKPOINT_THREE_STOP_ARMS,
                CHECKPOINT_TWO,
                CLASS_FLOOR,
                CREDIT_FLOOR,
                EXTRA_TREES,
                HILBERT_FLOOR,
                RANDOM_FILL,
                RANKS,
                REPRESENTATION_ARMS,
                ROTF_ARMS,
                UNIFORM_CASE,
            )
        if checkpoint or slow:
            expected = set(CHECKPOINT_ARMS)
        elif c2 or rotf_heads:
            expected = {CHECKPOINT_TWO}
        elif c3 or c3_eeg or c3_trees:
            expected = {CHECKPOINT_THREE}
        elif c3_select:
            expected = {CHECKPOINT_THREE_LEAN_BOTH, *CHECKPOINT_THREE_SELECT_ARMS}
        elif c3_ablation:
            ucr = "-ucr-" in experiment.name
            arms = (
                CHECKPOINT_THREE_ABLATION_ARMS
                if ucr
                else CHECKPOINT_THREE_ABLATION_CHANNEL_ARMS
            )
            floor_only = "-floor-" in experiment.name
            expected = {a for a in arms if a.endswith("-NoFloor") == floor_only}
            if not ucr and not floor_only:
                # UCR reads against StriderKernels-UCR-r0.
                expected.add(CHECKPOINT_THREE_LEAN_CHANNELS)
        elif c3_lengths:
            expected = set(
                CHECKPOINT_THREE_LENGTH_CHANNEL_ARMS
                if c3_lengths_mv
                else CHECKPOINT_THREE_LENGTH_ARMS
            )
        elif c3_v4 or c3_kernels:
            expected = {CHECKPOINT_THREE_LEAN_BOTH}
        elif c3_v4_eeg:
            expected = {CHECKPOINT_THREE_LEAN_BOTH, CHECKPOINT_THREE_LEAN_CHANNELS}
        elif c3_v4_channels:
            expected = {CHECKPOINT_THREE_LEAN_CHANNELS}
        elif c3_diff_r:
            expected = {CHECKPOINT_THREE_DIFF_HILBERT}
        elif c3_diff:
            expected = set(CHECKPOINT_THREE_DIFF_ARMS)
        elif c3_mc:
            expected = set(CHECKPOINT_THREE_MULTICHANNEL_ARMS)
        elif c3_cov:
            expected = {
                CHECKPOINT_THREE,
                CHECKPOINT_THREE + "-Couple",
                CHECKPOINT_THREE + "-TS",
            }
        elif c3_mcr3ts:
            expected = {
                CHECKPOINT_THREE + "-MCR3",
                CHECKPOINT_THREE + "-TS",
                CHECKPOINT_THREE + "-MCR3-TS",
            }
        elif c3_mcr3_d20k:
            expected = {CHECKPOINT_THREE_MCR3_D20K}
        elif c3_next:
            expected = {CHECKPOINT_THREE, *CHECKPOINT_THREE_DRAW_ARMS}
            if experiment.name.endswith("-mv-r0"):
                expected |= set(CHECKPOINT_THREE_RANDOM_CHANNEL_ARMS)
        elif c3_dict:
            expected = {CHECKPOINT_THREE, *CHECKPOINT_THREE_DICTIONARY_ARMS}
        elif c3_lean_dict:
            expected = {CHECKPOINT_THREE + "-Lean", CHECKPOINT_THREE_LEAN_DICTIONARY}
        elif c3_lean:
            expected = {CHECKPOINT_THREE_DIFF_HILBERT, *CHECKPOINT_THREE_LEAN_ARMS}
        elif c3_stop:
            expected = {CHECKPOINT_THREE, "STC-C3-Stop"}
            if experiment.name.endswith("-mv-r0"):
                expected = {CHECKPOINT_THREE, *CHECKPOINT_THREE_STOP_ARMS}
        elif c3_mcr3_r:
            expected = {CHECKPOINT_THREE + "-MCR3"}
        elif c3_stop_r:
            expected = set(CHECKPOINT_THREE_RESAMPLED_STOP)
            if experiment.name.startswith("stc-c3-stop-ucr"):
                expected = {CHECKPOINT_THREE + "-Stop"}
        elif alphas:
            expected = set(ALPHA_ARMS)
        elif diffs:
            expected = set(REPRESENTATION_ARMS)
        elif hilbert:
            expected = {HILBERT_FLOOR}
        elif credit:
            expected = {CREDIT_FLOOR}
        elif fill:
            expected = {RANDOM_FILL}
        elif floor:
            expected = {CLASS_FLOOR}
        elif extra:
            expected = {EXTRA_TREES}
        elif rotf:
            expected = set(ROTF_ARMS)
        elif sampling:
            expected = {UNIFORM_CASE}
        else:
            expected = set(RANKS)
        if (
            experiment.task != "stc-comparison"
            or experiment.resamples
            != (
                tuple(range(1, 30))
                if c3_stop_r
                else tuple(range(30)) if resampled else (0,)
            )
            or experiment.extra_args
            != (
                ("--no-transforms",)
                if slow
                else ("--simple-heads",)
                if rotf_heads
                else ("--c3-trees",)
                if c3_trees
                else ("--c3-only",)
                if fill_c3
                or c3_stop_r
                or c3_diff_r
                or c3_lean
                or c3_v4_eeg
                or c3_kernels
                or c3_select
                or c3_lengths
                or c3_ablation
                else ()
            )
            or getattr(experiment, "train_files", False)
            != (
                c2
                or rotf_heads
                or c3
                or c3_eeg
                or c3_v4_eeg
                or c3_kernels
                or c3_select
                or c3_lengths
                or c3_ablation
                or c3_diff
                or c3_mc
                or c3_next
                or c3_dict
                or c3_lean
                or c3_stop
                or c3_stop_r
                or c3_cov
                or c3_mcr3ts
                or c3_mcr3_d20k
                or c3_trees
                or c3_diff_r
            )
            or experiment.n_jobs != 1
            or {e.name for e in experiment.estimators} != expected
        ):
            raise ValueError("Unexpected ranking experiment")
        return "tsml_eval._wip.shapelet_transform.compare"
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
            "stc-steps-ucr-r0": ("--stc-steps",),
            "stc-steps-mv-r0": ("--stc-steps",),
            "stc-mixed-ucr-r0": ("--stc-mixed",),
            "stc-mixed-mv-r0": ("--stc-mixed",),
            "stc-occurrence-ucr-r0": ("--stc-occurrence",),
            "stc-occurrence-mv-r0": ("--stc-occurrence",),
            "stc-adaptive-ucr-r0": ("--stc-adaptive",),
            "stc-adaptive-mv-r0": ("--stc-adaptive",),
            "stc-pool-ucr-r0": ("--stc-pool",),
            "stc-pool-mv-r0": ("--stc-pool",),
            "stc-calib-ucr-r0": ("--stc-calib",),
            "stc-calib-mv-r0": ("--stc-calib",),
        }.get(experiment.name, ())
        or experiment.n_jobs != 1
        or [e.name for e in experiment.estimators] != ["STC"]
    ):
        raise ValueError("Unexpected STC experiment or resample range")
    return "tsml_eval._wip.shapelet_transform.compare"


C3_EXPERIMENTS = (
    "stc-c3-ucr-r0-29",
    "stc-c3-mv-r0-29",
    "stc-c3-diff-ucr-r0",
    "stc-c3-diff-mv-r0",
    "stc-c3-mc-mv-r0",
    "stc-c3-next-ucr-r0",
    "stc-c3-next-mv-r0",
    "stc-c3-dict-ucr-r0",
    "stc-c3-stop-ucr-r0",
    "stc-c3-stop-mv-r0",
    "stc-c3-cov-mv-r0",
    "stc-c3-mcr3ts-eeg-core90-r0",
    "stc-c3-mcr3ts-mv66-r0",
    "stc-c3-eeg-core90-r0",
    "stc-c3-mcr3-d20k-mv-r0",
)


def configure(runner):
    """Require all outputs from each paired intervention before completion."""
    if __package__:
        from . import _quality_study as study
    else:
        import _quality_study as study

    original = runner.result_files

    def result_files(experiment, task):
        if experiment.name in TRAIN_EXPERIMENTS:
            test = original(experiment, task)[0]
            return [test, test.with_name("trainResample0.csv")]
        if experiment.name == REGRESSION_EXPERIMENT:
            files = original(experiment, task)
            for head in ("-Forest", "-Ridge"):
                part = replace(task, estimator=task.estimator + head)
                test = original(experiment, part)[0]
                files += [test, test.with_name("trainResample0.csv")]
            return files
        names = {
            "stc-quality-r0": study.SELECTORS,
            "stc-width-r0": study.WIDTH_ARMS,
            "stc-dilation-r0": study.DILATION_ARMS,
            "stc-dilation-r1-29": study.CONFIRM_ARMS,
            "stc-multiverse-r0": study.CONFIRM_ARMS,
            "stc-steps-ucr-r0": study.STEP_ARMS,
            "stc-steps-mv-r0": study.STEP_ARMS,
            "stc-mixed-ucr-r0": study.MIXED_ARMS,
            "stc-mixed-mv-r0": study.MIXED_ARMS,
            "stc-occurrence-ucr-r0": study.OCCURRENCE_ARMS,
            "stc-occurrence-mv-r0": study.OCCURRENCE_ARMS,
            "stc-adaptive-ucr-r0": study.ADAPTIVE_ARMS,
            "stc-adaptive-mv-r0": study.ADAPTIVE_ARMS,
            "stc-pool-ucr-r0": study.POOL_ARMS,
            "stc-pool-mv-r0": study.POOL_ARMS,
            "stc-calib-ucr-r0": study.CALIB_ARMS,
            "stc-calib-mv-r0": study.CALIB_ARMS,
            "stc-rotf-heads-ucr-r0-29": (study.CHECKPOINT_TWO, *study.SIMPLE_HEAD_ARMS),
            "stc-rotf-heads-mv-r0-29": (study.CHECKPOINT_TWO, *study.SIMPLE_HEAD_ARMS),
            "stc-c3-t500-ucr-r0-29": (study.CHECKPOINT_THREE_TREES,),
            "stc-c3-t500-ucr-r0": (study.CHECKPOINT_THREE_TREES,),
        }
        if experiment.name in SPEED_EXPERIMENTS:
            # speed.py writes this arm last.
            names[experiment.name] = ("STC-C3-Fast",)
        if experiment.name in C3_EXPERIMENTS:
            names[experiment.name] = study.checkpoint_three_outputs(task.estimator)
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
