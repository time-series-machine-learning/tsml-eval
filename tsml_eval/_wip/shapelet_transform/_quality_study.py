"""Study labels shared with the standard-library Slurm controller."""

WIDTH_ARMS = ("Batch-Full", "Batch-Matched")
STEP_ARMS = ("STC-Batch", "STC-Batch-Dilated", "STC-Batch-Dilated-FixedLength")
MIXED_ARMS = (STEP_ARMS[2], "STC-Mixed", "STC-Mixed-AllowOverlap")
OCCURRENCE_ARMS = (MIXED_ARMS[2], "STC-Mixed-Overlap-Count", "STC-Mixed-Overlap-PPV")
# Response, second feature, candidate ranking.
POOL_DESIGNS = {
    "STC-ED-Count": ("distance", "count", "min"),
    "STC-ED-PPV": ("distance", "ppv", "min"),
    "STC-CorrectedMax-PPV": ("corrected", "ppv", "max"),
    "STC-Max-PPV": ("dot", "ppv", "max"),
    "STC-Max-PPV-BothIG": ("dot", "ppv", "best_ig"),
}
POOL_ARMS = tuple(POOL_DESIGNS)
CALIB_RULES = {
    base + suffix: rule
    for base in POOL_ARMS[3:]
    for suffix, rule in (("", "single"), ("-Global", "global"), ("-Energy", "energy"))
}
CALIB_ARMS = tuple(CALIB_RULES)
CALIB_DESIGNS = {
    name: ("dot", "ppv", "best_ig" if "BothIG" in name else "max")
    for name in CALIB_ARMS
}
ADAPTIVE_ARMS = (
    OCCURRENCE_ARMS[0],
    "STC-Adaptive",
    OCCURRENCE_ARMS[1],
    "STC-Adaptive-Count",
)


def _check_pool_inputs(metadata, designs):
    rows = [metadata[name] for name in designs]
    for key in (
        "proposal_sha256",
        "calibration_sha256",
        "raw_candidates",
        "dilated_candidates",
        "draws",
    ):
        if len({row[key] for row in rows}) != 1:
            raise ValueError(f"Unpaired pooling inputs ({key})")
    for name, row in zip(designs, rows, strict=True):
        if (
            (row["response"], row["occurrence"], row["ranking"]) != designs[name]
            or row["proba_normalisation"] != 0.8
            or row["remove_self_similar"]
            or not 0
            <= row["raw_retained"]
            <= min(row["templates"], row["raw_candidates"])
            or row["width"] != 2 * row["templates"]
            or not 0 <= row["ppv_wins_retained"] <= row["ppv_wins"] <= row["draws"]
            or (row["ranking"] != "best_ig" and row["ppv_wins"])
        ):
            raise ValueError(f"Unexpected pooling configuration for {name}")
    return rows


def check_pool_pairing(metadata):
    """Check all proposal streams and both controlled comparisons."""
    rows = _check_pool_inputs(metadata, POOL_DESIGNS)
    for key in ("dictionary_sha256", "thresholds_sha256"):
        if rows[0][key] != rows[1][key]:
            raise ValueError(f"Unpaired ED controls ({key})")
    if rows[3]["candidate_cutoffs_sha256"] != rows[4]["candidate_cutoffs_sha256"]:
        raise ValueError("Unpaired dot product thresholds")


def check_calib_pairing(metadata):
    """Only raw PPV may change before candidate ranking."""
    rows = _check_pool_inputs(metadata, CALIB_DESIGNS)
    for name, row in zip(CALIB_ARMS, rows, strict=True):
        if row["raw_ppv_rule"] != CALIB_RULES[name]:
            raise ValueError(f"Unexpected PPV rule for {name}")
        for split in ("train", "test"):
            for mode in ("raw", "norm"):
                prefix = f"{split}_{mode}_"
                n = row[prefix + "cells"]
                zero, one = row[prefix + "zeros"], row[prefix + "ones"]
                width = row["raw_retained"]
                if mode == "norm":
                    width = row["templates"] - width
                if (
                    n != width * row[split + "_cases"]
                    or min(zero, one) < 0
                    or zero + one > n
                    or not 0 <= row[prefix + "constant"] <= width
                ):
                    raise ValueError(f"Invalid PPV diagnostics for {name}")
    for key in ("train_cases", "test_cases", "norm_cutoffs_sha256"):
        if len({row[key] for row in rows}) != 1:
            raise ValueError(f"Unpaired calibration inputs ({key})")
    for key in ("dictionary_sha256", "max_sha256", "norm_ppv_sha256"):
        if len({row[key] for row in rows[:3]}) != 1:
            raise ValueError(f"Unpaired max-only controls ({key})")
    for a, b in zip(rows[:3], rows[3:], strict=True):
        if a["candidate_cutoffs_sha256"] != b["candidate_cutoffs_sha256"]:
            raise ValueError("Unpaired calibration thresholds")


def check_adaptive_pairing(metadata):
    """Verify paired proposals and that adding counts leaves discovery intact."""
    rows = [metadata[name] for name in ADAPTIVE_ARMS]
    if len({row["proposal_sha256"] for row in rows}) != 1:
        raise ValueError("Unpaired adaptive proposals")
    for distance, count in zip(rows[:2], rows[2:], strict=True):
        for key in (
            "dictionary_sha256",
            "templates",
            "raw_candidates",
            "normalisation_ties",
            "raw_retained",
            "dilated_retained",
        ):
            if distance[key] != count[key]:
                raise ValueError(f"Unpaired adaptive dictionaries ({key})")


# Each design has one independent pool. Controls reuse the first pool.
# Values are (allow dilation, mix lengths).
DILATION_DESIGNS = {
    "MinIG-Dilated": (True, False),
    "MinIG-Contiguous": (False, False),
    "MinIG-Multi-Dilated": (True, True),
    "MinIG-Multi-Contiguous": (False, True),
}
DILATION_CONTROLS = {
    "MinIG-Distance": (0,),
    "MinIG-Location": (0, 1),
    "MinIG-Count": (0, 2),
    "Random-Dilated": (0, 1, 2),
}
DILATION_ARMS = (*DILATION_DESIGNS, *DILATION_CONTROLS)

# Each method runs in a separate process to isolate peak memory.
CONFIRM_ARMS = ("MinIG-Count", "MinIG-Count-Contiguous", "MinIG-Dilated", "RDST")

# name -> (quality_measure, exclude_source)
SELECTORS = {
    "Batch-IG": ("information_gain", False),
    "Batch-BinaryF": ("binary_f", False),
    "Batch-F": ("f_statistic", False),
    "Batch-AUC": ("auc", False),
    "Batch-Random": ("random", False),
    "Batch-IG-NoSource": ("information_gain", True),
}

RANKS = {name.replace("Batch-", "STC-Rank-"): spec for name, spec in SELECTORS.items()}
# Added after the ranking study closed, so it is not one of its arms.
MI_RANK = "STC-Rank-MI"

# Same supervised ranking. Only the source case and retention budget change.
UNIFORM_CASE = "STC-BinaryF-Uniform1000"
CYCLIC_CASE = "STC-BinaryF-Cyclic1000"
SAMPLING_ARMS = (UNIFORM_CASE, CYCLIC_CASE)

# Reuse the original Binary F transform, changing only the PCA case sampler.
CASE_ROTF = "STC-BinaryF-CaseRotF"
MATCHED_ROTF = "STC-BinaryF-MatchedRotF"
SOURCE_ROTF = "STC-BinaryF-SourceRotF"
ROTF_ARMS = (CASE_ROTF, MATCHED_ROTF, SOURCE_ROTF)
EXTRA_TREES = "STC-BinaryF-ExtraTrees"
EXTRA_TREES_COUNT = 500
CLASS_FLOOR = "STC-BinaryF-Min100"
RANDOM_FILL = "STC-BinaryF-RandomFill"
# Binary F against every class, crediting each candidate to the class it
# separates best, with the same minimum of 100 per (credited) class.
# CREDIT_RANK names the ranking design only.
CREDIT_FLOOR = "STC-BestClassF-Min100"
# Binary F with the 100 minimum on the raw series plus its Hilbert transform,
# added as extra channels at the same proposal budget.
HILBERT_FLOOR = "STC-BinaryF-Min100-Hilbert"
# First differences, optionally with the Hilbert transform, each with the
# Rotation Forest head or the scaled Ridge head (suffix -Ridge).
DIFF_FLOOR = "STC-BinaryF-Min100-Diff"
DIFF_HILBERT_FLOOR = "STC-BinaryF-Min100-Diff-Hilbert"
RIDGE_SUFFIX = "-Ridge"
REPRESENTATION_ARMS = (
    DIFF_FLOOR,
    DIFF_HILBERT_FLOOR,
    DIFF_FLOOR + RIDGE_SUFFIX,
    DIFF_HILBERT_FLOOR + RIDGE_SUFFIX,
)
# RDST alpha similarity on Floor100 + Hilbert, applied when the ranked
# dictionary is rebuilt, with the Ridge control for the unpruned dictionary.
ALPHA_ARMS = {
    HILBERT_FLOOR + "-Alpha50": 0.5,
    HILBERT_FLOOR + "-Alpha100": 1.0,
    HILBERT_FLOOR + "-Alpha50" + RIDGE_SUFFIX: 0.5,
    HILBERT_FLOOR + "-Alpha100" + RIDGE_SUFFIX: 1.0,
    HILBERT_FLOOR + RIDGE_SUFFIX: None,
}
# STC checkpoint 1: the transform frozen for head development and for the
# 30-resample run with Rotation Forest and with Ridge. Split 0 of the RotF
# arm also saves the features as .ts files under <results>/Transforms.
CHECKPOINT = "STC-C1"
CHECKPOINT_ARMS = (CHECKPOINT, CHECKPOINT + RIDGE_SUFFIX)
CHECKPOINT_CONFIG = {"hilbert": True, "diff": False, "alpha": None}
# STC checkpoint 2: the C1 transform with the new default head, Rotation Forest
# whose trees use Gini on sqrt features (RotF-GiniSqrt in heads.py). It also
# writes out-of-bag train files on every split for HIVE-COTE.
CHECKPOINT_TWO = "STC-C2"
CHECKPOINT_TWO_TREE = {"criterion": "gini", "max_features": "sqrt"}
# Two simple rotation forest heads (heads.py) fitted on the same C1 features as
# C2 in each task, all with out-of-bag train files, to settle the Rotation
# Forest version over 30 resamples.
SIMPLE_HEAD_ARMS = ("STC-C1-SimpleRotF", "STC-C1-SimpleRotF-Class")
# STC checkpoint 3, STRIDE 0.1 (checkpoint name C3-STRIDE-0.1, see STRIDE.md):
# the head is a straight vote of the simple rotation forest
# and the prevalidated ridge (SimpleRotF-PreVal in heads.py), fitted on the C1
# transform. The Diff arms change only the representation, on split 0: first
# differences in place of Hilbert, or both. Each task also writes the vote with
# the class-subset forest (-Class) and the ridge alone (-PreVal), all with
# train files: the forest's out-of-bag and the ridge's leave-one-out estimates.
# The MC3 arms add multi-channel shapelets on three random channels of one
# representation (raw or Hilbert): every candidate, or half of them.
CHECKPOINT_THREE = "STC-C3"
CHECKPOINT_THREE_DIFF_ARMS = {
    CHECKPOINT_THREE + "-Diff": {"hilbert": False, "diff": True, "alpha": None},
    CHECKPOINT_THREE + "-Diff-Hilbert": {"hilbert": True, "diff": True, "alpha": None},
}
CHECKPOINT_THREE_MULTICHANNEL_ARMS = {
    CHECKPOINT_THREE + "-MC3": {
        "hilbert": True,
        "diff": False,
        "alpha": None,
        "shapelet_channels": 3,
        "proba_multichannel": 1.0,
    },
    CHECKPOINT_THREE + "-MC3-Half": {
        "hilbert": True,
        "diff": False,
        "alpha": None,
        "shapelet_channels": 3,
        "proba_multichannel": 0.5,
    },
}
# Next studies after STRIDE 0.1 (NEXT_EXPERIMENTS.md), split 0 against STC-C3.
# MCR: every candidate's channel count is uniform on 1 to 3 or 1 to 8 (capped by
# the channel count of its representation). Draws: 20,000 or 40,000 candidates
# instead of 10,000, with the same retained dictionary size.
_C3_BASE = {"hilbert": True, "diff": False, "alpha": None}
CHECKPOINT_THREE_RANDOM_CHANNEL_ARMS = {
    CHECKPOINT_THREE
    + f"-MCR{k}": {
        **_C3_BASE,
        "shapelet_channels": k,
        "proba_multichannel": 1.0,
        "channel_count": "uniform",
    }
    for k in (3, 8)
}
CHECKPOINT_THREE_DRAW_ARMS = {
    CHECKPOINT_THREE + f"-D{n // 1000}K": {**_C3_BASE, "draws": n}
    for n in (20000, 40000)
}
# A bigger dictionary from the same 10,000 draws, split 0 against STC-C3, which
# keeps min(10 n, 1,000) shapelets for n training cases before the class floor.
# Only the 1,000 changes, so problems with n <= 100 give STC-C3's own result.
CHECKPOINT_THREE_DICTIONARY_ARMS = {
    CHECKPOINT_THREE + f"-K{k}": {**_C3_BASE, "dictionary": k} for k in (2000, 4000)
}
# Study C, dynamic caps (NEXT_EXPERIMENTS.md), split 0 against STC-C3. Stop:
# leave-one-out stopping on the prevalidated ridge (_stopping.py) with the usual
# 10,000 maximum. MaxD: 10,000 x cbrt(d) draws for d input channels, no
# stopping. Stop-MaxD: stopping under a 10,000 x sqrt(d) ceiling. Draw counts
# are rounded to the 100-candidate batch.
CHECKPOINT_THREE_STOP_ARMS = {
    CHECKPOINT_THREE + "-Stop": {**_C3_BASE, "stopping": "loo"},
    CHECKPOINT_THREE + "-MaxD": {**_C3_BASE, "draws_rule": "cbrt"},
    CHECKPOINT_THREE + "-Stop-MaxD": {
        **_C3_BASE,
        "stopping": "loo",
        "draws_rule": "sqrt",
    },
}
# Study C over resamples 1-29 (vote output only): the two candidate default
# rules. On UCR (one channel) Stop-MaxD is Stop. The controls are the STC-C3
# files of C3-STRIDE-0.1.
CHECKPOINT_THREE_RESAMPLED_STOP = (
    CHECKPOINT_THREE + "-Stop",
    CHECKPOINT_THREE + "-Stop-MaxD",
)
# First differences beside raw and Hilbert over resamples 0-29, vote output only,
# after its gain at split 0 (NEXT_EXPERIMENTS.md, where Shapeleter beats STRIDE).
CHECKPOINT_THREE_DIFF_HILBERT = CHECKPOINT_THREE + "-Diff-Hilbert"
# Less memory and time for many cases, against STRIDE 0.2 (STC-C3-Diff-Hilbert).
# Lean: float32 features, the ridge fitted in blocks and no copies of the
# features, meant to give the same model up to rounding. S1000 and S500 also
# score the candidates on at most that many training cases. K2000 keeps up to
# min(10 n, 2,000) shapelets instead of min(10 n, 1,000). STRIDE 0.3 is
# STC-C3-Lean-S1000 (STRIDE.md).
_LEAN = {**CHECKPOINT_THREE_DIFF_ARMS[CHECKPOINT_THREE_DIFF_HILBERT], "lean": True}
CHECKPOINT_THREE_LEAN_ARMS = {
    CHECKPOINT_THREE + "-Lean": _LEAN,
    CHECKPOINT_THREE + "-Lean-S1000": {**_LEAN, "score_cases": 1000},
    CHECKPOINT_THREE + "-Lean-S500": {**_LEAN, "score_cases": 500},
}
CHECKPOINT_THREE_LEAN_DICTIONARY = CHECKPOINT_THREE + "-Lean-K2000"
# Candidate for STRIDE 0.4: 0.3 with the 2,000 cap.
CHECKPOINT_THREE_LEAN_BOTH = CHECKPOINT_THREE + "-Lean-S1000-K2000"
# STRIDE 0.4 with 1 to 3 random channels per shapelet, for the Multiverse. With one
# channel it is 0.4 itself.
CHECKPOINT_THREE_LEAN_CHANNELS = CHECKPOINT_THREE_LEAN_BOTH + "-MCR3"
# STRIDER 1.0 with one part changed, UCR: how candidates are ranked, or shapelets that
# span one to three of the raw, difference and Hilbert series at the same position.
CHECKPOINT_THREE_SELECT_ARMS = {
    CHECKPOINT_THREE_LEAN_BOTH + "-RankF": {"design": "STC-Rank-F"},
    CHECKPOINT_THREE_LEAN_BOTH + "-RankIG": {"design": "STC-Rank-IG"},
    CHECKPOINT_THREE_LEAN_BOTH + "-RankMI": {"design": MI_RANK},
    CHECKPOINT_THREE_LEAN_BOTH + "-RankRandom": {"design": "STC-Rank-Random"},
    CHECKPOINT_THREE_LEAN_BOTH + "-Views": {
        "shapelet_channels": 3,
        "proba_multichannel": 1.0,
        "channel_count": "uniform",
        "across_views": True,
    },
}
CHECKPOINT_THREE_SELECT_ARMS = {
    name: {**_LEAN, "score_cases": 1000, "dictionary": 2000, **change}
    for name, change in CHECKPOINT_THREE_SELECT_ARMS.items()
}
# STRIDER with several shapelet lengths in place of 11 points: equal draws from 5, 11,
# 23 and 47, or log-uniform from 3 to the shortest training case. On UCR with one
# channel, on the Multiverse with 1 to 3.
LENGTH_SUFFIXES = {"-LenSet": "set", "-LenLog": "log"}
CHECKPOINT_THREE_LENGTH_ARMS = {
    CHECKPOINT_THREE_LEAN_BOTH + suffix: {
        **_LEAN,
        "score_cases": 1000,
        "dictionary": 2000,
        "lengths": rule,
    }
    for suffix, rule in LENGTH_SUFFIXES.items()
}
CHECKPOINT_THREE_LENGTH_CHANNEL_ARMS = {
    CHECKPOINT_THREE_LEAN_CHANNELS + suffix: {
        **CHECKPOINT_THREE_RANDOM_CHANNEL_ARMS[CHECKPOINT_THREE + "-MCR3"],
        **_LEAN,
        "score_cases": 1000,
        "dictionary": 2000,
        "lengths": rule,
    }
    for suffix, rule in LENGTH_SUFFIXES.items()
}
# Ablation of STRIDER: each arm removes or replaces one part. NoFloor runs only on the
# problems where the floor adds shapelets, and random ranking on the Multiverse only
# (UCR has it in CHECKPOINT_THREE_SELECT_ARMS).
ABLATIONS = {
    "-NoHilbert": {"hilbert": False},
    "-NoDiff": {"diff": False},
    "-RawOnly": {"hilbert": False, "diff": False},
    "-NoDilation": {"use_dilation": False},
    "-AllNorm": {"proba_normalisation": 1.0},
    "-NoNorm": {"proba_normalisation": 0.0},
    "-MaxOnly": {"features": "max"},
    "-PPVOnly": {"features": "ppv"},
    "-RidgeOnly": {"head": "STC-C1-Ridge-PreVal"},
    "-ForestOnly": {"head": "STC-C1-SimpleRotF"},
    "-NoFloor": {"min_per_class": 0},
}
CHECKPOINT_THREE_ABLATION_ARMS = {
    CHECKPOINT_THREE_LEAN_BOTH + suffix: {
        **_LEAN,
        "score_cases": 1000,
        "dictionary": 2000,
        **change,
    }
    for suffix, change in ABLATIONS.items()
}
CHECKPOINT_THREE_ABLATION_CHANNEL_ARMS = {
    CHECKPOINT_THREE_LEAN_CHANNELS + suffix: {
        **CHECKPOINT_THREE_RANDOM_CHANNEL_ARMS[CHECKPOINT_THREE + "-MCR3"],
        **_LEAN,
        "score_cases": 1000,
        "dictionary": 2000,
        **change,
    }
    for suffix, change in {
        **ABLATIONS,
        "-RankRandom": {"design": "STC-Rank-Random"},
    }.items()
}
# The same for STRIDER 1.0, which draws four lengths (ablation.py runs them).
FINAL_ABLATION_ARMS = {
    base + suffix: {**arms[base], **change}
    for base, arms in (
        (CHECKPOINT_THREE_LEAN_BOTH + "-LenSet", CHECKPOINT_THREE_LENGTH_ARMS),
        (
            CHECKPOINT_THREE_LEAN_CHANNELS + "-LenSet",
            CHECKPOINT_THREE_LENGTH_CHANNEL_ARMS,
        ),
    )
    for suffix, change in {
        **ABLATIONS,
        "-RankRandom": {"design": "STC-Rank-Random"},
    }.items()
}
# STRIDER with differences between channels as a fourth representation, Multiverse
# (CHANNEL_DIFFERENCE.md): as they are, or after dividing each channel by its spread.
CHANNEL_DIFFERENCE_ARMS = {
    CHECKPOINT_THREE_LEAN_CHANNELS
    + suffix: {
        **CHECKPOINT_THREE_LENGTH_CHANNEL_ARMS[
            CHECKPOINT_THREE_LEAN_CHANNELS + "-LenSet"
        ],
        "channel_difference": rule,
    }
    for suffix, rule in (
        ("-LenSet-ChanDiff", "raw"),
        ("-LenSet-ChanDiffScaled", "scaled"),
    )
}
CHECKPOINT_THREE_RESAMPLED = (
    *CHECKPOINT_THREE_RESAMPLED_STOP,
    CHECKPOINT_THREE + "-MCR3",
    CHECKPOINT_THREE_DIFF_HILBERT,
    *CHECKPOINT_THREE_LEAN_ARMS,
    CHECKPOINT_THREE_LEAN_DICTIONARY,
    CHECKPOINT_THREE_LEAN_BOTH,
    CHECKPOINT_THREE_LEAN_CHANNELS,
    *CHECKPOINT_THREE_SELECT_ARMS,
    *CHECKPOINT_THREE_LENGTH_ARMS,
    *CHECKPOINT_THREE_LENGTH_CHANNEL_ARMS,
    *CHECKPOINT_THREE_ABLATION_ARMS,
    *CHECKPOINT_THREE_ABLATION_CHANNEL_ARMS,
    *FINAL_ABLATION_ARMS,
    *CHANNEL_DIFFERENCE_ARMS,
)
DRAWS_RULES = {"cbrt": 1 / 3, "sqrt": 1 / 2}


def channel_draws(draws, channels, rule):
    """Maximum draws for ``channels`` input channels, a multiple of 100."""
    return int(round(draws * channels ** DRAWS_RULES[rule] / 100)) * 100


# Covariance / coupling study (COVARIANCE.md) and MCR3 + TS combination,
# split 0 against STC-C3: Couple appends sliding correlation series; TS adds
# global log-Euclidean tangent-space features to the ridge only; MCR3-TS
# combines 1 to 3 uniform multi-channel shapelets with TS into the ridge only.
CHECKPOINT_THREE_COVARIANCE_ARMS = {
    CHECKPOINT_THREE + "-Couple": {**_C3_BASE, "coupling": "correlation"},
    CHECKPOINT_THREE + "-TS": {**_C3_BASE, "tangent_space": True},
    CHECKPOINT_THREE + "-Couple-Cov": {**_C3_BASE, "coupling": "covariance"},
    CHECKPOINT_THREE + "-MCR3-TS": {
        **_C3_BASE,
        "shapelet_channels": 3,
        "proba_multichannel": 1.0,
        "channel_count": "uniform",
        "tangent_space": True,
    },
}
CHECKPOINT_THREE_MCR3_D20K = CHECKPOINT_THREE + "-MCR3-D20K"
CHECKPOINT_THREE_ARMS = {
    CHECKPOINT_THREE: dict(_C3_BASE),
    **CHECKPOINT_THREE_DIFF_ARMS,
    **CHECKPOINT_THREE_MULTICHANNEL_ARMS,
    **CHECKPOINT_THREE_RANDOM_CHANNEL_ARMS,
    **CHECKPOINT_THREE_DRAW_ARMS,
    **CHECKPOINT_THREE_DICTIONARY_ARMS,
    **CHECKPOINT_THREE_STOP_ARMS,
    **CHECKPOINT_THREE_LEAN_ARMS,
    CHECKPOINT_THREE_LEAN_DICTIONARY: {**_LEAN, "dictionary": 2000},
    CHECKPOINT_THREE_LEAN_BOTH: {**_LEAN, "score_cases": 1000, "dictionary": 2000},
    **CHECKPOINT_THREE_SELECT_ARMS,
    **CHECKPOINT_THREE_LENGTH_ARMS,
    **CHECKPOINT_THREE_LENGTH_CHANNEL_ARMS,
    **CHECKPOINT_THREE_ABLATION_ARMS,
    **CHECKPOINT_THREE_ABLATION_CHANNEL_ARMS,
    **FINAL_ABLATION_ARMS,
    **CHANNEL_DIFFERENCE_ARMS,
    CHECKPOINT_THREE_LEAN_CHANNELS: {
        **CHECKPOINT_THREE_RANDOM_CHANNEL_ARMS[CHECKPOINT_THREE + "-MCR3"],
        **_LEAN,
        "score_cases": 1000,
        "dictionary": 2000,
    },
    **CHECKPOINT_THREE_COVARIANCE_ARMS,
    CHECKPOINT_THREE_MCR3_D20K: {
        **_C3_BASE,
        "shapelet_channels": 3,
        "proba_multichannel": 1.0,
        "channel_count": "uniform",
        "draws": 20000,
    },
}
CHECKPOINT_THREE_HEAD = "STC-C1-SimpleRotF-PreVal"
CHECKPOINT_THREE_EXTRA = {
    "-Class": "STC-C1-SimpleRotF-Class-PreVal",
    "-PreVal": "STC-C1-Ridge-PreVal",
}


# Univariate wrap-up (NEXT_EXPERIMENTS.md): does SimpleRotF with 500 trees beat
# 200? compare.py --c3-trees fits STC-C3 and writes only STC-C3-T500, the vote
# with 500 trees on the same transform, with train files. The first 200 of the
# 500 trees are STC-C3's own (heads.SIMPLE_500), so only the extra 300 differ.
CHECKPOINT_THREE_TREES = CHECKPOINT_THREE + "-T500"
CHECKPOINT_THREE_TREES_HEAD = "STC-C1-SimpleRotF500-PreVal"


def checkpoint_three_outputs(rank):
    """The result names one C3 task writes: the vote, then the extra heads."""
    return (rank, *(rank + suffix for suffix in CHECKPOINT_THREE_EXTRA))


CREDIT_RANK = "STC-Rank-BestClassF"
