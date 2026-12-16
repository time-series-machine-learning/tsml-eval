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
ADAPTIVE_ARMS = (
    OCCURRENCE_ARMS[0],
    "STC-Adaptive",
    OCCURRENCE_ARMS[1],
    "STC-Adaptive-Count",
)


def check_pool_pairing(metadata):
    """Check all proposal streams and both controlled comparisons."""
    rows = [metadata[name] for name in POOL_ARMS]
    for key in (
        "proposal_sha256",
        "calibration_sha256",
        "raw_candidates",
        "dilated_candidates",
        "draws",
    ):
        if len({row[key] for row in rows}) != 1:
            raise ValueError(f"Unpaired pooling inputs ({key})")
    for key in ("dictionary_sha256", "thresholds_sha256"):
        if rows[0][key] != rows[1][key]:
            raise ValueError(f"Unpaired ED controls ({key})")
    if rows[3]["candidate_cutoffs_sha256"] != rows[4]["candidate_cutoffs_sha256"]:
        raise ValueError("Unpaired dot product thresholds")
    for name, row in zip(POOL_ARMS, rows, strict=True):
        if (
            (row["response"], row["occurrence"], row["ranking"]) != POOL_DESIGNS[name]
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
