"""Study labels shared with the standard-library Slurm controller."""

WIDTH_ARMS = ("Batch-Full", "Batch-Matched")
STEP_ARMS = ("STC-Batch", "STC-Batch-Dilated", "STC-Batch-Dilated-FixedLength")
MIXED_ARMS = (STEP_ARMS[2], "STC-Mixed", "STC-Mixed-AllowOverlap")
OCCURRENCE_ARMS = (MIXED_ARMS[2], "STC-Mixed-Overlap-Count", "STC-Mixed-Overlap-PPV")
ADAPTIVE_ARMS = (
    OCCURRENCE_ARMS[0],
    "STC-Adaptive",
    OCCURRENCE_ARMS[1],
    "STC-Adaptive-Count",
)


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
