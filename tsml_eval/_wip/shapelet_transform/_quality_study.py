"""Phase 2 selector names shared with the standard-library Slurm controller."""

# name -> (quality_measure, exclude_source)
SELECTORS = {
    "Batch-IG": ("information_gain", False),
    "Batch-BinaryF": ("binary_f", False),
    "Batch-F": ("f_statistic", False),
    "Batch-AUC": ("auc", False),
    "Batch-Random": ("random", False),
    "Batch-IG-NoSource": ("information_gain", True),
}
