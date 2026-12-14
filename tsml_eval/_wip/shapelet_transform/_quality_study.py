"""Study labels shared with the standard-library Slurm controller."""

WIDTH_ARMS = ("Batch-Full", "Batch-Matched")

# name -> (quality_measure, exclude_source)
SELECTORS = {
    "Batch-IG": ("information_gain", False),
    "Batch-BinaryF": ("binary_f", False),
    "Batch-F": ("f_statistic", False),
    "Batch-AUC": ("auc", False),
    "Batch-Random": ("random", False),
    "Batch-IG-NoSource": ("information_gain", True),
}
