"""Clean-room PyTorch ports of deep shapelet-based time series classifiers.

SBM and InterpGN (Wen et al. 2025), ShapeConv (Qu et al. 2024), CSL (Liang et
al. 2023), SoftShape (Liu et al. 2025) and MILLET (Early et al. 2024), written
from the papers as aeon classifiers. PyTorch is a soft dependency: the package
imports without it, and the estimators raise on construction if it is missing.
"""

__all__ = [
    "CSLClassifier",
    "InterpGNClassifier",
    "MILLETClassifier",
    "SBMClassifier",
    "ShapeConvClassifier",
    "SoftShapeClassifier",
]

from tsml_eval._wip.deep_shapelets._csl import CSLClassifier
from tsml_eval._wip.deep_shapelets._interpgn import InterpGNClassifier, SBMClassifier
from tsml_eval._wip.deep_shapelets._millet import MILLETClassifier
from tsml_eval._wip.deep_shapelets._shapeconv import ShapeConvClassifier
from tsml_eval._wip.deep_shapelets._softshape import SoftShapeClassifier
