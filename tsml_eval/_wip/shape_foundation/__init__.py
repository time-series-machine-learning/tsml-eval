"""Wrappers for pretrained shape-based foundation models.

UniShape (Liu et al., AAAI 2026) and VQShape (Wen et al., NeurIPS 2024) as aeon
classifiers. The network code and weights are the authors' own, read from an
external checkout (see ``_external.py`` and ``README.md``); only the training and
evaluation protocol is ours. Both models were pretrained on the archives' original
train splits, so only resample 0 is a clean test.
"""

__all__ = ["UniShapeClassifier", "VQShapeClassifier"]

from tsml_eval._wip.shape_foundation._unishape import UniShapeClassifier
from tsml_eval._wip.shape_foundation._vqshape import VQShapeClassifier
