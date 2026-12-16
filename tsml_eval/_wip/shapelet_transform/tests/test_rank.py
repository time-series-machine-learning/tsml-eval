"""Verify identical pooling inputs across the quality study."""

import numpy as np
from numpy.testing import assert_array_equal

from tsml_eval._wip.shapelet_transform._quality_study import RANKS
from tsml_eval._wip.shapelet_transform._shapelet_quality import (
    QUALITY_MEASURES,
    _shapelet_quality,
)
from tsml_eval._wip.shapelet_transform.pooling import PoolingTransform


def test_rank_replay():
    X = np.random.default_rng(11).normal(size=(18, 2, 32))
    y = np.arange(18) % 3
    hashes = set()
    for name, (measure, exclude) in RANKS.items():
        m = PoolingTransform(name, n_shapelet_samples=211, max_shapelets=60)
        features = m.fit_transform(X, y)
        assert_array_equal(features, m.transform(X))
        hashes.add(
            (
                m.proposal_sha256_,
                m.pool_stats_["candidate_cutoffs_sha256"],
                m.pool_stats_["calibration_sha256"],
            )
        )
        for j, s in enumerate(m.shapelets):
            if measure == "random":
                assert (
                    s[0]
                    == 1 - np.random.default_rng([0, 4]).random(211)[m.draw_ids_[j]]
                )
            else:
                args = (
                    y,
                    s[5],
                    m._class_counts,
                    m._klog,
                    QUALITY_MEASURES[measure],
                    s[4] if exclude else -1,
                )
                assert s[0] == max(
                    _shapelet_quality(-features[:, i], *args)
                    for i in (j, j + len(m.shapelets))
                )
    assert len(hashes) == 1
