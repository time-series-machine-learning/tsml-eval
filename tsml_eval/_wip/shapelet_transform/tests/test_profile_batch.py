"""Check the instrumented replay against the production transform."""

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import BatchShapeletTransform
from tsml_eval._wip.shapelet_transform.profile_batch import replay, workload


@pytest.mark.parametrize("length", [20, None])
@pytest.mark.parametrize("step", [None, 4])
def test_replay(length, step):
    """Include partial batches, multichannel input and non-consecutive labels."""
    X, y, _ = workload(20, 2, length)
    y = y * 3 + 10
    model = BatchShapeletTransform(
        n_shapelet_samples=47,
        batch_size=11,
        max_shapelets=12,
        random_state=42,
        execution_batch_size=step,
    )
    train = model.fit_transform(X, y)
    stages = replay(X, y, model, train)
    assert set(stages) == {"prepare", "match", "score", "select"}
    assert all(np.isfinite(t) and t >= 0 for t in stages.values())
    with pytest.raises(AssertionError):
        replay(X, y, model, train + 1)
