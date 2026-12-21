"""Study C: leave-one-out stopping and channel-scaled draw limits."""

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import _stopping, compare
from tsml_eval._wip.shapelet_transform._class_floor import ClassFloorTransform
from tsml_eval._wip.shapelet_transform._quality_study import (
    CHECKPOINT_THREE,
    CHECKPOINT_THREE_ARMS,
    CHECKPOINT_THREE_STOP_ARMS,
    channel_draws,
)
from tsml_eval._wip.shapelet_transform.occurrence import dictionary_digest
from tsml_eval._wip.shapelet_transform.tests.test_checkpoint_two import _data


def _transform(**kwargs):
    return ClassFloorTransform(
        n_shapelet_samples=4000, random_state=0, hilbert=True, **kwargs
    )


def test_checkpoints_are_batch_multiples_about_sqrt2_apart():
    assert _stopping.checkpoints(10000) == [2000, 2800, 4000, 5700, 8000]
    assert _stopping.checkpoints(2000) == []
    points = _stopping.checkpoints(100000)
    assert all(p % 100 == 0 for p in points) and points[-1] < 100000
    ratios = np.diff(np.log(points))
    assert np.allclose(ratios, np.log(2) / 2, atol=0.03)


def test_rule_stops_after_two_checkpoints_without_a_one_percent_gain(monkeypatch):
    losses = iter([1.0, 0.95, 0.949, 0.948, 0.5])

    class Ridge:
        def fit(self, X, y):
            self.best_loss_ = next(losses)
            return self

    monkeypatch.setattr(_stopping, "PrevalidatedRidge", Ridge)
    stopper = _stopping.LooStopper(10000)
    y = np.arange(20) % 2
    X = np.random.default_rng(0).normal(size=(20, 4))
    assert [stopper.check(d, X, y) for d in (2000, 2800, 4000, 5700)] == [
        False,
        False,
        False,
        True,
    ]
    assert [t[0] for t in stopper.trace] == [2000, 2800, 4000, 5700]
    assert stopper.best == 0.95
    stats = stopper.stats(5700)
    assert stats["stopped"] and stats["draws_used"] == 5700


def test_losses_near_zero_need_an_absolute_gain(monkeypatch):
    losses = iter([0.0027, 0.00048, 0.000013, 0.0000078])

    class Ridge:
        def fit(self, X, y):
            self.best_loss_ = next(losses)
            return self

    monkeypatch.setattr(_stopping, "PrevalidatedRidge", Ridge)
    stopper = _stopping.LooStopper(10000)
    y = np.arange(20) % 2
    X = np.ones((20, 2))
    X[:, 1] = y
    assert [stopper.check(d, X, y) for d in (2000, 2800, 4000, 5700)] == [
        False,
        False,
        False,
        True,
    ]


def test_a_stopper_that_never_fires_changes_nothing(monkeypatch):
    """The hook caches features and fits the ridge, but STC-C3 is unchanged."""
    X, y, _, _ = _data()
    calls = []
    check = _stopping.LooStopper.check

    def never(self, draws, features, labels):
        calls.append((draws, features.shape))
        check(self, draws, features, labels)
        return False

    monkeypatch.setattr(_stopping.LooStopper, "check", never)
    base = _transform()
    a = base.fit_transform(X, y)
    stop = _transform(stopping="loo")
    b = stop.fit_transform(X, y)
    assert [c[0] for c in calls] == [2000, 2800]
    assert all(shape[0] == len(y) for _, shape in calls)
    np.testing.assert_array_equal(a, b)
    assert dictionary_digest(base) == dictionary_digest(stop)
    assert base.proposal_sha256_ == stop.proposal_sha256_
    assert stop.pool_stats_["draws_used"] == 4000
    assert not stop.pool_stats_["stopped"]
    assert "stop_trace" not in base.pool_stats_


def test_an_early_stop_ranks_only_the_draws_made(monkeypatch):
    X, y, Z, _ = _data()
    monkeypatch.setattr(_stopping.LooStopper, "check", lambda self, d, f, y: True)
    model = _transform(stopping="loo")
    train = model.fit_transform(X, y)
    meta = model.pool_stats_
    assert meta["stopped"] and meta["draws_used"] == 2000
    # Top-ups are numbered after the draws made, not after the limit.
    assert meta["total_draws"] == model.n_shapelet_samples_ >= 2000
    original = model.draw_ids_[model.draw_ids_ < 2000]
    assert meta["original_draws_retained"] == len(original)
    assert np.isfinite(train).all()
    np.testing.assert_allclose(train, model.transform(X))
    again = _transform(stopping="loo")
    np.testing.assert_array_equal(train, again.fit_transform(X, y))
    assert model.transform(Z).shape == (len(Z), train.shape[1])


def test_fit_and_fit_transform_stop_at_the_same_draw():
    X, y, _, _ = _data()
    a = _transform(stopping="loo").fit(X, y)
    b = _transform(stopping="loo")
    b.fit_transform(X, y)
    assert a.pool_stats_["stop_trace"] == b.pool_stats_["stop_trace"]
    assert dictionary_digest(a) == dictionary_digest(b)


def test_stopping_values():
    X, y, _, _ = _data()
    with pytest.raises(ValueError, match="stopping"):
        _transform(stopping="oob").fit(X, y)


def test_channel_draws():
    assert channel_draws(10000, 1, "cbrt") == channel_draws(10000, 1, "sqrt") == 10000
    assert channel_draws(10000, 8, "cbrt") == 20000
    assert channel_draws(10000, 4, "sqrt") == 20000
    assert channel_draws(10000, 2, "cbrt") == 12600
    assert channel_draws(10000, 77, "sqrt") % 100 == 0


def test_stop_arms_change_one_thing():
    base = CHECKPOINT_THREE_ARMS[CHECKPOINT_THREE]
    expected = {
        "STC-C3-Stop": {"stopping": "loo"},
        "STC-C3-MaxD": {"draws_rule": "cbrt"},
        "STC-C3-Stop-MaxD": {"stopping": "loo", "draws_rule": "sqrt"},
    }
    assert set(CHECKPOINT_THREE_STOP_ARMS) == set(expected)
    for name, change in expected.items():
        assert CHECKPOINT_THREE_ARMS[name] == {**base, **change}


@pytest.mark.parametrize(
    "rank, channels, draws, stopping",
    [
        ("STC-C3-Stop", 8, 300, "loo"),
        ("STC-C3-MaxD", 8, 600, None),
        ("STC-C3-Stop-MaxD", 4, 600, "loo"),
        ("STC-C3-MaxD", 1, 300, None),
    ],
)
def test_compare_builds_the_study_c_transforms(monkeypatch, rank, channels, draws, stopping):
    from tsml_eval._wip.shapelet_transform import _class_floor

    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, channels, 40))
    y = np.arange(12) % 2
    seen = {}

    class Done(Exception):
        pass

    class Spy(_class_floor.ClassFloorTransform):
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)
            super().__init__(*args, **kwargs)

        def fit_transform(self, *args, **kwargs):
            raise Done

    monkeypatch.setattr(_class_floor, "ClassFloorTransform", Spy)
    with pytest.raises(Done):
        compare.evaluate(rank, X, y, X, seed=0, draws=300, stc_steps=True)
    assert seen["n_shapelet_samples"] == draws
    assert seen.get("stopping") == stopping
