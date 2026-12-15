"""Controlled raw and normalised matching on the same proposals."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tsml_eval._wip.shapelet_transform import (
    BatchShapeletTransform,
    analyse,
    compare,
    confirmation,
    hali,
)
from tsml_eval._wip.shapelet_transform._quality_study import MIXED_ARMS, STEP_ARMS
from tsml_eval._wip.shapelet_transform._shapelet_distance import _match


@pytest.mark.parametrize("stride", [1, 3, 8])
def test_raw_distance(stride):
    x = np.arange(30, dtype=float) + 6
    t = x[-1 - 3 * stride :: stride] + 0.25
    order = np.argsort(-np.abs(t)).astype(np.int32)
    assert _match(x, t, order, 0, stride, False) == 0.25**2
    assert _match(t[-2:] + 2, t, order, 0, 1, False) == 4
    assert _match(x * 0 + 1, t * 0 + 3, order, 0, stride, False) == 4


@pytest.mark.parametrize("p", [-0.1, 1.1, np.nan, True, "auto"])
def test_invalid_probability(p):
    with pytest.raises(ValueError, match="proba_normalisation"):
        BatchShapeletTransform(proba_normalisation=p).fit(
            np.ones((6, 1, 20)), np.arange(6) % 2
        )


@pytest.mark.parametrize("p", [0.0, 0.8, 1.0])
def test_paired_mixed(p):
    rng = np.random.default_rng(77)
    X = rng.normal(size=(20, 2, 70)) + 3
    y = np.arange(20) % 2
    params = dict(
        use_dilation=True,
        random_state=0,
        min_shapelet_length=7,
        max_shapelet_length=7,
        n_shapelet_samples=257,
        batch_size=19,
        max_shapelets=60,
        proba_normalisation=p,
    )
    model = BatchShapeletTransform(**params)
    train = model.fit_transform(X, y)
    assert_array_equal(train, model.transform(X))
    expected = np.random.default_rng([0, 2]).random(257) >= p
    assert model.n_raw_candidates_ == expected.sum()
    if p == 0.8:
        assert 0 < model.normalise_.sum() < train.shape[1]
    for j, (shape, stride, flag) in enumerate(
        zip(model.shapelets, model.dilations_, model.normalise_, strict=True)
    ):
        _, k, pos, channel, case, _, _, template = shape
        raw = X[case, channel, pos : pos + k * stride : stride]
        assert_allclose(template, (raw - raw.mean()) / raw.std() if flag else raw)
        if not flag:
            windows = np.lib.stride_tricks.sliding_window_view(
                X[:, channel], (k - 1) * stride + 1, axis=-1
            )[:, :, ::stride]
            assert_allclose(
                train[:, j], ((windows - raw) ** 2).mean(axis=2).min(axis=1)
            )
    other = BatchShapeletTransform(**params, execution_batch_size=6, n_jobs=2)
    assert_array_equal(other.fit_transform(X, y), train)
    assert_array_equal(other.normalise_, model.normalise_)
    assert_array_equal(other.transform(X), train)
    other.fit(X, y)
    assert_array_equal(other.transform(X), train)


def test_interpolate():
    X = np.array([[[np.nan, 1, np.nan, 3, np.nan], [np.nan] * 5]])
    assert compare._interpolate_missing(X) == 8
    assert_array_equal(X, [[[1, 1, 2, 3, 3], [0] * 5]])


def test_mixed_comparison(tmp_path, monkeypatch):
    rng = np.random.default_rng(123)
    X = rng.normal(size=(20, 2, 42))
    X[0, 0, 1] = np.nan
    y = np.arange(20) % 2
    monkeypatch.setattr(
        compare, "load_experiment_data", lambda *a: (X, y, X[:4].copy(), y[:4], False)
    )
    monkeypatch.setattr(
        confirmation,
        "run_step",
        lambda *a, **kw: confirmation._step_worker(*a, draws=120, trees=3, **kw),
    )
    compare.compare(".", tmp_path, "Tiny", stc_mixed=True)
    rows = analyse.read_triplet(tmp_path, "Tiny", MIXED_ARMS, expected_labels=y[:4])
    assert rows[0]["raw_candidates"] == 0
    assert rows[1]["raw_candidates"] == rows[2]["raw_candidates"] > 0
    assert rows[1]["matched_width"] == rows[2]["matched_width"] > 0
    assert rows[1]["remove_self_similar"] and not rows[2]["remove_self_similar"]
    assert all(r["imputed_train"] == r["imputed_test"] == 1 for r in rows)
    assert len(analyse.read_triplet(tmp_path, "Tiny", STEP_ARMS)) == 3
    table = analyse.summarise(pd.DataFrame(rows), stc_mixed=True)
    assert len(table) == 3 and pd.isna(table.iloc[2].total_speedup)
    with pytest.raises(ValueError, match="resample 0"):
        compare.compare(".", tmp_path, "Tiny", 1, stc_mixed=True)
    for collection in ("ucr", "mv"):
        e = SimpleNamespace(
            name=f"stc-mixed-{collection}-r0",
            task="stc-comparison",
            resamples=(0,),
            extra_args=("--stc-mixed",),
            n_jobs=1,
            estimators=[SimpleNamespace(name="STC")],
        )
        assert hali.paired_module(e) == compare.__name__
