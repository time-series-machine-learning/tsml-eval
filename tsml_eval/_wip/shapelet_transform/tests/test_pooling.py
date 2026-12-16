"""Verify max pooling, paired cutoff sampling and IG selection."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tsml_eval._wip.shapelet_transform import analyse, compare, confirmation, hali
from tsml_eval._wip.shapelet_transform._quality_study import POOL_ARMS
from tsml_eval._wip.shapelet_transform._shapelet_quality import (
    _INFORMATION_GAIN,
    _shapelet_quality,
)
from tsml_eval._wip.shapelet_transform.pooling import (
    PoolingTransform,
    _calibration,
    _cutoff,
    _pool,
)


@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("corrected", [False, True])
def test_pool_matches_windows(norm, corrected):
    x = np.random.default_rng(13).normal(size=37) + 4
    x[:12] = 3.0
    t = np.array([-2.0, -1.0, -3.0, -4.0])
    w = np.lib.stride_tricks.sliding_window_view(x, 10)[:, ::3]
    if norm:
        t = (t - t.mean()) / t.std()
        std = w.std(axis=1, keepdims=True)
        w = (w - w.mean(axis=1, keepdims=True)) / np.where(std, std, 1)
    scores = w @ t
    if corrected:
        scores -= (w**2).sum(axis=1) / 2
        assert_allclose(scores, ((t**2).sum() - ((w - t) ** 2).sum(axis=1)) / 2)
    low, high = np.percentile(scores, [90, 95])
    b = _cutoff(x, t, 3, norm, corrected, 0.7)
    assert_allclose(b, high + 0.7 * (low - high))
    assert_allclose(
        _pool(x, t, 3, norm, corrected, b), [scores.max(), (scores > b).mean()]
    )
    with pytest.raises(ValueError, match="shorter"):
        _pool(x[:9], t, 3, norm, corrected, b)


def test_strict_hits_and_constant_windows():
    assert _pool(np.ones(4), -np.ones(2), 1, False, False, -2.0) == (-2, 0)
    assert _pool(np.ones(4), np.ones(2), 1, True, True, 0.0) == (0, 0)
    assert _pool(np.ones(4), np.ones(2), 1, True, False, -1.0) == (0, 1)
    y = np.array([0, 1, 2, 1, 0, 0])
    refs, u = _calibration(y, 200, 0)
    src = np.arange(len(refs)) % len(y)
    assert_array_equal(y[refs], y[src])
    assert_array_equal(refs == src, src == 2)
    assert np.all((u >= 0) & (u < 1))


def test_training_and_selection():
    X = [np.random.default_rng(i).normal(size=(2, 33 + i)) for i in range(21)]
    y = np.arange(len(X)) % 3
    models, outputs = [], []
    for design in POOL_ARMS:
        m = PoolingTransform(design, n_shapelet_samples=321, max_shapelets=54)
        train = m.fit_transform(X, y)
        assert_array_equal(train, m.transform(X))
        m.fit(X, y)
        assert_array_equal(train, m.transform(X))
        outputs.append(train)
        models.append(m)
    assert len({m.proposal_sha256_ for m in models}) == 1
    assert len({m.pool_stats_["calibration_sha256"] for m in models}) == 1
    assert_array_equal(models[0].draw_ids_, models[1].draw_ids_)
    assert_array_equal(models[1].draw_ids_, models[2].draw_ids_)
    k = len(models[1].shapelets)
    assert_array_equal(outputs[0][:, :k], outputs[1][:, :k])
    assert_array_equal(outputs[1][:, k:], outputs[2][:, k:])
    for j, shape in enumerate(models[1].shapelets):
        t = shape[-1]
        assert_allclose(
            outputs[2][:, j], (t @ t - len(t) * outputs[1][:, j]) / 2, atol=1e-10
        )
        starts = (
            np.array([x.shape[1] for x in X]) - (len(t) - 1) * models[1].dilations_[j]
        )
        assert_allclose(outputs[0][:, j + k] / starts, outputs[1][:, j + k])
    assert (
        models[3].pool_stats_["candidate_cutoffs_sha256"]
        == models[4].pool_stats_["candidate_cutoffs_sha256"]
    )
    assert models[4].pool_stats_["ppv_wins"] > 0
    assert models[4].ppv_wins_.any()
    for model, data in zip(models[3:], outputs[3:], strict=True):
        for j, shape in enumerate(model.shapelets):
            args = y, shape[5], model._class_counts, model._klog, _INFORMATION_GAIN
            a = _shapelet_quality(-data[:, j], *args)
            b = _shapelet_quality(-data[:, j + len(model.shapelets)], *args)
            assert shape[0] == (max(a, b) if model is models[4] else a)
            assert model.ppv_wins_[j] == (model is models[4] and b > a)


def test_pooling_experiment(tmp_path, monkeypatch):
    X = np.random.default_rng(44).normal(size=(24, 2, 48))
    y = np.arange(24) % 2
    monkeypatch.setattr(
        compare, "load_experiment_data", lambda *a: (X, y, X[:4], y[:4], False)
    )
    monkeypatch.setattr(
        confirmation,
        "run_step",
        lambda *a: confirmation._step_worker(*a, draws=110, trees=3),
    )
    compare.compare(".", tmp_path, "Tiny", stc_pool=True)
    rows = analyse.read_triplet(tmp_path, "Tiny", POOL_ARMS, expected_labels=y[:4])
    assert len(analyse.summarise(pd.DataFrame(rows), stc_pool=True)) == 6
    path = tmp_path / POOL_ARMS[4] / "Predictions/Tiny/testResample0.csv"
    lines = path.read_text().splitlines()
    meta = json.loads(lines[1])
    for key in ("proposal_sha256", "calibration_sha256", "candidate_cutoffs_sha256"):
        lines[1] = json.dumps({**meta, key: "broken"})
        path.write_text("\n".join(lines) + "\n")
        with pytest.raises(ValueError, match="Unpaired"):
            analyse.read_triplet(tmp_path, "Tiny", POOL_ARMS)
    with pytest.raises(ValueError, match="resample 0"):
        compare.compare(".", tmp_path, "Tiny", 1, stc_pool=True)
    for coll in ("ucr", "mv"):
        experiment = SimpleNamespace(
            name=f"stc-pool-{coll}-r0",
            task="stc-comparison",
            resamples=(0,),
            n_jobs=1,
            extra_args=("--stc-pool",),
            estimators=[SimpleNamespace(name="STC")],
        )
        assert hali.paired_module(experiment) == compare.__name__
