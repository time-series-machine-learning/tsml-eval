"""Paired raw PPV calibration, scoring and diagnostics."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tsml_eval._wip.shapelet_transform import analyse, compare, confirmation, hali
from tsml_eval._wip.shapelet_transform._quality_study import CALIB_ARMS
from tsml_eval._wip.shapelet_transform.pooling import (
    PoolingTransform,
    _calibration,
    _energy_pool,
)


def test_energy_max_and_cutoff():
    x = np.array([1.0, 1.0, 10.0, 10.0])
    t = np.ones(2)
    # Raw max is 20. Corrected scores are 1, -39.5 and -80.
    assert _energy_pool(x, t, 1, 0.0) == (20, 1 / 3)
    assert _energy_pool(x, t, 1, 1.0) == (20, 0.0)
    with pytest.raises(ValueError, match="shorter"):
        _energy_pool(x[:1], t, 1, 0.0)


def test_cutoffs_and_transforms():
    rng = np.random.default_rng(13)
    X = [rng.normal(size=(2, 29 + i)) + i % 2 for i in range(24)]
    y = np.arange(len(X)) % 2
    refs, u = _calibration(y, 321, 0)
    models = []
    features = []
    for design in CALIB_ARMS:
        m = PoolingTransform(design, n_shapelet_samples=321, max_shapelets=60)
        train = m.fit_transform(X, y)
        assert_array_equal(train, m.transform(X))
        cutoffs = m.cutoffs_.copy()
        m.transform([np.full((2, 48), 1000.0)])
        assert_array_equal(cutoffs, m.cutoffs_)
        m.fit(X, y)
        assert_array_equal(train, m.transform(X))
        models.append(m)
        features.append(train)
        w = len(m.shapelets)
        assert (~m.normalise_).any() and m.normalise_.any()
        for j in np.flatnonzero(~m.normalise_):
            _, k, _, ch, _, _, _, t = m.shapelets[j]
            stride = m.dilations_[j]
            draw = m.draw_ids_[j]
            windows = [
                np.lib.stride_tricks.sliding_window_view(x[ch], (k - 1) * stride + 1)[
                    :, ::stride
                ]
                for x in X
            ]
            dots = [a @ t for a in windows]
            assert_allclose(train[:, j], [z.max() for z in dots])
            if design.endswith("Energy"):
                dots = [
                    z - 0.5 * (a * a).sum(axis=1)
                    for z, a in zip(dots, windows, strict=True)
                ]
            ref = (
                np.concatenate(dots) if design.endswith("Global") else dots[refs[draw]]
            )
            low, high = np.percentile(ref, [90, 95])
            cutoff = high + u[draw] * (low - high)
            assert_allclose(m.cutoffs_[j], cutoff)
            assert_allclose(train[:, w + j], [(z > cutoff).mean() for z in dots])
    w = len(models[0].shapelets)
    for i in (1, 2):
        assert_array_equal(models[i].draw_ids_, models[0].draw_ids_)
        assert_array_equal(features[i][:, :w], features[0][:, :w])
        assert_array_equal(
            features[i][:, w:][:, models[0].normalise_],
            features[0][:, w:][:, models[0].normalise_],
        )
        assert not np.array_equal(features[i][:, w:], features[0][:, w:])


def test_empty_raw_group():
    matrix = np.array([[2.0, 3.0, 0.0, 1.0], [3.0, 2.0, 0.0, 0.5]])
    result = compare._ppv_diagnostics(matrix, matrix, np.array([True, True]))
    assert result["test_raw_cells"] == 0
    assert result["train_norm_cells"] == 4
    assert result["test_norm_zeros"] == 2
    assert result["test_norm_ones"] == 1
    assert result["train_norm_constant"] == 1


def test_calibration_runner(tmp_path, monkeypatch):
    X = np.random.default_rng(8).normal(size=(20, 2, 37))
    y = np.arange(20) % 2
    monkeypatch.setattr(
        compare, "load_experiment_data", lambda *a: (X, y, X[:4], y[:4], False)
    )
    monkeypatch.setattr(
        confirmation,
        "run_step",
        lambda *a: confirmation._step_worker(*a, draws=130, trees=3),
    )
    compare.compare(".", tmp_path, "Tiny", stc_calib=True)
    rows = analyse.read_triplet(tmp_path, "Tiny", CALIB_ARMS, expected_labels=y[:4])
    assert len(analyse.summarise(pd.DataFrame(rows), stc_calib=True)) == 4
    assert all(r["test_raw_cells"] == 4 * r["raw_retained"] for r in rows)
    path = tmp_path / CALIB_ARMS[1] / "Predictions/Tiny/testResample0.csv"
    lines = path.read_text().splitlines()
    meta = json.loads(lines[1])
    for key in (
        "dictionary_sha256",
        "max_sha256",
        "norm_ppv_sha256",
        "candidate_cutoffs_sha256",
        "norm_cutoffs_sha256",
    ):
        lines[1] = json.dumps({**meta, key: "broken"})
        path.write_text("\n".join(lines) + "\n")
        with pytest.raises(ValueError, match="Unpaired"):
            analyse.read_triplet(tmp_path, "Tiny", CALIB_ARMS)
    with pytest.raises(ValueError, match="resample 0"):
        compare.compare(".", tmp_path, "Tiny", 1, stc_calib=True)
    for collection in ("ucr", "mv"):
        experiment = SimpleNamespace(
            name=f"stc-calib-{collection}-r0",
            task="stc-comparison",
            resamples=(0,),
            n_jobs=1,
            extra_args=("--stc-calib",),
            estimators=[SimpleNamespace(name="STC")],
        )
        assert hali.paired_module(experiment) == compare.__name__
