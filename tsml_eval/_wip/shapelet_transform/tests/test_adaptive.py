"""Paired selection of raw and normalised distances by training IG."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal

from tsml_eval._wip.shapelet_transform import (
    BatchShapeletTransform,
    analyse,
    compare,
    confirmation,
    hali,
)
from tsml_eval._wip.shapelet_transform import _batch_shapelet_transform as batch
from tsml_eval._wip.shapelet_transform._quality_study import ADAPTIVE_ARMS


@pytest.mark.parametrize("execution", [None, 5])
def test_best_ig(monkeypatch, execution):
    """Check every score and training row against separate single-mode fits."""
    X = np.random.default_rng(44).normal(size=(18, 2, 42))
    y = np.arange(len(X)) % 3
    X[:, 0] += y[:, None] * 0.7
    params = dict(
        random_state=5,
        n_shapelet_samples=187,
        batch_size=17,
        max_shapelets=24,
        use_dilation=True,
        remove_self_similar=False,
        min_shapelet_length=7,
        max_shapelet_length=7,
    )
    kernel = batch._evaluate_batch
    seen = []

    def capture(*args):
        scores, cache, slots, kept = args[12:16]
        ids = slots[kept : kept + len(args[7])].copy()
        n = kernel(*args)
        if len(cache):
            seen.append((scores[ids], cache[ids], args[-2][ids]))
        return n

    monkeypatch.setattr(batch, "_evaluate_batch", capture)
    fits = []
    hashes = set()
    for p in (0.0, 1.0, "best_ig"):
        seen.clear()
        model = BatchShapeletTransform(
            **params,
            proba_normalisation=p,
            execution_batch_size=execution if p == "best_ig" else None,
            n_jobs=2 if execution else 1,
        )
        train = model.fit_transform(X, y)
        hashes.add(model.proposal_sha256_)
        fits.append([np.concatenate(v) for v in zip(*seen, strict=True)])
    assert len(hashes) == 1
    (raw, raw_rows, _), (norm, norm_rows, _), (scores, rows, flags) = fits
    assert (raw > norm).any() and (norm > raw).any() and (raw == norm).any()
    assert_array_equal(scores, np.maximum(raw, norm))
    assert_array_equal(flags, norm >= raw)
    assert_array_equal(rows, np.where(flags[:, None], norm_rows, raw_rows))
    assert model.n_normalisation_ties_ == (raw == norm).sum()
    assert model.n_raw_candidates_ == (raw > norm).sum()
    assert_array_equal(train, model.transform(X))
    model.fit(X, y)
    assert_array_equal(train, model.transform(X))


def test_ig_only():
    with pytest.raises(ValueError, match="requires quality_measure"):
        BatchShapeletTransform(
            proba_normalisation="best_ig", quality_measure="auc"
        ).fit(np.ones((6, 1, 12)), np.arange(6) % 2)


def test_adaptive_runner(tmp_path, monkeypatch):
    X = [np.random.default_rng(i).normal(size=(2, 30 + i)) for i in range(24)]
    y = np.arange(len(X)) % 2
    monkeypatch.setattr(
        compare, "load_experiment_data", lambda *a: (X, y, X[:4], y[:4], False)
    )
    monkeypatch.setattr(
        confirmation,
        "run_step",
        lambda *a: confirmation._step_worker(*a, draws=80, trees=3),
    )
    compare.compare(".", tmp_path, "Tiny", stc_adaptive=True)
    rows = analyse.read_triplet(tmp_path, "Tiny", ADAPTIVE_ARMS, expected_labels=y[:4])
    assert [r["scored_versions"] for r in rows] == [80, 160, 80, 160]
    assert rows[1]["width"] * 2 == rows[3]["width"]
    assert len(analyse.summarise(pd.DataFrame(rows), stc_adaptive=True)) == 2
    path = tmp_path / ADAPTIVE_ARMS[3] / "Predictions/Tiny/testResample0.csv"
    lines = path.read_text().splitlines()
    meta = json.loads(lines[1])
    for key in ("dictionary_sha256", "proposal_sha256"):
        lines[1] = json.dumps({**meta, key: "broken"})
        path.write_text("\n".join(lines) + "\n")
        with pytest.raises(ValueError, match="Unpaired adaptive"):
            analyse.read_triplet(tmp_path, "Tiny", ADAPTIVE_ARMS)
    with pytest.raises(ValueError, match="resample 0"):
        compare.compare(".", tmp_path, "Tiny", 1, stc_adaptive=True)
    for collection in ("ucr", "mv"):
        e = SimpleNamespace(
            name=f"stc-adaptive-{collection}-r0",
            task="stc-comparison",
            resamples=(0,),
            extra_args=("--stc-adaptive",),
            n_jobs=1,
            estimators=[SimpleNamespace(name="STC")],
        )
        assert hali.paired_module(e) == compare.__name__
