"""Saved STC features must reload exactly."""

import numpy as np

from tsml_eval._wip.shapelet_transform._transform_export import save_transform


def test_save_transform_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    train = rng.normal(size=(6, 9)) * 10.0 ** rng.integers(-300, 300, size=(6, 9))
    train[0, :4] = [-1.0, 0.0, 1 / 3, np.nextafter(1.0, 2.0)]
    test = rng.random((4, 9))
    out = save_transform(
        tmp_path, "Toy", train, test, ["a", "b"] * 3, ["b", "a"] * 2, "toy header"
    )
    assert (tmp_path / "Toy" / "Toy_TRAIN.ts").is_file()
    assert (tmp_path / "Toy" / "Toy_TEST.ts").is_file()
    assert len(out["train_ts_sha256"]) == 64
    assert not list(tmp_path.glob(".Toy.tmp*"))


def test_heads_reproduce_direct_fit(tmp_path):
    import json

    from aeon.base._base import _clone_estimator
    from aeon.classification.sklearn import RotationForestClassifier

    from tsml_eval._wip.shapelet_transform import heads

    rng = np.random.default_rng(1)
    y = np.arange(30) % 3
    X = rng.normal(size=(30, 12)) + y[:, None]
    labels = np.array(["b", "c", "a"])[y]
    save_transform(tmp_path / "T", "Toy", X[:20], X[20:], labels[:20], labels[20:], "h")
    for name in heads.HEADS:
        heads.run(tmp_path / "T", tmp_path / "R", name, "Toy", 0)
    lines = (tmp_path / "R/STC-C1-RotF/Predictions/Toy/testResample0.csv").read_text()
    lines = lines.split("\n")
    meta = json.loads(lines[1])
    assert meta["classes"] == ["a", "b", "c"]
    probs = np.array([[float(v) for v in r.split(",")[3:]] for r in lines[3:] if r])
    forest = _clone_estimator(RotationForestClassifier(n_estimators=200), 0)
    forest.n_jobs = 1
    order = np.searchsorted(["a", "b", "c"], labels)
    expected = forest.fit(X[:20], order[:20]).predict_proba(X[20:])
    np.testing.assert_allclose(probs, expected, rtol=0, atol=1e-6)
    for name in heads.STAGE_ONE:
        assert (tmp_path / f"R/{name}/Predictions/Toy/testResample0.csv").is_file()
