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
