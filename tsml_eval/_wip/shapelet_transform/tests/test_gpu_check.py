"""The GPU timing script, on PyTorch's CPU device."""

import numpy as np
import pytest

pytest.importorskip("torch")

from tsml_eval._wip.shapelet_transform import gpu_check  # noqa: E402


def _monster(root, n=150, channels=4, size=40):
    rng = np.random.default_rng(0)
    y = np.repeat([3, 5, 9], [n // 2, n // 3, n - n // 2 - n // 3])
    X = rng.normal(size=(n, channels, size)).astype(np.float32)
    X[y == 5, 1, 5:20] += 2
    X[y == 9, 2, 5:20] -= 2
    order = rng.permutation(n)
    folder = root / "Toy"
    folder.mkdir()
    np.save(folder / "Toy_X.npy", X[order])
    np.save(folder / "Toy_y.npy", y[order])
    np.savetxt(folder / "test_indices_fold_1.txt", np.arange(0, n, 5), fmt="%d")
    return folder, X[order], y[order]


def test_sample():
    y = np.repeat([0, 1, 2], [900, 95, 5])
    ids = gpu_check._sample(y, 100)
    np.testing.assert_array_equal(np.bincount(y[ids]), [90, 9, 2])
    assert np.all(np.diff(ids) > 0)
    np.testing.assert_array_equal(gpu_check._sample(y, 0), np.arange(1000))


def test_monster_folds(tmp_path):
    folder, X, y = _monster(tmp_path)
    (A, a), (B, b), whole = gpu_check._load(folder, fold=1)
    test = np.arange(0, 150, 5)
    np.testing.assert_array_equal(B, X[test])
    np.testing.assert_array_equal(b, y[test])
    np.testing.assert_array_equal(a, np.delete(y, test))
    assert whole == len(A) == 120 and A.dtype == np.float64


@pytest.mark.parametrize("cpu_jobs", [0, 2])
def test_check(tmp_path, cpu_jobs):
    folder, *_ = _monster(tmp_path)
    row = gpu_check.check(
        folder, "cpu", 300, 5, True, cpu_jobs, fold=1, sizes=(60, 0)
    )
    assert row["cases_before_sampling"] == 120 and 55 <= row["cases"] <= 60
    assert row["ridge_accuracy"] > 0.8 and row["device_forest_accuracy"] > 0.6
    assert row["same_dictionary"] is (True if cpu_jobs else None)


def test_cuda_indexed_device_reports_gpu_stats(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    folder, *_ = _monster(tmp_path)
    row = gpu_check.check(
        folder, "cuda:0", 300, 5, False, 0, fold=1, sizes=(60, 0)
    )
    assert row["gpu"] != ""
    assert row["gpu_memory_mb"] > 0
    assert row["forest_gpu_memory_mb"] > 0
