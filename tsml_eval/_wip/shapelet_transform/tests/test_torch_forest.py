"""The PyTorch forest: exact splits, the CPU's rotations, consistent trees."""

import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tsml_eval._wip.shapelet_transform import (  # noqa: E402
    _simple_rotation_forest as cpu,
)
from tsml_eval._wip.shapelet_transform._torch_forest import (  # noqa: E402
    TorchRotationForest,
    best_splits,
)

DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()


def _data(n=400, p=31, k=4, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % k
    X = rng.normal(size=(n, p)) + 1.5 * y[:, None] * (np.arange(p) < 5)
    X[:, 7] = 2.0
    X[:, 8] = np.round(X[:, 8])
    return X, y


def _direct(v, y, k, leaf):
    """Best score of one node over the columns of v, by trying every cut."""
    best = -1.0
    for x in v.T:
        order = np.argsort(x, kind="stable")
        x, c = x[order], np.eye(k)[y[order]]
        for i in range(1, len(x)):
            if x[i] > x[i - 1] + 1e-7 and leaf <= i <= len(x) - leaf:
                a, b = c[:i].sum(0), c[i:].sum(0)
                best = max(best, a @ a / i + b @ b / (len(x) - i))
    return best


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("leaf", [1, 3])
def test_splits_match_an_exhaustive_search(device, leaf):
    rng = np.random.default_rng(1)
    sizes = np.array([1, 2, 5, 30, 17, 40])
    node = rng.permutation(np.repeat(np.arange(6), sizes))
    v = rng.normal(size=(len(node), 4)).astype(np.float32)
    v[:, 1] = np.round(v[:, 1])
    v[node == 4] = 0.5
    y = rng.integers(0, 3, len(node))
    args = [torch.as_tensor(a, device=device) for a in (v, node, y, sizes)]
    score, column, cut = (a.cpu().numpy() for a in best_splits(torch, *args, 3, leaf))
    for i in range(6):
        x, c = v[node == i], y[node == i]
        expected = _direct(x, c, 3, leaf)
        assert score[i] == pytest.approx(expected, rel=1e-12)
        if expected >= 0:
            left = x[:, column[i]] <= cut[i]
            a, b = np.bincount(c[left], minlength=3), np.bincount(c[~left], minlength=3)
            gini = a @ a / left.sum() + b @ b / (~left).sum()
            assert gini == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("p", [2, 30, 31, 32])
def test_rotation_is_the_cpu_rotation(device, p):
    X = np.random.default_rng(0).random((50, p)).astype(np.float32)
    f = TorchRotationForest(device=device)
    inputs, weights = f._rotation(
        torch.as_tensor(X, device=device), np.random.default_rng(3)
    )
    rotation = cpu._rotation(X.astype(float), np.random.default_rng(3), 3, 0.5)
    inputs0, weights0 = cpu._sparse_rotation(rotation, p, 3)
    np.testing.assert_array_equal(inputs.cpu().numpy(), inputs0)
    weights = weights.cpu().numpy()
    sign = np.sign((weights * weights0).sum(1, keepdims=True))
    np.testing.assert_allclose(weights * sign, weights0, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_forest(device, dtype):
    X, y = _data()
    X = X.astype(dtype)
    f = TorchRotationForest(30, random_state=0, device=device)
    oob = f.fit_predict_proba(X[:200], y[:200])
    # Full trees fit distinct training cases perfectly.
    np.testing.assert_array_equal(f.predict_proba(X[:200]), np.eye(4)[y[:200]])
    probs = f.predict_proba(X[200:])
    for q in (oob, probs):
        np.testing.assert_allclose(q.sum(1), 1)
    reference = cpu.SimpleRotationForest(30, random_state=0)
    oob0 = reference.fit_predict_proba(X[:200], y[:200])
    probs0 = reference.predict_proba(X[200:])
    a, b = y[:200], y[200:]
    pairs = ((oob, a), (oob0, a), (probs, b), (probs0, b))
    accuracy = [np.mean(q.argmax(1) == t) for q, t in pairs]
    assert accuracy[0] == pytest.approx(accuracy[1], abs=0.08)
    assert accuracy[2] == pytest.approx(accuracy[3], abs=0.08)
    again = TorchRotationForest(30, random_state=0, device=device)
    np.testing.assert_array_equal(oob, again.fit_predict_proba(X[:200], y[:200]))
    other = pickle.loads(pickle.dumps(f))
    np.testing.assert_array_equal(other.predict_proba(X[200:]), probs)


def test_small_batches_still_grow_full_trees():
    X, y = _data(120)
    f = TorchRotationForest(5, random_state=0, device="cpu", max_values=300)
    f.fit(X, y)
    assert len(f.estimators_) == 5
    np.testing.assert_array_equal(f.predict_proba(X), np.eye(4)[y])


def test_cases_that_cannot_be_separated_share_a_leaf():
    X = np.repeat(np.random.default_rng(0).random((10, 6)), 2, axis=0)
    y = np.arange(20) % 2
    f = TorchRotationForest(3, random_state=0, device="cpu").fit(X, y)
    np.testing.assert_allclose(f.predict_proba(X), 0.5)


def test_every_feature_is_searched_before_a_node_is_left_mixed():
    """Pairs of cases that differ in one feature only, out of 90."""
    rng = np.random.default_rng(0)
    X = np.repeat(rng.random((40, 90)), 2, axis=0)
    X[1::2, 17] += 0.5
    y = np.arange(80) % 2
    f = TorchRotationForest(10, random_state=0, device="cpu").fit(X, y)
    np.testing.assert_array_equal(f.predict_proba(X), np.eye(2)[y])


def test_the_first_usable_column():
    v = torch.as_tensor([[1, 1, 5], [1, 2, 4], [1, 2, 1], [1, 1, 0]]).float()
    node, y = torch.zeros(4, dtype=torch.int64), torch.as_tensor([0, 0, 1, 1])
    args = torch, v, node, y, torch.as_tensor([4]), 2, 1
    assert best_splits(*args)[1].item() == 2
    score, column, cut = best_splits(*args, first_column=True)
    assert (score.item(), column.item(), cut.item()) == (2.0, 1, 1.5)


def test_constant_input_and_single_class():
    X, y = _data(40)
    f = TorchRotationForest(3, random_state=0, device="cpu")
    np.testing.assert_allclose(
        f.fit(np.ones((40, 3)), y).predict_proba(np.ones((2, 3))), 0.25
    )
    np.testing.assert_allclose(f.fit(X, np.zeros(40)).predict_proba(X), 1)


def test_min_samples_leaf():
    X, y = _data(100)
    f = TorchRotationForest(4, min_samples_leaf=10, random_state=0, device="cpu")
    f.fit(X, y)
    for *_, share in f.estimators_:
        assert 1 < len(share) <= 10


@pytest.mark.parametrize("device", DEVICES)
def test_batched_predict_matches_single_tree_vote(device):
    X, y = _data(160, p=25, k=4)
    f = TorchRotationForest(25, random_state=0, device=device, max_values=500)
    f.fit(X[:100], y[:100])
    got = f.predict_proba(X[100:])
    # Compare against the single-tree _vote reference.
    block = f._load(X[100:])
    votes = torch.zeros((len(block), 4), dtype=torch.float64, device=device)
    cases = torch.arange(len(block), device=device)
    for tree in f.estimators_:
        f._vote(block, cases, tree, votes)
    expected = (votes / len(f.estimators_)).cpu().numpy()
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
    # Empty and 1-row inputs work cleanly too.
    assert f.predict_proba(X[:0]).shape == (0, 4)
    np.testing.assert_allclose(f.predict_proba(X[100:101]), got[:1], rtol=1e-12, atol=1e-12)
