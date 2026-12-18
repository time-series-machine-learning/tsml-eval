"""Tests for the simplified rotation forest and its numba Gini tree."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from tsml_eval._wip.shapelet_transform._simple_rotation_forest import (
    SimpleRotationForest,
    _add_proba,
    _grow,
    _rotate,
    _rotation,
)


def _data(n=120, p=6, k=3, seed=0):
    rng = np.random.default_rng(seed)
    # float32-representable values, so thresholds compare exactly with sklearn
    X = rng.normal(size=(n, p)).astype(np.float32).astype(np.float64)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.int64) + (X[:, 2] > 1)
    return X, np.minimum(y, k - 1)


def _tree(X, y, max_features=None, leaf=1, rows=None, seed=1):
    rows = np.arange(len(y), dtype=np.int64) if rows is None else rows
    k = int(y.max()) + 1
    mf = X.shape[1] if max_features is None else max_features
    return _grow(np.ascontiguousarray(X.T), y, rows, k, mf, leaf, seed)


def _node_rows(X, tree, rows):
    """Training rows reaching each node."""
    feature, threshold, children, _ = tree
    out = {0: rows}
    for node in range(len(feature)):
        if feature[node] >= 0:
            r = out[node]
            go_left = X[r, feature[node]] <= threshold[node]
            out[children[node, 0]] = r[go_left]
            out[children[node, 1]] = r[~go_left]
    return out


def _gini(labels, k):
    c = np.bincount(labels, minlength=k)
    return len(labels) - (c**2).sum() / len(labels)


def _best_split(Xn, yn, k, leaf):
    best = np.inf
    for f in range(Xn.shape[1]):
        v = np.unique(Xn[:, f])
        for t in (v[:-1] + v[1:]) / 2:
            m = Xn[:, f] <= t
            if m.sum() >= leaf and (~m).sum() >= leaf:
                best = min(best, _gini(yn[m], k) + _gini(yn[~m], k))
    return best


def test_root_split_matches_sklearn():
    X, y = _data()
    feature, threshold, _, _ = _tree(X, y)
    ref = DecisionTreeClassifier(criterion="gini", random_state=0).fit(X, y).tree_
    assert feature[0] == ref.feature[0]
    assert threshold[0] == pytest.approx(ref.threshold[0], abs=1e-12)


@pytest.mark.parametrize("leaf", [1, 4])
def test_every_split_is_a_best_gini_split(leaf):
    X, y = _data(n=80, p=4)
    k = int(y.max()) + 1
    tree = _tree(X, y, leaf=leaf)
    feature, _, children, counts = tree
    reach = _node_rows(X, tree, np.arange(len(y)))
    for node, r in reach.items():
        np.testing.assert_array_equal(counts[node], np.bincount(y[r], minlength=k))
        if feature[node] >= 0:
            left, right = reach[children[node, 0]], reach[children[node, 1]]
            assert len(left) >= leaf and len(right) >= leaf
            got = _gini(y[left], k) + _gini(y[right], k)
            assert got == pytest.approx(_best_split(X[r], y[r], k, leaf), abs=1e-9)
        else:
            best = _best_split(X[r], y[r], k, leaf)
            assert len(np.unique(y[r])) == 1 or best == np.inf


def test_full_tree_fits_training_data_and_bootstrap_rows_repeat():
    X, y = _data()
    out = np.zeros((len(y), 3))
    _add_proba(X, *_tree(X, y), out)
    assert np.array_equal(out.argmax(1), y)
    rows = np.random.default_rng(0).integers(0, len(y), len(y)).astype(np.int64)
    counts = _tree(X, y, rows=rows)[3]
    assert counts[0].sum() == len(y)
    np.testing.assert_array_equal(counts[0], np.bincount(y[rows], minlength=3))


def test_constant_features_count_towards_max_features_like_sklearn():
    """Eight constant features, one perfect and one noisy, two drawn per node.

    scikit-learn counts a constant draw towards max_features, so the root
    splits on the perfect feature only when its draws reach it: about 0.51
    of the time. Skipping constants would find it every time.
    """
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 20)
    X = np.ones((40, 10), dtype=np.float32)
    X[:, 8] = y + rng.uniform(0, 0.5, 40)
    X[:, 9] = rng.normal(size=40)
    X = X.astype(np.float64)
    ours = np.mean([_tree(X, y, max_features=2, seed=s)[0][0] == 8 for s in range(400)])
    ref = np.mean(
        [
            DecisionTreeClassifier(max_features=2, random_state=s).fit(X, y).tree_.feature[0]
            == 8
            for s in range(400)
        ]
    )
    assert abs(ours - ref) < 0.08 and abs(ours - 0.51) < 0.08


def test_max_features_skips_constant_features():
    X, y = _data(p=3)
    X = np.hstack([np.zeros((len(y), 50)), X])
    # One feature per node: only the last three are usable, and the tree must
    # keep drawing until it finds one rather than stopping at a constant.
    feature = _tree(X, y, max_features=1)[0]
    assert feature[0] >= 50 and (feature >= 0).sum() > 1


def test_rotation_is_orthogonal_with_a_leftover_group():
    X, _ = _data(p=7)
    rng = np.random.default_rng(0)
    groups, axes, rest, rest_axes = _rotation(X, rng, 3, 0.5)
    assert groups.shape == (2, 3) and rest.size == 1
    assert sorted(np.concatenate([groups.ravel(), rest])) == list(range(7))
    for a in [*axes, rest_axes]:
        np.testing.assert_allclose(a.T @ a, np.eye(len(a)), atol=1e-10)
    R = _rotate(X, (groups, axes, rest, rest_axes))
    assert R.shape == X.shape and R.flags.c_contiguous
    # rotations preserve distances between cases
    np.testing.assert_allclose(
        np.linalg.norm(R[0] - R[1]), np.linalg.norm(X[0] - X[1]), rtol=1e-10
    )
    _, axes, rest, _ = _rotation(X, rng, 10, 0.5)
    assert len(axes) == 0 and rest.size == 7


def test_fit_and_train_estimate_give_the_same_forest():
    X, y = _data()
    Z, _ = _data(seed=1)
    a = SimpleRotationForest(n_estimators=10, random_state=3).fit(X, y)
    b = SimpleRotationForest(n_estimators=10, random_state=3)
    oob = b.fit_predict_proba(X, y)
    np.testing.assert_array_equal(a.predict_proba(Z), b.predict_proba(Z))
    assert oob.shape == (len(y), 3)
    np.testing.assert_allclose(oob.sum(1), 1)
    c = SimpleRotationForest(n_estimators=10, random_state=4).fit(X, y)
    assert not np.array_equal(a.predict_proba(Z), c.predict_proba(Z))


def test_train_estimate_is_out_of_bag():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 20))
    noise = rng.integers(0, 2, 200)
    clf = SimpleRotationForest(n_estimators=30, random_state=0)
    oob = clf.fit_predict_proba(X, noise)
    # the full trees memorise random labels; out-of-bag they are at chance
    assert np.mean(clf.predict(X) == noise) == 1
    assert abs(np.mean(oob.argmax(1) == noise) - 0.5) < 0.12
    X, y = _data(n=200)
    oob = SimpleRotationForest(n_estimators=30, random_state=0).fit_predict_proba(X, y)
    assert np.mean(oob.argmax(1) == y) > 0.75


def test_labels_constants_and_degenerate_inputs():
    X, y = _data()
    labels = np.array(["c", "a", "b"])[y]
    X = np.hstack([X, np.full((len(y), 2), 7.0)])
    clf = SimpleRotationForest(n_estimators=5, random_state=0).fit(X, labels)
    assert list(clf.classes_) == ["a", "b", "c"]
    assert clf.keep_.sum() == 6
    assert set(clf.predict(X)) <= {"a", "b", "c"}
    one = SimpleRotationForest(n_estimators=5).fit(X, np.zeros(len(y)))
    np.testing.assert_array_equal(one.predict_proba(X[:3]), np.ones((3, 1)))
    flat = SimpleRotationForest(n_estimators=5)
    oob = flat.fit_predict_proba(np.ones((len(y), 4)), labels)
    np.testing.assert_allclose(oob[0], np.bincount(y, minlength=3)[[1, 2, 0]] / len(y))
    with pytest.raises(ValueError, match="features"):
        clf.predict(X[:, :3])
    with pytest.raises(ValueError, match="max_features"):
        SimpleRotationForest(max_features="log2").fit(X, y)


def _pca_axes(X):
    Xc = X - X.mean(axis=0)
    return np.linalg.eigh(Xc.T @ Xc)[1]


def _same_axes(a, b):
    """Equal up to the sign of each axis."""
    return np.allclose(np.abs(np.sum(a * b, axis=0)), 1, atol=1e-8)


def test_group_sampling_with_all_cases_is_plain_pca():
    X, y = _data(p=7)
    rng = np.random.default_rng(0)
    groups, axes, rest, rest_axes = _rotation(X, rng, 3, 1.0, "group", y)
    for g, a in zip(groups, axes):
        assert _same_axes(a, _pca_axes(X[:, g]))
    assert _same_axes(rest_axes, _pca_axes(X[:, rest]))


@pytest.mark.parametrize("sampling", ["class", "tree-class"])
def test_class_sampling_uses_a_subset_of_the_classes(sampling):
    from itertools import combinations

    X, y = _data(n=150, p=32)
    subsets = [
        np.isin(y, c) for r in (1, 2, 3) for c in combinations(range(3), r)
    ]
    rng = np.random.default_rng(1)
    groups, axes, rest, rest_axes = _rotation(X, rng, 3, 1.0, sampling, y)
    used = set()
    for g, a in zip([*groups, rest], [*axes, rest_axes]):
        match = [i for i, m in enumerate(subsets) if _same_axes(a, _pca_axes(X[m][:, g]))]
        assert match
        used.add(match[0])
    # ten groups and the leftover pair draw more than one kind of subset
    assert len(used) > 1


def test_tree_class_skips_classes_missing_from_the_sample():
    X, y = _data(n=60, p=9)
    y = y.copy()
    y[0] = 3
    for seed in range(10):
        groups, axes, rest, _ = _rotation(
            X, np.random.default_rng(seed), 3, 0.2, "tree-class", y
        )
        assert np.isfinite(axes).all() and rest.size == 0
        eye = np.broadcast_to(np.eye(3), axes.shape)
        np.testing.assert_allclose(axes @ axes.transpose(0, 2, 1), eye, atol=1e-10)


@pytest.mark.parametrize("sampling", ["group", "class", "tree-class"])
def test_sampling_modes_fit(sampling):
    X, y = _data()
    a = SimpleRotationForest(n_estimators=5, sampling=sampling, random_state=0)
    oob = a.fit_predict_proba(X, y)
    b = SimpleRotationForest(n_estimators=5, sampling=sampling, random_state=0)
    np.testing.assert_array_equal(b.fit(X, y).predict_proba(X), a.predict_proba(X))
    np.testing.assert_allclose(oob.sum(1), 1)
    with pytest.raises(ValueError, match="sampling"):
        SimpleRotationForest(sampling="case").fit(X, y)


def test_gini_tree_in_aeon_rotation_forest_keeps_the_rotations():
    from aeon.base._base import _clone_estimator
    from aeon.classification.sklearn import RotationForestClassifier

    from tsml_eval._wip.shapelet_transform._simple_rotation_forest import GiniTree

    X, y = _data()
    fits = []
    for base in (
        DecisionTreeClassifier(criterion="gini", max_features="sqrt"),
        GiniTree(max_features="sqrt"),
    ):
        forest = _clone_estimator(
            RotationForestClassifier(n_estimators=5, base_estimator=base), 0
        )
        fits.append(forest.fit(X, y))
    for a, b in zip(fits[0]._pcas, fits[1]._pcas):
        for pa, pb in zip(a, b):
            np.testing.assert_array_equal(pa.components_, pb.components_)
    probs = fits[1].predict_proba(X)
    assert probs.shape == (len(y), 3) and np.mean(probs.argmax(1) == y) == 1
    tree = GiniTree(random_state=np.random.RandomState(0)).fit(X, np.array(list("abc"))[y])
    assert set(tree.predict(X)) == {"a", "b", "c"}
