"""The fast transform kernel and forest must agree with their direct references."""

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import _class_floor, pooling
from tsml_eval._wip.shapelet_transform._class_floor import ClassFloorTransform
from tsml_eval._wip.shapelet_transform._simple_rotation_forest import (
    SimpleRotationForest,
    _add_proba,
    _grow,
    _max_features,
    _radix_sort_pairs,
    _rotate,
    _rotation,
    _sort_pairs,
)
from tsml_eval._wip.shapelet_transform.occurrence import dictionary_digest


def _collection(kind):
    rng = np.random.default_rng(11)
    y = np.arange(48) % 3
    X = rng.normal(size=(48, 2, 90))
    X[y == 1, 0, 10:25] += 2.0
    X[y == 2, 1, 40:60] -= 2.0
    if kind == "flat":
        X[:, 0, 30:70] = 1.25
        X[::4, 1] = 0.0
    elif kind == "spiky":
        X[np.arange(48), 0, rng.integers(90, size=48)] += 1e4
    elif kind == "offset":
        X = X + 1e5
    elif kind == "unequal":
        return [x[:, : 60 + i % 31] for i, x in enumerate(X)], y
    return X, y


def _reference(monkeypatch):
    """Send every call to _score and _predict."""

    def score(*a):
        # _fast_score's arguments, in _score's order.
        ids, candidates = a[4], a[3]
        # The reference scores on every case, which a[20] must list.
        np.testing.assert_array_equal(a[20], np.arange(len(a[5])))
        n = len(candidates)
        pooling._score(
            *a[:4],
            candidates[:, 3:4].copy(),
            np.ones(n, dtype=np.int64),
            ids,
            *a[5:14],
            False,
            *a[14:18],
            False,
            False,
            a[18],
            a[19],
            np.zeros(len(ids)),
            a[21],
            None,
        )

    monkeypatch.setattr(pooling, "_fast_score", score)
    monkeypatch.setattr(pooling, "_features", pooling._predict)
    monkeypatch.setattr(_class_floor, "_features", pooling._predict)


@pytest.mark.parametrize("kind", ["plain", "spiky", "offset", "unequal"])
def test_fast_transform_matches_the_reference(monkeypatch, kind):
    X, y = _collection(kind)

    def fit():
        t = ClassFloorTransform(
            points=9, n_shapelet_samples=400, min_per_class=50, hilbert=True
        )
        return t, t.fit_transform(X[:36], y[:36]), t.transform(X[36:])

    fast, F, G = fit()
    assert fast.normalise_.any() and not fast.normalise_.all()
    _reference(monkeypatch)
    slow, F0, G0 = fit()
    assert dictionary_digest(fast) == dictionary_digest(slow)
    np.testing.assert_array_equal(fast.draw_ids_, slow.draw_ids_)
    # The reference itself loses digits to the offset.
    atol = 1e-7 if kind == "offset" else 1e-9
    np.testing.assert_allclose(F, F0, rtol=1e-9, atol=atol)
    np.testing.assert_allclose(G, G0, rtol=1e-9, atol=atol)


def test_flat_series_give_the_same_features(monkeypatch):
    """Compared on one dictionary: a shapelet can match a flat stretch equally
    well in every case, and Binary F then scores rounding noise in both kernels.
    """
    X, y = _collection("flat")
    t = ClassFloorTransform(
        points=9, n_shapelet_samples=400, min_per_class=50, hilbert=True
    )
    t.fit(X[:36], y[:36])
    fast = t.transform(X)
    _reference(monkeypatch)
    np.testing.assert_allclose(fast, t.transform(X), rtol=1e-9, atol=1e-9)


def test_fast_path_is_used_only_where_it_applies(monkeypatch):
    X, y = _collection("plain")
    calls = []
    real = pooling._fast_score
    monkeypatch.setattr(
        pooling, "_fast_score", lambda *a: (calls.append(1), real(*a))[1]
    )
    kwargs = dict(points=9, n_shapelet_samples=100, min_per_class=5, hilbert=True)
    ClassFloorTransform(**kwargs).fit(X, y)
    assert calls
    calls.clear()
    ClassFloorTransform(**kwargs, shapelet_channels=2, proba_multichannel=1.0).fit(X, y)
    assert not calls


def test_short_query_is_refused():
    X, y = _collection("plain")
    t = ClassFloorTransform(points=9, n_shapelet_samples=100, min_per_class=5)
    t.fit(X, y)
    with pytest.raises(ValueError, match="shorter"):
        t.transform(X[:, :, :8])


@pytest.mark.parametrize("n", [1, 2, 21, 500, 5000])
def test_sort_pairs(n):
    rng = np.random.default_rng(n)
    for v in (rng.normal(size=n), rng.integers(0, 4, n) * 1.0, np.arange(n) * -1.0):
        labels = np.arange(n)
        out = v.copy()
        _sort_pairs(out, labels, n)
        np.testing.assert_array_equal(out, np.sort(v))
        np.testing.assert_array_equal(v[labels], out)
        if np.ptp(v) > 0:
            out, labels = v.copy(), np.arange(n)
            keys = np.empty((2, n), np.uint64)
            _radix_sort_pairs(
                out, labels, n, v.min(), v.max(), *keys, np.empty(n), np.arange(n)
            )
            np.testing.assert_array_equal(out, np.sort(v))
            np.testing.assert_array_equal(v[labels], out)


def _direct_forest(X, y, Z, clf):
    """SimpleRotationForest from the full rotation, _grow and _add_proba."""
    n, k = len(X), int(y.max()) + 1
    low, span = X.min(axis=0), np.ptp(X, axis=0)
    X, Z = (X - low) / span, (Z - low) / span
    mf = _max_features("sqrt", X.shape[1])
    out, oob, seen = np.zeros((len(Z), k)), np.zeros((n, k)), np.zeros(n)
    seeds = np.random.SeedSequence(clf.random_state).spawn(clf.n_estimators)
    for child in seeds:
        rot, tree_seq, boot_seq = child.spawn(3)
        rotation = _rotation(
            X, np.random.default_rng(rot), 3, 0.5, clf.sampling, y
        )
        R = _rotate(X, rotation)
        RT = np.ascontiguousarray(R.T)
        seed = int(tree_seq.generate_state(1)[0])
        _add_proba(_rotate(Z, rotation), *_grow(RT, y, np.arange(n), k, mf, 1, seed), out)
        rng = np.random.default_rng(boot_seq)
        boot = rng.integers(0, n, n).astype(np.int64)
        left_out = ~np.isin(np.arange(n), boot)
        seed = int(rng.integers(np.iinfo(np.uint32).max))
        part = np.zeros((left_out.sum(), k))
        _add_proba(R[left_out], *_grow(RT, y, boot, k, mf, 1, seed), part)
        oob[left_out] += part
        seen += left_out
    return out / len(seeds), oob / seen[:, None]


@pytest.mark.parametrize(
    "sampling, n", [("tree", 120), ("tree-class", 120), ("class", 120), ("tree", 900)]
)
def test_forest_matches_the_direct_version(sampling, n):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(n + 50, 32))
    y = (X[:, 0] + X[:, 1] * X[:, 2] > 0).astype(np.int64) + (X[:, 3] > 1)
    clf = SimpleRotationForest(n_estimators=25, sampling=sampling, random_state=5)
    oob = clf.fit_predict_proba(X[:n], y[:n])
    probs, direct = _direct_forest(X[:n], y[:n], X[n:], clf)
    np.testing.assert_allclose(clf.predict_proba(X[n:]), probs, atol=1e-12)
    np.testing.assert_allclose(oob, direct, atol=1e-12)
