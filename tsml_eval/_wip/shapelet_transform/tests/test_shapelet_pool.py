"""Pool shapelets enter STRIDE as the draws they replace would, and never leak."""

import numpy as np
import pytest

from tsml_eval._wip.shapelet_transform import _shapelet_pool as sp
from tsml_eval._wip.shapelet_transform._class_floor import (
    ClassFloorTransform,
    add_representations,
)
from tsml_eval._wip.shapelet_transform.build_shapelet_pool import best_shapes
from tsml_eval.experiments import get_classifier_by_name

HERE = sp.Path(sp.__file__).parent
UCR = [n.strip() for n in open(HERE / "ucr142.txt") if n.strip()]
OPTIONS = dict(
    n_shapelet_samples=600,
    random_state=3,
    min_per_class=20,
    hilbert=True,
    diff=True,
    lean=True,
    score_cases=1000,
    max_shapelets=60,
)


def _data(n=40, k=2, length=60, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % k
    X = rng.normal(size=(n, 1, length))
    X[y == 1, 0, 20:35] += 2 * np.sin(np.linspace(0, 6, 15))
    return X, y


def _pool(names=("GunPoint", "Coffee", "CricketX"), n=300):
    parts = {}
    for i, name in enumerate(names):
        shapes, rep = sp.random_shapes(n, seed=i)
        order = np.random.default_rng(i).permutation(len(shapes))
        parts[name] = shapes[order], rep[order]
    return sp.ShapeletPool.build(parts)


def _kept(t):
    return {
        (dims, int(d), bool(z), s[-1].tobytes(), float(c), float(s[0]))
        for s, dims, d, z, c in zip(
            t.shapelets, t.shapelet_channels_, t.dilations_, t.normalise_, t.cutoffs_
        )
    }


@pytest.mark.parametrize("score_cases", [1000, 20])
def test_no_share_is_stride(score_cases):
    """With no pool shapes the kept shapelets, cutoffs and features are 0.4's."""
    X, y = _data()
    options = {**OPTIONS, "score_cases": score_cases}
    base = ClassFloorTransform(**options)
    mine = sp.PoolTransform(_pool(), "Beef", 0.0, **options)
    F, G = base.fit_transform(X, y), mine.fit_transform(X, y)
    assert _kept(base) == _kept(mine)
    assert (mine.pool_ids_ == -1).all()
    np.testing.assert_allclose(np.sort(F, axis=1), np.sort(G, axis=1), rtol=1e-6)


@pytest.mark.parametrize("n, score_cases", [(40, 1000), (40, 20)])
def test_pool_scores_and_features_by_hand(n, score_cases):
    """Kept pool shapelets have the MAX, PPV and F score of a direct calculation."""
    X, y = _data(n)
    pool = _pool()
    t = sp.PoolTransform(pool, "Beef", 1.0, **{**OPTIONS, "score_cases": score_cases})
    F = t.fit_transform(X, y)
    np.testing.assert_allclose(F, t.transform(X), rtol=1e-5, atol=1e-5)
    assert (t.pool_ids_ >= 0).all()
    Z = add_representations(X, diff=True, hilbert=True)
    rows = np.arange(n) if t._rows is None else t._rows
    width = len(t.shapelets)
    for j in range(0, width, 5):
        d, channel, shape = t.dilations_[j], t.shapelets[j][3], t.shapelets[j][-1]
        assert pool.representation[t.pool_ids_[j]] == channel
        np.testing.assert_allclose(shape, pool.shapes[t.pool_ids_[j]], atol=1e-9)
        start = np.arange(60 - 10 * d)
        W = Z[:, channel][:, start[:, None] + d * np.arange(11)]
        if t.normalise_[j]:
            W = W - W.mean(-1, keepdims=True)
            W = W / W.std(-1, keepdims=True)
        R = W @ shape
        np.testing.assert_allclose(F[:, j], R.max(1), rtol=1e-4, atol=1e-4)
        ppv = (R > t.cutoffs_[j]).mean(1)
        np.testing.assert_allclose(F[:, width + j], ppv, atol=1.01 / len(start))
        # One-way F of the class against the rest, the better of MAX and PPV.
        best = 0
        for f in (R.max(1), ppv):
            a, b = (f[rows][y[rows] == c] for c in (0, 1))
            within = ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()
            m = f[rows].mean()
            between = len(a) * (a.mean() - m) ** 2 + len(b) * (b.mean() - m) ** 2
            if within > 0:
                best = max(best, between / (within / (len(rows) - 2)))
        np.testing.assert_allclose(t.shapelets[j][0], best, rtol=1e-6)


def test_half_replaces_half_and_leaves_the_rest():
    X, y = _data()
    seen = []

    class Spy(sp.PoolTransform):
        def _make_bank(self, *args):
            seen.append(super()._make_bank(*args))
            return seen[-1]

    for share in (0.0, 0.5):
        Spy(_pool(), "Beef", share, **OPTIONS).fit(X, y)
    own = seen[0]
    half = next(b for b in seen[1:] if b.foreign.any())
    assert half.foreign.sum() == 300
    # Paired: the same case, place, channel, dilation and normalisation throughout.
    for name in ("candidates", "strides", "normalised", "refs", "u"):
        np.testing.assert_array_equal(getattr(own, name), getattr(half, name))
    rest = ~half.foreign
    np.testing.assert_array_equal(own.scores[rest], half.scores[rest])
    np.testing.assert_array_equal(own.threshold[rest], half.threshold[rest])
    assert (own.scores[half.foreign] != half.scores[half.foreign]).mean() > 0.9
    # No shape is used twice while others of its representation are unused.
    ids = half.shape_ids[half.foreign]
    assert len(set(ids)) == len(ids)


def test_half_random_replaces_the_same_draws_as_half(tmp_path, monkeypatch):
    """The two half arms differ only in where the replaced shapes come from."""
    monkeypatch.setenv("STRIDE_POOL_DIR", str(tmp_path))
    half = sp.make_stride_pool("STRIDE-Half-N10", "GunPoint", 3)
    other = sp.make_stride_pool("STRIDE-HalfRandom-N10", "GunPoint", 3)
    assert half.pool.endswith("pool.npz") and other.pool.endswith("random.npz")
    a, b = half.get_params(), other.get_params()
    assert a.pop("pool") != b.pop("pool") and a == b
    masks = []
    for problems in (("Coffee",), ("random-walk",)):
        pool = _pool(problems)
        bank = sp._PoolBank(
            sp.BASE, 300, 3, pool, pool.allowed("GunPoint"), 0.5, 11, 1
        )
        masks.append(bank.foreign)
    np.testing.assert_array_equal(*masks)
    assert masks[0].sum() == 150


def test_result_does_not_depend_on_batches(monkeypatch):
    from tsml_eval._wip.shapelet_transform import _class_floor

    X, y = _data()
    pool = _pool()
    whole = sp.PoolTransform(pool, "Beef", 0.5, **OPTIONS).fit(X, y)
    monkeypatch.setattr(_class_floor, "_lean_batch", lambda n: 100)
    parts = sp.PoolTransform(pool, "Beef", 0.5, **OPTIONS).fit(X, y)
    assert _kept(whole) == _kept(parts)


def test_families_cover_ucr():
    listed = [n for names in sp.FAMILIES.values() for n in names]
    assert len(listed) == len(set(listed))
    assert set(listed) <= set(UCR)
    # A family named after a problem must hold that problem.
    for name in set(sp.FAMILIES) & set(UCR):
        assert name in sp.FAMILIES[name]


def test_own_family_is_never_used(tmp_path):
    pool = _pool(("GunPoint", "GunPointAgeSpan", "Coffee"))
    pool.save(tmp_path / "pool.npz")
    pool = sp.ShapeletPool.load(tmp_path / "pool.npz")
    used = {
        p: set(pool.problem[np.concatenate(pool.allowed(p))])
        for p in ("GunPointOldVersusYoung", "Coffee", "Beef")
    }
    assert used["GunPointOldVersusYoung"] == {"Coffee"}
    assert used["Coffee"] == {"GunPoint", "GunPointAgeSpan"}
    assert used["Beef"] == {"GunPoint", "GunPointAgeSpan", "Coffee"}
    pool.keep[:] = True
    with pytest.raises(ValueError, match="own family"):
        pool.allowed("GunPointMaleVersusFemale")


def test_near_duplicates_go_after_the_family():
    """A shape whose only match is in the excluded family stays."""
    shapes, rep = sp.random_shapes(20, seed=1)
    pool = sp.ShapeletPool.build({"GunPoint": (shapes, rep), "Coffee": (shapes, rep)})
    size = [len(np.concatenate(pool.allowed(p))) for p in ("GunPoint", "Coffee", "Beef")]
    assert size[0] == size[1] == size[2] <= 60
    for ids in pool.allowed("Beef"):
        c = pool.shapes[ids] @ pool.shapes[ids].T / 11
        assert (c[np.triu_indices(len(ids), 1)] <= sp.SIMILAR + 1e-6).all()


def test_best_shapes_are_distinct_and_unit():
    X, y = _data()
    options = dict(n_shapelet_samples=600, min_per_class=20, max_shapelets=60)
    shapes, rep = best_shapes(X, y, size=25, **options)
    assert len(shapes) == len(rep) <= 25
    np.testing.assert_allclose(shapes.mean(1), 0, atol=1e-9)
    np.testing.assert_allclose(shapes.std(1), 1, atol=1e-9)


def test_few_cases():
    y = np.repeat([0, 1, 2], [3, 8, 20])
    rows = sp.few_cases(y, 5, 0)
    assert np.bincount(y[rows]).tolist() == [3, 5, 5]
    np.testing.assert_array_equal(rows, sp.few_cases(y, 5, 0))


@pytest.mark.parametrize("length", [60, 15])
def test_arms_by_name(tmp_path, monkeypatch, length):
    """Every arm is registered, and works on series too short for 11 points."""
    monkeypatch.setenv("STRIDE_POOL_DIR", str(tmp_path))
    _pool().save(tmp_path / "pool.npz")
    _pool(("random-walk",)).save(tmp_path / "random.npz")
    monkeypatch.setattr(
        sp, "ClassFloorTransform", lambda **k: ClassFloorTransform(**{**k, **SMALL})
    )
    real = sp.PoolTransform
    monkeypatch.setattr(sp, "PoolTransform", lambda *a, **k: real(*a, **{**k, **SMALL}))
    rng = np.random.default_rng(0)
    y = np.array(["b", "a"])[np.arange(24) % 2]
    X = rng.normal(size=(24, 1, length))
    X[y == "a", 0, 3:12] += 3
    for name, (arm, size) in sp.ARMS.items():
        if length == 15 and size:
            continue
        clf = get_classifier_by_name(name, random_state=1, problem="SmoothSubspace")
        assert clf.share == sp.SHARES[arm] and clf.cases_per_class == size
        p = clf.fit(X[:16], y[:16]).predict_proba(X[16:])
        np.testing.assert_allclose(p.sum(1), 1)


SMALL = dict(n_shapelet_samples=300, min_per_class=10, max_shapelets=30)
