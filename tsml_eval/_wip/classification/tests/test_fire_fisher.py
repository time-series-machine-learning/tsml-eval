"""Tests for FIRE with Fisher feature selection."""

import numpy as np
from aeon.testing.data_generation import make_example_3d_numpy

from tsml_eval._wip.classification import FIRE
from tsml_eval._wip.classification._fire_fisher import FIREFisher, fisher_scores


def test_fisher_scores_rank_the_separating_column_first():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 20)
    X = rng.normal(size=(40, 3))
    X[:, 1] += 3 * y
    assert np.argmax(fisher_scores(X, y)) == 1


def test_selection_keeps_the_percentage_and_applies_at_predict():
    X, y = make_example_3d_numpy(n_cases=20, n_timepoints=40, random_state=0)
    full = FIRE(max_interval_depth=2, n_estimators=5, random_state=0).fit(X, y)
    sel = FIREFisher(40, max_interval_depth=2, n_estimators=5, random_state=0)
    sel.fit(X, y)
    assert sel.n_features_used_ == int(full.n_features_used_ * 0.4)
    # the narrowed mask is a subset of the constant filter's mask
    assert not (sel._keep_cols_ & ~full._keep_cols_).any()
    proba = sel.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert sel._transform_kept(X).shape[1] == sel.n_features_used_


def test_hundred_percent_matches_fire():
    X, y = make_example_3d_numpy(n_cases=20, n_timepoints=40, random_state=1)
    a = FIRE(max_interval_depth=2, n_estimators=5, random_state=0).fit(X, y)
    b = FIREFisher(100, max_interval_depth=2, n_estimators=5, random_state=0)
    np.testing.assert_allclose(a.predict_proba(X), b.fit(X, y).predict_proba(X))


def test_hilbert_representations_shift_a_cosine_by_90_degrees():
    from tsml_eval._wip.classification._shared_interval_transform import (
        hilbert_transform_3d,
        local_hilbert_3d,
    )

    t = np.arange(256)
    x = np.cos(2 * np.pi * 0.1 * t)[None, None, :]
    target = -np.sin(2 * np.pi * 0.1 * t)
    for rep in (hilbert_transform_3d(x), local_hilbert_3d(x)):
        assert rep.shape == x.shape
        np.testing.assert_allclose(rep[0, 0, 20:-20], target[20:-20], atol=0.03)


def test_fire_with_hilbert_representations():
    X, y = make_example_3d_numpy(n_cases=20, n_timepoints=40, random_state=0)
    clf = FIRE(
        representations=("base", "hilbert", "hlocal"),
        max_interval_depth=2,
        n_estimators=5,
        random_state=0,
    )
    np.testing.assert_allclose(clf.fit(X, y).predict_proba(X).sum(axis=1), 1.0)


def test_whole_series_adds_one_interval_and_keeps_the_random_ones():
    X, y = make_example_3d_numpy(n_cases=20, n_timepoints=40, random_state=0)
    kw = dict(
        representations=("base", "hlocal", "periodogram"),
        max_interval_depth=2,
        n_estimators=5,
        random_state=0,
    )
    a = FIRE(**kw).fit(X, y)
    b = FIRE(whole_series=True, **kw).fit(X, y)
    lengths = [
        r.shape[2] for r in b._transformer._representations(X, fit_periodogram=False)
    ]
    for ia, ib, m in zip(a._transformer.intervals_, b._transformer.intervals_, lengths):
        assert list(ib[:-1]) == list(ia)
        assert ib[-1] == (0, m, 1)
    np.testing.assert_allclose(b.predict_proba(X).sum(axis=1), 1.0)


def test_fisher_with_whole_series():
    X, y = make_example_3d_numpy(n_cases=20, n_timepoints=40, random_state=0)
    clf = FIREFisher(
        60, whole_series=True, max_interval_depth=2, n_estimators=5, random_state=0
    )
    np.testing.assert_allclose(clf.fit(X, y).predict_proba(X).sum(axis=1), 1.0)


def test_ar_representation_is_pulsars_order():
    from tsml_eval._wip.classification._shared_interval_transform import (
        ar_coefficients_3d,
    )

    X, y = make_example_3d_numpy(n_cases=20, n_timepoints=150, random_state=0)
    A = ar_coefficients_3d(X)
    assert A.shape == (20, 1, 13) and np.isfinite(A).all()
    clf = FIRE(
        representations=("base", "hlocal", "ar"),
        max_interval_depth=2,
        n_estimators=5,
        random_state=0,
    )
    np.testing.assert_allclose(clf.fit(X, y).predict_proba(X).sum(axis=1), 1.0)


def test_dilated_intervals_are_added_and_contiguous_ones_unchanged():
    from tsml_eval._wip.classification._shared_interval_transform import (
        dilated_intervals,
    )

    rng = np.random.RandomState(0)
    for s, e, d in dilated_intervals(150, 50, rng):
        assert d in (2, 4, 8, 16) and 0 <= s and e <= 150
        assert len(range(s, e, d)) >= 3
    assert dilated_intervals(4, 5, rng) == []  # too short for any dilation

    X, y = make_example_3d_numpy(n_cases=20, n_timepoints=60, random_state=0)
    kw = dict(
        representations=("base", "hlocal", "periodogram"),
        whole_series=True,
        max_interval_depth=2,
        n_estimators=5,
        random_state=0,
    )
    a = FIRE(**kw).fit(X, y)
    b = FIRE(dilated_intervals=True, **kw).fit(X, y)
    for ia, ib in zip(a._transformer.intervals_, b._transformer.intervals_):
        assert list(ib[: len(ia)]) == list(ia)
        assert len(ib) > len(ia) and all(d > 1 for _, _, d in ib[len(ia) :])
    assert b._transformer.n_features_ > a._transformer.n_features_
    np.testing.assert_allclose(b.predict_proba(X).sum(axis=1), 1.0)


def test_wide_dilated_intervals_and_dyadic_partitions():
    from tsml_eval._wip.classification._shared_interval_transform import (
        dilated_intervals,
        dyadic_partitions,
    )

    rng = np.random.RandomState(0)
    wide = dilated_intervals(300, 40, rng, max_dilation=128, min_dilation=32)
    assert wide and all(d in (32, 64, 128) for _, _, d in wide)
    assert all(e <= 300 and len(range(s, e, d)) >= 3 for s, e, d in wide)
    assert dilated_intervals(60, 5, rng, max_dilation=128, min_dilation=32) == []

    parts = dyadic_partitions(100, 3, 4)
    assert len(parts) == 2 + 4 + 8 + 16
    for k in (2, 4, 8, 16):  # each depth tiles the series exactly
        level = [p for p in parts if p[0] == 0][{2: 0, 4: 1, 8: 2, 16: 3}[k]]
        assert level[1] == 100 // k
    assert len(dyadic_partitions(20, 3, 4)) == 2 + 4  # depth 3 would be too short

    X, y = make_example_3d_numpy(n_cases=20, n_timepoints=150, random_state=0)
    kw = dict(
        representations=("base", "hlocal", "periodogram"),
        whole_series=True,
        dilated_intervals=True,
        max_interval_depth=2,
        n_estimators=5,
        random_state=0,
    )
    a = FIRE(**kw).fit(X, y)
    for extra in ("wide_dilated_intervals", "dyadic_partitions"):
        b = FIRE(**{extra: True}, **kw).fit(X, y)
        for ia, ib in zip(a._transformer.intervals_, b._transformer.intervals_):
            assert list(ib[: len(ia)]) == list(ia)  # earlier sets unchanged
        assert b._transformer.n_features_ > a._transformer.n_features_
        np.testing.assert_allclose(b.predict_proba(X).sum(axis=1), 1.0)


def test_fire_fisher_names_for_wide_dilation_and_partitions():
    from tsml_eval.experiments import get_classifier_by_name

    c = get_classifier_by_name("fire-fisher-60-w-d-wd-r-base+hlocal+periodogram")
    assert c.wide_dilated_intervals and not c.dyadic_partitions and c.dilated_intervals
    c = get_classifier_by_name("fire-fisher-60-w-d-p-r-base+hlocal+periodogram")
    assert c.dyadic_partitions and not c.wide_dilated_intervals
    assert c.representations == ("base", "hlocal", "periodogram")


def test_pulsar_head_matches_pulsar_calibration():
    from sklearn.calibration import CalibratedClassifierCV

    from tsml_eval.experiments import get_classifier_by_name

    c = get_classifier_by_name("fire-fisher-60-w-d-ph-r-base+hlocal+periodogram")
    assert c.pulsar_head and c.n_estimators == 50 and c.dilated_intervals
    c = get_classifier_by_name("fire-fisher-60-w-d-ph200-r-base+hlocal+periodogram")
    assert c.pulsar_head and c.n_estimators == 200
    assert c.representations == ("base", "hlocal", "periodogram")

    X, y = make_example_3d_numpy(n_cases=20, n_timepoints=60, random_state=0)
    clf = FIRE(
        representations=("base", "hlocal"),
        max_interval_depth=2,
        n_estimators=10,
        pulsar_head=True,
        random_state=0,
    ).fit(X, y)
    et = clf._fit_head("extratrees", clf._transformer.transform(X)[:, :50], y)
    assert isinstance(et, CalibratedClassifierCV) and len(et.calibrated_classifiers_) == 5
    np.testing.assert_allclose(clf.predict_proba(X).sum(axis=1), 1.0)

    y_small = y.copy()  # a class with 3 cases: single fit, prefit calibration
    y_small[:] = 0
    y_small[:3] = 1
    np.testing.assert_allclose(
        FIRE(
            representations=("base",),
            max_interval_depth=2,
            n_estimators=10,
            pulsar_head=True,
            random_state=0,
        ).fit(X, y_small).predict_proba(X).sum(axis=1),
        1.0,
    )


def test_receptive_field_local_series():
    from tsml_eval._wip.classification._shared_interval_transform import (
        PULSAR_STATISTICS,
        local_statistic_series,
        sample_local_specs,
    )
    from tsml_eval.experiments import get_classifier_by_name

    rng = np.random.RandomState(0)
    specs = sample_local_specs([150, 75], 8, rng)
    assert len(specs) == 16 and len(set(specs)) == 16
    for r, w, d, stat in specs:
        m = (150, 75)[r]
        assert w in (7, 9, 11) and d in (1, 2, 4, 8, 16) and stat in PULSAR_STATISTICS
        assert m - (w - 1) * d >= 6
    X, y = make_example_3d_numpy(
        n_cases=20, n_channels=2, n_timepoints=60, random_state=0
    )
    series = local_statistic_series([X], [(0, 7, 2, "mean")])
    assert series[0].shape == (20, 2, 60 - 6 * 2)
    np.testing.assert_allclose(
        series[0][3, 1, 5], X[3, 1, 5 : 5 + 13 : 2].mean(), rtol=1e-5
    )

    X, y = make_example_3d_numpy(n_cases=20, n_timepoints=100, random_state=0)
    kw = dict(
        representations=("base", "hlocal", "periodogram"),
        whole_series=True,
        dilated_intervals=True,
        max_interval_depth=2,
        n_estimators=5,
        random_state=0,
    )
    a = FIRE(**kw).fit(X, y)
    b = FIRE(local_series=4, **kw).fit(X, y)
    ta, tb = a._transformer, b._transformer
    n = len(ta.intervals_)
    assert len(tb.intervals_) == n + len(tb.local_specs_) and tb.local_specs_
    for ia, ib in zip(ta.intervals_, tb.intervals_[:n]):
        assert list(ia) == list(ib)  # base intervals unchanged
    for iv in tb.intervals_[n:]:
        assert len(iv) == 33 and iv[-1][0] == 0  # 32 random plus whole series
    np.testing.assert_array_equal(
        tb.transform(X)[:, : ta.n_features_], ta.transform(X)
    )
    np.testing.assert_allclose(b.predict_proba(X).sum(axis=1), 1.0)

    c = get_classifier_by_name("fire-fisher-60-w-d-rf8-r-base+hlocal+periodogram")
    assert c.local_series == 8 and c.dilated_intervals and c.whole_series
    assert c.representations == ("base", "hlocal", "periodogram")


def test_length_floor():
    from tsml_eval.experiments import get_classifier_by_name

    kw = dict(
        representations=("base", "hlocal", "periodogram"),
        whole_series=True,
        dilated_intervals=True,
        n_estimators=5,
        random_state=0,
    )
    for m in (200, 40):
        X, y = make_example_3d_numpy(n_cases=20, n_timepoints=m, random_state=0)
        a = FIRE(**kw).fit(X, y)
        b = FIRE(length_floor=45, **kw).fit(X, y)
        for ia, ib, rep_len in zip(
            a._transformer.intervals_,
            b._transformer.intervals_,
            [m, m, a._transformer._representations(X, False)[2].shape[2]],
        ):
            floor = max(3, min(45, int(0.5 * rep_len)))
            # same number of random intervals, all at least the floor
            n_random = sum(1 for _, _, d in ia if d == 1) - 1
            lengths = [len(range(s, e, d)) for s, e, d in ib]
            assert sum(1 for _, _, d in ib if d == 1) - 1 == n_random
            assert min(lengths) >= floor
        np.testing.assert_allclose(b.predict_proba(X).sum(axis=1), 1.0)

    c = get_classifier_by_name("fire-fisher-60-w-d-l25-r-base+hlocal+periodogram")
    assert c.length_floor == 25 and c.local_series == 0
    c = get_classifier_by_name("fire-fisher-60-w-d-rf16-l45-r-base+hlocal+periodogram")
    assert c.length_floor == 45 and c.local_series == 16


def test_uniform_positions():
    from tsml_eval._wip.classification._shared_interval_transform import (
        drcif_random_intervals,
        uniform_position,
    )
    from tsml_eval.experiments import get_classifier_by_name

    rng, r2 = np.random.RandomState(0), np.random.RandomState(1)
    m = 100
    cov = np.zeros(m)
    for iv in drcif_random_intervals(m, 20000, rng, 3, 0.5, False):
        s, e, d = uniform_position(m, len(range(*iv)), 1, r2, 3)
        assert 0 <= s and e <= m and e - s >= 3
        cov[s:e] += 1
    tenths = [c.mean() for c in np.array_split(cov / cov.mean(), 10)]
    assert min(tenths) > 0.9 and max(tenths) < 1.1  # flat, not 0.4 at the ends
    for _ in range(200):  # dilated, near the edges
        s, e, d = uniform_position(50, 20, 2, r2, 3)
        assert d == 2 and 0 <= s and e <= 50 and len(range(s, e, d)) >= 3

    X, y = make_example_3d_numpy(n_cases=20, n_timepoints=80, random_state=0)
    kw = dict(
        representations=("base", "hlocal", "periodogram"),
        whole_series=True,
        dilated_intervals=True,
        max_interval_depth=2,
        n_estimators=5,
        random_state=0,
    )
    a = FIRE(**kw).fit(X, y)
    b = FIRE(uniform_positions=True, **kw).fit(X, y)
    for ia, ib in zip(a._transformer.intervals_, b._transformer.intervals_):
        assert len(ia) == len(ib)
        assert [d for *_, d in ia] == [d for *_, d in ib]  # dilations kept
        assert sum(x != y for x, y in zip(ia, ib)) > len(ia) // 2  # repositioned
    np.testing.assert_allclose(b.predict_proba(X).sum(axis=1), 1.0)
    c = get_classifier_by_name("fire-fisher-60-w-d-u-r-base+hlocal+periodogram")
    assert c.uniform_positions and c.length_floor is None


def test_located_dilation_scheme():
    from tsml_eval._wip.classification._shared_interval_transform import (
        drcif_random_intervals,
        located_dilated_intervals,
    )
    from tsml_eval.experiments import get_classifier_by_name

    rng = np.random.RandomState(0)
    ivs = located_dilated_intervals(200, 2000, rng)
    assert all(0 <= s and e <= 200 and len(range(s, e, d)) >= 3 for s, e, d in ivs)
    ds = np.array([d for *_, d in ivs])
    assert ds.max() > 16  # uncapped
    # point counts follow the DrCIF rule for the same draws
    a = drcif_random_intervals(200, 50, np.random.RandomState(1), 3, 0.5, False)
    b = located_dilated_intervals(200, 50, np.random.RandomState(1))
    assert [e - s for s, e, _ in a][0] == len(range(*b[0]))

    X, y = make_example_3d_numpy(n_cases=20, n_timepoints=80, random_state=0)
    clf = FIRE(
        representations=("base", "hlocal"),
        dilated_intervals=True,
        dilation_scheme="located",
        max_interval_depth=2,
        n_estimators=5,
        random_state=0,
    ).fit(X, y)
    np.testing.assert_allclose(clf.predict_proba(X).sum(axis=1), 1.0)
    c = get_classifier_by_name("fire-fisher-60-w-dl-r-base+hlocal+periodogram")
    assert c.dilation_scheme == "located" and c.dilated_intervals and c.whole_series
    c = get_classifier_by_name("fire-fisher-60-w-d-r-base+hlocal+periodogram")
    assert c.dilation_scheme == "pulsar"


def test_fft_real_and_imaginary_representations():
    from tsml_eval.experiments import get_classifier_by_name

    X, y = make_example_3d_numpy(n_cases=20, n_timepoints=60, random_state=0)
    clf = FIRE(
        representations=("base", "hlocal", "fftre", "fftim"),
        whole_series=True,
        dilated_intervals=True,
        max_interval_depth=2,
        n_estimators=5,
        random_state=0,
    ).fit(X, y)
    reps = clf._transformer._representations(X, False)
    F = np.fft.rfft(X, axis=-1)
    assert reps[2].shape == (20, 1, 31)
    np.testing.assert_allclose(reps[2], F.real)
    np.testing.assert_allclose(reps[3], F.imag)
    np.testing.assert_allclose(clf.predict_proba(X).sum(axis=1), 1.0)
    c = get_classifier_by_name("fire-fisher-60-w-d-r-base+hlocal+fftre+fftim")
    assert c.representations == ("base", "hlocal", "fftre", "fftim")


def test_ar_residual_representation():
    from tsml_eval._wip.classification._ar_vendored import ar_residuals_3d

    rng = np.random.RandomState(0)
    y = np.zeros(300)
    for t in range(2, 300):
        y[t] = 0.6 * y[t - 1] - 0.3 * y[t - 2] + rng.randn()
    r = ar_residuals_3d(np.stack([y, y])[:, None, :])
    assert r.shape == (2, 1, 300)
    assert 0.85 < r[0, 0, 20:].std() < 1.1  # close to the innovation sd of 1
    X, yc = make_example_3d_numpy(n_cases=20, n_timepoints=60, random_state=0)
    clf = FIRE(
        representations=("base", "hlocal", "periodogram", "arres"),
        whole_series=True,
        dilated_intervals=True,
        max_interval_depth=2,
        n_estimators=5,
        random_state=0,
    ).fit(X, yc)
    np.testing.assert_allclose(clf.predict_proba(X).sum(axis=1), 1.0)


def test_feature_ablation_codes():
    from tsml_eval.experiments import get_classifier_by_name
    from tsml_eval.experiments._get_classifier import _FIRE_FEATURE_CODES

    X, y = make_example_3d_numpy(n_cases=20, n_timepoints=60, random_state=0)
    kw = dict(
        representations=("base",), max_interval_depth=2, n_estimators=5, random_state=0
    )
    full = FIRE(**kw).fit(X, y)._transformer
    names = set(full._stat_names) | set(full._catch22_names)
    assert set(_FIRE_FEATURE_CODES.values()) == names and len(names) == 14
    for code, name in _FIRE_FEATURE_CODES.items():
        c = get_classifier_by_name(
            f"fire-fisher-60-w-d-x{code}-r-base+hlocal+periodogram"
        )
        assert c.exclude_features == (name,) and c.dilated_intervals
        assert c.representations == ("base", "hlocal", "periodogram")
    t = FIRE(exclude_features=("row_slope", "CO_f1ecac"), **kw).fit(X, y)._transformer
    assert "row_slope" not in t._stat_names and "CO_f1ecac" not in t._catch22_names
    assert t.n_features_ < full.n_features_


def test_explained_variance_scores():
    from scipy.stats import f_oneway, kruskal, spearmanr
    from sklearn.feature_selection import f_classif, f_regression

    from tsml_eval._wip.classification._fire_fisher import (
        explained_variance_scores,
        fisher_scores,
    )
    from tsml_eval.experiments import get_classifier_by_name

    rng = np.random.RandomState(0)
    X = rng.randn(90, 40) * rng.uniform(0.1, 10, 40)
    y = np.repeat([0, 1, 2], 30)
    X[:, :10] += y[:, None] * rng.uniform(0, 2, 10)
    eta = explained_variance_scores(X, y)
    # monotone in the ANOVA F statistic, so the same ranking as f_classif
    F = f_classif(X, y)[0]
    np.testing.assert_allclose(F, (eta / 2) / ((1 - eta) / 87), rtol=1e-8)
    assert np.array_equal(np.argsort(eta), np.argsort(F))
    # equal class sizes: same ranking as PULSAR's Fisher score
    assert np.array_equal(np.argsort(eta), np.argsort(fisher_scores(X, y)))
    # ranks: monotone in Kruskal-Wallis H (no ties)
    er = explained_variance_scores(X, y, rank=True)
    H = np.array([kruskal(*(X[y == k, j] for k in range(3)))[0] for j in range(40)])
    assert np.array_equal(np.argsort(er), np.argsort(H))
    # regression: r^2, the same ranking as f_regression; Spearman on ranks
    t = X[:, 0] * 0.5 + rng.randn(90)
    r2 = explained_variance_scores(X, t, regression=True)
    assert np.array_equal(np.argsort(r2), np.argsort(f_regression(X, t)[0]))
    rs = explained_variance_scores(X, t, rank=True, regression=True)
    np.testing.assert_allclose(
        rs, [spearmanr(X[:, j], t)[0] ** 2 for j in range(40)], rtol=1e-8
    )
    assert np.all((eta >= 0) & (eta <= 1))
    # a constant column scores 0
    X[:, 5] = 3.0
    assert explained_variance_scores(X, y)[5] == 0.0

    for name, score in (("eta2", "eta2"), ("eta2rank", "eta2rank")):
        c = get_classifier_by_name(
            f"fire-fisher-60-w-d-{name}-r-base+hlocal+periodogram"
        )
        assert c.selection_score == score and c.dilated_intervals
        assert c.feature_selection_percentage == 60
    Xs, ys = make_example_3d_numpy(n_cases=20, n_timepoints=60, random_state=0)
    from tsml_eval._wip.classification._fire_fisher import FIREFisher

    clf = FIREFisher(
        feature_selection_percentage=60,
        selection_score="eta2rank",
        representations=("base",),
        max_interval_depth=2,
        n_estimators=5,
        random_state=0,
    ).fit(Xs, ys)
    np.testing.assert_allclose(clf.predict_proba(Xs).sum(axis=1), 1.0)


def test_pridge_head_and_cawpe_weighting():
    import pytest

    from tsml_eval._wip.classification._fire_fisher import FIREFisher
    from tsml_eval.experiments import get_classifier_by_name

    X, y = make_example_3d_numpy(n_cases=30, n_timepoints=60, random_state=0)
    kw = dict(
        feature_selection_percentage=60,
        representations=("base", "hlocal"),
        max_interval_depth=2,
        n_estimators=10,
        random_state=0,
    )
    eq = FIREFisher(heads=("extratrees", "pridge"), **kw).fit(X, y)
    assert eq.head_weights_ == {"extratrees": 1.0, "pridge": 1.0}
    np.testing.assert_allclose(eq.predict_proba(X).sum(axis=1), 1.0)

    cw = FIREFisher(heads=("extratrees", "pridge"), head_weighting="cawpe", **kw)
    cw.fit(X, y)
    acc = cw._head_train_acc_
    assert set(acc) == {"extratrees", "pridge"}
    assert all(0 <= a <= 1 for a in acc.values())
    for name in acc:
        assert cw.head_weights_[name] == pytest.approx(acc[name] ** 4)
    # the predicting forest is the refit without bootstrap
    assert cw._heads_["extratrees"].bootstrap is False
    p = cw.predict_proba(X)
    Xk = cw._transform_kept(X)
    w = cw.head_weights_
    manual = sum(w[n] * cw._head_proba(h, Xk) for n, h in cw._heads_.items())
    np.testing.assert_allclose(p, manual / sum(w.values()), rtol=1e-6)

    with pytest.raises(ValueError, match="pridge"):
        FIREFisher(head_weighting="cawpe", **kw).fit(X, y)

    c = get_classifier_by_name("fire-fisher-60-w-d-eta2rank-pr-r-base+hlocal+periodogram")
    assert c.heads == ("extratrees", "pridge") and c.head_weighting == "equal"
    assert c.selection_score == "eta2rank"
    c = get_classifier_by_name(
        "fire-fisher-60-w-d-eta2rank-pr-cawpe-r-base+hlocal+periodogram"
    )
    assert c.heads == ("extratrees", "pridge") and c.head_weighting == "cawpe"
    assert c.representations == ("base", "hlocal", "periodogram")


def test_interval_pruning_and_oversampling():
    import copy

    from tsml_eval._wip.classification._fire_fisher import FIREFisher
    from tsml_eval.experiments import get_classifier_by_name

    X, y = make_example_3d_numpy(n_cases=30, n_timepoints=80, random_state=0)
    kw = dict(
        selection_score="eta2rank",
        representations=("base", "hlocal", "periodogram"),
        whole_series=True,
        dilated_intervals=True,
        max_interval_depth=3,
        n_estimators=10,
        random_state=0,
    )
    full = FIREFisher(feature_selection_percentage=100, **kw).fit(X, y)
    n_full = sum(len(iv) for iv in full._transformer.intervals_)

    clf = FIREFisher(interval_selection_percentage=50, **kw)
    # keep a copy of the unpruned transform to check the pruned columns
    clf.fit(X, y)
    n_kept = sum(len(iv) for iv in clf._transformer.intervals_)
    assert n_kept == max(1, int(clf.n_intervals_scored_ * 0.5))
    assert n_kept < n_full
    # the pruned transform reproduces the kept intervals' columns of the full one
    ref = copy.deepcopy(full._transformer)
    old_cols = ref.restrict_intervals(clf._kept_intervals_)
    np.testing.assert_array_equal(
        clf._transformer.transform(X), full._transformer.transform(X)[:, old_cols]
    )
    assert clf._keep_cols_.shape[0] == clf._transformer.n_features_
    np.testing.assert_allclose(clf.predict_proba(X).sum(axis=1), 1.0)

    # oversampling doubles the random and dilated intervals; whole series stays 1
    two = FIREFisher(interval_multiplier=2, interval_selection_percentage=50, **kw)
    t2 = copy.deepcopy(two)
    t2.interval_selection_percentage = None
    t2.feature_selection_percentage = 100
    t2.fit(X, y)
    for a, b in zip(full._transformer.intervals_, t2._transformer.intervals_):
        assert len(b) - 1 == 2 * (len(a) - 1)
    two.fit(X, y)
    assert sum(len(iv) for iv in two._transformer.intervals_) <= n_full

    c = get_classifier_by_name(
        "fire-fisher-60-w-d-eta2rank-ix2-ip50-r-base+hlocal+periodogram"
    )
    assert c.interval_multiplier == 2 and c.interval_selection_percentage == 50
    assert c.selection_score == "eta2rank" and c.dilated_intervals


def test_rotation_subspace_forest_head():
    import pytest

    from tsml_eval._wip.classification._fire_fisher import FIREFisher
    from tsml_eval._wip.classification._rotation_subspace_forest import (
        RotationSubspaceForest,
    )
    from tsml_eval.experiments import get_classifier_by_name

    rng = np.random.RandomState(0)
    X = rng.randn(120, 400)
    y = np.repeat(["a", "b", "c"], 40)
    X[y == "b", :20] += 1.5
    X[y == "c", 20:40] -= 1.5
    X[:, 7] = 2.0  # a constant column
    f = RotationSubspaceForest(n_estimators=20, n_features_per_tree=64, random_state=0)
    f.fit(X[::2], y[::2])
    p = f.predict_proba(X[1::2])
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    assert np.mean(f.predict(X[1::2]) == y[1::2]) > 0.6
    groups, _ = f.estimators_[0]
    assert sum(len(g) for g, _, _ in groups) == 64
    assert all(3 <= len(g) <= 10 for g, _, _ in groups[:-1])
    # deterministic for a seed
    f2 = RotationSubspaceForest(n_estimators=20, n_features_per_tree=64, random_state=0)
    np.testing.assert_allclose(f2.fit(X[::2], y[::2]).predict_proba(X[1::2]), p)

    Xs, ys = make_example_3d_numpy(n_cases=30, n_timepoints=60, random_state=0)
    clf = FIREFisher(
        heads=("extratrees", "pridge", "rotf"),
        selection_score="eta2rank",
        feature_selection_percentage=60,
        representations=("base", "hlocal"),
        max_interval_depth=2,
        n_estimators=10,
        random_state=0,
    ).fit(Xs, ys)
    assert set(clf._heads_) == {"extratrees", "pridge", "rotf"}
    np.testing.assert_allclose(clf.predict_proba(Xs).sum(axis=1), 1.0)
    with pytest.raises(ValueError, match="rotf"):
        FIREFisher(
            heads=("extratrees", "pridge", "rotf"),
            head_weighting="cawpe",
            representations=("base",),
            max_interval_depth=2,
            n_estimators=5,
            random_state=0,
        ).fit(Xs, ys)

    c = get_classifier_by_name(
        "fire-fisher-60-w-d-eta2rank-pr-rot-r-base+hlocal+periodogram"
    )
    assert c.heads == ("extratrees", "pridge", "rotf")
    c = get_classifier_by_name("fire-fisher-60-w-d-eta2rank-rot-r-base+hlocal+periodogram")
    assert c.heads == ("extratrees", "ridge", "rotf")


def test_tempered_ridge_head():
    from sklearn.datasets import make_classification
    from sklearn.linear_model import RidgeClassifierCV

    from tsml_eval._wip.classification._fire_fisher import FIREFisher
    from tsml_eval._wip.classification._tempered_ridge import (
        TemperedRidgeClassifierCV,
    )
    from tsml_eval.experiments import get_classifier_by_name

    for k in (2, 4):
        X, y = make_classification(
            n_samples=80, n_features=300, n_informative=10, n_classes=k, random_state=0
        )
        X = (X - X.mean(0)) / X.std(0)
        t = TemperedRidgeClassifierCV().fit(X, y)
        r = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)).fit(X, y)
        assert t.ridge_.alpha_ == r.alpha_
        np.testing.assert_array_equal(t.predict(X), r.predict(X))
        p = t.predict_proba(X)
        np.testing.assert_allclose(p.sum(axis=1), 1.0)
        np.testing.assert_array_equal(t.classes_[p.argmax(1)], r.predict(X))
        assert t.temperature_ > 0
        # the fitted temperature is no worse than the plain softmax (c = 1) on
        # the leave-one-out decisions
        from tsml_eval._wip.classification._tempered_ridge import (
            _as_scores,
            _softmax,
        )

        loo = RidgeClassifierCV(
            alphas=[r.alpha_], scoring="neg_mean_squared_error", store_cv_results=True
        ).fit(X, y)
        s1 = _softmax(_as_scores(loo.cv_results_[:, :, 0]))
        plain = -np.mean(np.log(s1[np.arange(len(y)), np.searchsorted(t.classes_, y)]))
        assert t.loo_log_loss_ <= plain + 1e-9

    Xs, ys = make_example_3d_numpy(n_cases=30, n_timepoints=60, random_state=0)
    clf = FIREFisher(
        heads=("extratrees", "tridge"),
        selection_score="eta2rank",
        feature_selection_percentage=60,
        representations=("base", "hlocal"),
        max_interval_depth=2,
        n_estimators=10,
        random_state=0,
    ).fit(Xs, ys)
    np.testing.assert_allclose(clf.predict_proba(Xs).sum(axis=1), 1.0)
    c = get_classifier_by_name("fire-fisher-60-w-d-eta2rank-tr-r-base+hlocal+periodogram")
    assert c.heads == ("extratrees", "tridge") and c.selection_score == "eta2rank"


def test_fire_covariance():
    from tsml_eval.experiments import get_classifier_by_name

    for c in (1, 3, 12):
        X, y = make_example_3d_numpy(
            n_cases=30, n_channels=c, n_timepoints=60, random_state=0
        )
        clf = get_classifier_by_name("fire-cov-4", random_state=0).fit(X, y)
        iv = clf._module.intervals_
        m = 53 if c == 1 else 60  # univariate: 8 delays shorten the series by 7
        assert iv[0][:2] == (0, m)
        k = len(iv[0][2])
        floor = 5 * k
        assert all(b - a >= floor for a, b, _ in iv)
        n_seg = sum(p for p in range(2, 6) if m // p >= floor)
        assert len(iv) == 1 + n_seg + 4
        assert clf.n_features_ == len(iv) * k * (k + 1) // 2
        p = clf.predict_proba(X)
        np.testing.assert_allclose(p.sum(axis=1), 1.0)
        p2 = get_classifier_by_name("fire-cov-4", random_state=0).fit(X, y)
        np.testing.assert_allclose(p2.predict_proba(X), p)


def test_fire_covariance_rotation():
    from tsml_eval.experiments import get_classifier_by_name

    X, y = make_example_3d_numpy(n_cases=30, n_channels=3, n_timepoints=60, random_state=0)
    clf = get_classifier_by_name("fire-cov-rot", random_state=0, n_estimators=10)
    assert clf.rotation
    clf.fit(X, y)
    assert len(clf._heads) == 3
    np.testing.assert_allclose(clf.predict_proba(X).sum(axis=1), 1.0)


def test_fire_covariance_all_channels():
    from tsml_eval.experiments import get_classifier_by_name

    X, y = make_example_3d_numpy(
        n_cases=30, n_channels=12, n_timepoints=200, random_state=0
    )
    clf = get_classifier_by_name("fire-cov-all-4", random_state=0).fit(X, y)
    iv = clf._module.intervals_
    assert all(len(ch) == 12 for _, _, ch in iv)
    assert all(b - a >= 60 for a, b, _ in iv)
    assert len(iv) == 1 + 2 + 3 + 4  # whole, halves, thirds, random (quarters < 60)
    assert clf.n_features_ == len(iv) * 78
    np.testing.assert_allclose(clf.predict_proba(X).sum(axis=1), 1.0)


def test_fire_covariance_points_per_dim():
    from tsml_eval.experiments import get_classifier_by_name

    X, y = make_example_3d_numpy(
        n_cases=30, n_channels=12, n_timepoints=300, random_state=0
    )
    clf = get_classifier_by_name("fire-cov-all-pp10-4", random_state=0)
    assert clf.points_per_dim == 10 and clf.max_channels is None
    clf.fit(X, y)
    assert all(b - a >= 120 for a, b, _ in clf._module.intervals_)


def test_fixed_covariance_intervals():
    from tsml_eval._wip.classification._fire_covariance import (
        fixed_covariance_intervals,
    )

    iv = fixed_covariance_intervals(400, 32)
    assert len(iv) == 10 and iv[0] == (0, 400)
    assert (50, 150) in iv and (250, 350) in iv  # shifted quarters
    assert fixed_covariance_intervals(51, 32) == [(0, 51)]
    assert len(fixed_covariance_intervals(100, 32)) == 3  # whole and halves


def test_fire_covariance_block():
    from tsml_eval.experiments import get_classifier_by_name

    name = "fire-fisher-60-w-d-eta2rank-cov-r-base+hlocal"
    X, y = make_example_3d_numpy(n_cases=30, n_channels=3, n_timepoints=128, random_state=0)
    clf = get_classifier_by_name(name, random_state=0, n_estimators=10)
    assert clf.covariance_block
    clf.fit(X, y)
    block = clf._transformer.block
    assert block.n_features_ == 10 * 3  # 10 intervals, 3 channel pairs
    assert len(clf._transformer.column_meta_) == clf._transformer.n_base_features_ + 30
    p = clf.predict_proba(X)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    p2 = get_classifier_by_name(name, random_state=0, n_estimators=10).fit(X, y)
    np.testing.assert_allclose(p2.predict_proba(X), p)
    # univariate: no block, identical to FIRE without it
    Xu, yu = make_example_3d_numpy(n_cases=30, n_timepoints=64, random_state=0)
    a = get_classifier_by_name(name, random_state=0, n_estimators=10).fit(Xu, yu)
    b = get_classifier_by_name(
        "fire-fisher-60-w-d-eta2rank-r-base+hlocal", random_state=0, n_estimators=10
    ).fit(Xu, yu)
    np.testing.assert_allclose(a.predict_proba(Xu), b.predict_proba(Xu))


def test_fire_plus_covariance_matches_members():
    from tsml_eval.experiments import get_classifier_by_name

    X, y = make_example_3d_numpy(n_cases=30, n_channels=3, n_timepoints=64, random_state=0)
    ens = get_classifier_by_name("fire-ens-cov-all-w3", random_state=0)
    assert ens.weights == (3.0, 1.0)
    ens.fit(X, y)
    f = get_classifier_by_name(
        "fire-fisher-60-w-d-eta2rank-r-base+hlocal+periodogram", random_state=0
    ).fit(X, y)
    c = get_classifier_by_name("fire-cov-all", random_state=0).fit(X, y)
    np.testing.assert_allclose(
        ens.predict_proba(X), (3 * f.predict_proba(X) + c.predict_proba(X)) / 4
    )
