"""Synthetic checks for STRIDERRegressor and the two regression protocols."""

from functools import partial

import numpy as np
import pytest
from scipy.stats import skew, spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from tsml_eval._wip.shapelet_transform import (
    _class_floor,
    _ridge_regressor,
    regression,
)
from tsml_eval._wip.shapelet_transform._ridge_regressor import BlockRidge
from tsml_eval._wip.shapelet_transform._rotation_forest_regressor import (
    SimpleRotationForestRegressor,
)
from tsml_eval._wip.shapelet_transform._shapelet_quality import (
    MIN_SIDE,
    QUALITY_MEASURES,
    TARGET_MEASURES,
    _shapelet_quality,
    _target_quality,
    scoring_target,
)
from tsml_eval._wip.shapelet_transform._strider_regressor import (
    ARMS,
    TARGET_ARMS,
    STRIDERRegressor,
    _YeoJohnson,
)
from tsml_eval.evaluation.storage import load_regressor_results
from tsml_eval.experiments import run_regression_experiment
from tsml_eval.experiments._get_regressor import get_regressor_by_name


def _score(values, y, measure):
    target = scoring_target(y, measure)
    return _target_quality(np.asarray(values, float), target, TARGET_MEASURES[measure])


def _split(values, y):
    """Share of the variance removed by the best legal threshold, by definition."""
    total, best = ((y - y.mean()) ** 2).sum(), 0.0
    for cut in np.unique(values)[:-1]:
        low, high = y[values <= cut], y[values > cut]
        if min(len(low), len(high)) >= MIN_SIDE:
            left = sum(((part - part.mean()) ** 2).sum() for part in (low, high))
            best = max(best, 1 - left / total)
    return best


def test_squared_correlation_is_binary_f_for_two_classes():
    """With a 0/1 target the two differ by an increasing function, F of r squared."""
    rng = np.random.default_rng(3)
    y = np.arange(30) % 3
    own = (y == 1).astype(float)
    counts, klog = np.bincount(y), np.zeros(31)
    for shift in (0.0, 0.5, 2.0):
        values = rng.normal(size=30) + shift * own
        f = _shapelet_quality(values, y, 1, counts, klog, QUALITY_MEASURES["binary_f"])
        r2 = _score(values, own, "squared_correlation")
        np.testing.assert_allclose(f, 28 * r2 / (1 - r2))


def test_measures_match_their_definitions():
    """Tied values included, as PPV has many."""
    rng = np.random.default_rng(4)
    for digits in (0, 1, 8):
        y = rng.normal(size=40).round(1)
        values = (y + rng.normal(size=40)).round(digits)
        r2 = np.corrcoef(values, y)[0, 1] ** 2
        rho = spearmanr(values, y).statistic
        np.testing.assert_allclose(_score(values, y, "squared_correlation"), r2)
        np.testing.assert_allclose(_score(values, y, "spearman"), rho**2)
        np.testing.assert_allclose(
            _score(values, y, "variance_split"), _split(values, y)
        )
    for measure in TARGET_MEASURES:
        assert _score(np.ones(40), y, measure) == 0
        assert _score(values, np.ones(40), measure) == 0


def test_variance_split_does_not_isolate_an_outlier():
    """A shapelet matches its own case best, whatever the case's target."""
    y, values = np.zeros(40), np.zeros(40)
    y[7], values[7] = 100, 1
    assert _score(values, y, "variance_split") == 0


def _data(n=40, channels=4, seed=8):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, channels, 35))
    return X, X[:, 0, :7].mean(axis=1) - X[:, 1, -5:].mean(axis=1)


@pytest.mark.parametrize("channels", [1, 4])
@pytest.mark.parametrize("arm", ARMS)
def test_kept_scores_follow_the_measure(arm, channels):
    """Each kept shapelet has the better score of its MAX and PPV columns."""
    X, y = _data(channels=max(channels, 2))
    X = X[:, :channels]
    model = STRIDERRegressor(
        ARMS[arm], draws=600, max_shapelets=50, trees=2, lengths=None
    ).fit(X, y)
    transform = model.transform_
    features = transform.transform(X).astype(float)
    kept = np.array([s[0] for s in transform.shapelets])
    k = len(kept)
    assert 0 < k <= 50 and features.shape == (len(X), 2 * k)
    assert np.all(np.diff(kept) <= 0)
    sizes = {len(c) for c in transform.shapelet_channels_}
    assert sizes == ({1} if channels == 1 else {1, 2, 3})
    if ARMS[arm] != "random":
        scores = np.array([_score(column, y, ARMS[arm]) for column in features.T])
        # Float32 features can merge values that differ in float64.
        np.testing.assert_allclose(kept, scores.reshape(2, k).max(axis=0), atol=1e-5)


def test_random_order_uses_the_same_candidates():
    """Only the choice changes: random order keeps weaker candidates."""
    X, y = _data()
    best, random = (
        STRIDERRegressor(q, draws=600, max_shapelets=50, trees=1).fit(X, y).transform_
        for q in ("squared_correlation", "random")
    )
    assert best.proposal_sha256_ == random.proposal_sha256_
    means = [
        np.mean([_score(c, y, "squared_correlation") for c in t.transform(X).T])
        for t in (best, random)
    ]
    assert means[0] > 2 * means[1]


def test_scores_use_a_sample_of_the_cases(monkeypatch):
    """Above the limit, candidates are scored on that many cases and all are used."""
    X, y = _data(n=70)
    transform = _strider_transform(score_cases=30)
    features = transform.fit_transform(X, y).astype(float)
    rows = transform._rows
    assert len(rows) == 30 and transform.pool_stats_["score_cases"] == 30
    assert features.shape[0] == 70 and features.dtype == np.float64
    scores = [_score(c[rows], y[rows], "squared_correlation") for c in features.T]
    k = len(transform.shapelets)
    np.testing.assert_allclose(
        [s[0] for s in transform.shapelets],
        np.reshape(scores, (2, k)).max(axis=0),
        atol=1e-5,
    )
    assert not hasattr(transform, "_target")


def _strider_transform(**kwargs):
    from tsml_eval._wip.shapelet_transform._strider_regressor import (
        _RegressionTransform,
    )

    return _RegressionTransform(n_shapelet_samples=300, max_shapelets=40, **kwargs)


def test_class_scoring_needs_no_target():
    """The classifier's storage is unchanged by the hook."""
    bank = _class_floor.ClassFloorTransform()._reserve(_class_floor.BASE, 10, 0)
    assert bank.target is None and bank.measure == "binary_f"


def _bumps(n, seed):
    """A bump at a random place, whose height is the target."""
    rng = np.random.default_rng(seed)
    X, y = rng.normal(scale=0.3, size=(n, 2, 60)), rng.uniform(1, 5, n)
    shape = np.sin(np.linspace(0, np.pi, 15))
    for case, start in enumerate(rng.integers(0, 45, n)):
        X[case, 1, start : start + 15] += y[case] * shape
    return X, y


def test_predictions():
    """The vote learns, follows the target's sign and scale, and repeats."""
    X, y = _bumps(80, 1)
    test, actual = _bumps(40, 2)
    model = STRIDERRegressor(draws=800, trees=20).fit(X, y)
    prediction = model.predict(test)
    assert np.corrcoef(prediction, actual)[0, 1] > 0.95
    np.testing.assert_array_equal(model.fit(X, y).predict(test), prediction)
    np.testing.assert_allclose(model.fit(X, -y).predict(test), -prediction, atol=1e-6)
    # Shapelets that cut the cases alike tie, and rounding decides between them, so
    # only a change of units without rounding gives the same shapelets.
    scaled = model.fit(X, 64 * y).predict(test)
    np.testing.assert_allclose(scaled, 64 * prediction, rtol=1e-6)
    # Squared correlation has no such ties.
    model = STRIDERRegressor("squared_correlation", draws=800, trees=20)
    prediction = model.fit(X, y).predict(test)
    scaled = model.fit(X, 1000 + 50 * y).predict(test)
    np.testing.assert_allclose(scaled, 1000 + 50 * prediction, rtol=1e-6)


def test_constant_target_and_series():
    """With nothing to learn, predict the training mean."""
    X, y = _data()
    test = X[:3]
    model = STRIDERRegressor(draws=100, trees=2)
    np.testing.assert_array_equal(model.fit(X, np.full(40, 0.1)).predict(test), 0.1)
    np.testing.assert_allclose(model.fit(np.ones_like(X), y).predict(test), y.mean())
    with pytest.raises(ValueError, match="quality"):
        STRIDERRegressor("binary_f").fit(X, y)
    with pytest.raises(ValueError, match="target_rule"):
        STRIDERRegressor(target_rule="log").fit(X, y)
    with pytest.raises(ValueError, match="NaN"):
        model.fit(X, np.where(y == y[0], np.nan, y))


@pytest.mark.parametrize("n", [60, 900])
def test_tree_matches_scikit_learn(n):
    """With every feature searched and no rotation, the leaves are the same.

    Compared on the training cases: in a small node two features can give the same
    partition, and then which one is kept is arbitrary.
    """
    rng = np.random.default_rng(5)
    X = rng.random((n, 4))
    y = 100 + np.sin(6 * X[:, 0]) + X[:, 1] * X[:, 2] + rng.normal(size=n)
    args = {"max_features": 1.0, "min_samples_leaf": 3}
    ours = SimpleRotationForestRegressor(1, group_size=1, random_state=0, **args)
    theirs = DecisionTreeRegressor(random_state=0, **args)
    low, high = X.min(axis=0), X.max(axis=0)
    scaled = (X - low) / (high - low)
    expected = theirs.fit(scaled, y).predict(scaled)
    assert len(np.unique(expected)) > n // 10
    np.testing.assert_allclose(ours.fit(X, y).predict(X), expected)


@pytest.mark.parametrize("n, p", [(90, 20), (90, 90), (40, 150)])
@pytest.mark.parametrize("noise", [0.01, 3])
def test_ridge_matches_scikit_learn(monkeypatch, n, p, noise):
    """The same penalty, leave-one-out error and predictions, from blocks of 16."""
    monkeypatch.setattr(_ridge_regressor, "BLOCK", 16)
    rng = np.random.default_rng(7)
    X = (rng.normal(size=(n, p)) * rng.uniform(1, 50, p) + 9).astype(np.float32)
    X[:, 3] = 0.1
    test = (X[::2] + rng.normal(size=(len(X[::2]), p))).astype(np.float32)
    test[:, 3] = 0.1
    y = 50 + X[:, 0] - X[:, 1] / 9 + noise * rng.normal(size=n)
    theirs = RidgeCV(alphas=np.logspace(-3, 3, 10))
    pipe = make_pipeline(StandardScaler(), theirs).fit(X.astype(float), y)
    ours = BlockRidge().fit(X, y)
    np.testing.assert_allclose(ours.alpha_, theirs.alpha_)
    np.testing.assert_allclose(ours.loo_error_, -theirs.best_score_, rtol=1e-5)
    np.testing.assert_allclose(ours.predict(test), pipe.predict(test.astype(float)))


def test_forest_fits_training_cases_and_float32():
    """Full trees reproduce distinct training targets."""
    rng = np.random.default_rng(6)
    X, y = rng.normal(size=(50, 10)), rng.normal(size=50)
    model = SimpleRotationForestRegressor(5, random_state=1).fit(X, y)
    np.testing.assert_allclose(model.predict(X), y)
    single = SimpleRotationForestRegressor(5, random_state=1)
    single.fit(X.astype(np.float32), y)
    np.testing.assert_allclose(single.predict(X.astype(np.float32)), y)


@pytest.mark.parametrize("arm", ARMS)
def test_registered(arm):
    """The experiment code builds each arm by its result name."""
    model = get_regressor_by_name(arm, random_state=3)
    assert isinstance(model, STRIDERRegressor)
    assert model.random_state == 3
    if arm != "STRIDER":
        # The settings the stored results were run with, whatever the defaults are.
        assert (model.quality, model.lengths) == (ARMS[arm], None)
        assert model.target_rule is None


@pytest.mark.parametrize(
    "arm, quality, lengths, rule",
    [
        ("STRIDER", "variance_split", "set", "clip"),
        ("STRIDERRegressor", "variance_split", "set", "clip"),
        ("STRIDER-LenSet-Split", "variance_split", "set", "clip"),
        ("STRIDER-LenSet", "squared_correlation", "set", "clip"),
        ("STRIDER-Split", "variance_split", None, "clip"),
        ("STRIDER-Clip", "squared_correlation", None, "clip"),
        ("STRIDER-YeoJohnson", "squared_correlation", None, "yeo-johnson"),
        ("STRIDER-NoClip", "squared_correlation", None, None),
    ],
)
def test_names_keep_their_settings(arm, quality, lengths, rule):
    """Written out in full, so that a new default cannot change a stored name."""
    model = get_regressor_by_name(arm, random_state=3)
    assert model.get_params() == {
        **STRIDERRegressor(random_state=3).get_params(),
        "quality": quality,
        "lengths": lengths,
        "target_rule": rule,
    }


@pytest.mark.parametrize("power", [-3, -0.4, 0, 1, 2, 3])
def test_yeo_johnson_inverse(power):
    """The inverse undoes scipy's transform on both sides of zero."""
    target = _YeoJohnson()
    target.centre_, target.scale_, target.power_ = 5.0, 2.0, power
    y = np.linspace(-20, 30, 101)
    np.testing.assert_allclose(target.inverse(target.transform(y)), y, atol=1e-6)


def test_yeo_johnson_fit():
    """Skew goes, a normal target stays, and units do not matter."""
    rng = np.random.default_rng(0)
    normal = rng.normal(size=500)
    assert abs(_YeoJohnson().fit(normal).power_ - 1) < 0.2
    y = np.exp(1.5 * normal)
    target = _YeoJohnson().fit(y)
    assert abs(skew(target.transform(y))) < 0.5 < 3 < skew(y)
    other = _YeoJohnson().fit(1e4 * y + 7)
    np.testing.assert_allclose(other.power_, target.power_, atol=1e-3)
    # Over half the values equal: the quartile range is zero.
    zeros = np.where(np.arange(500) % 5, 0.0, y)
    assert np.isfinite(_YeoJohnson().fit(zeros).transform(zeros)).all()


@pytest.mark.parametrize("rule", TARGET_ARMS.values())
def test_target_rules(rule):
    """Predictions stay in the training range and still learn a skewed target."""
    X, y = _bumps(80, 1)
    test, actual = _bumps(40, 2)
    y, actual = np.exp(2 * y), np.exp(2 * actual)
    model = STRIDERRegressor(draws=800, trees=20, target_rule=rule).fit(X, y)
    prediction = model.predict(50 * test)
    assert y.min() <= prediction.min() and prediction.max() <= y.max()
    assert spearmanr(model.predict(test), actual)[0] > 0.85
    # An extreme ridge prediction is limited before it is averaged.
    model.ridge_.predict = lambda features: np.full(len(features), 1e9)
    limited = model.predict(test)
    assert np.isfinite(limited).all() and limited.max() <= y.max()


def test_clip_changes_only_predictions_out_of_range():
    """Where the ridge stays in range, clipping changes nothing."""
    X, y = _bumps(80, 1)
    test, _ = _bumps(40, 2)
    raw = STRIDERRegressor(draws=400, trees=5, target_rule=None).fit(X, y)
    clip = STRIDERRegressor(draws=400, trees=5).fit(X, y)
    features = raw.transform_.transform(test)
    ridge, forest = raw.ridge_.predict(features), raw.forest_.predict(features)
    expected = (forest + np.clip(ridge, y.min(), y.max())) / 2
    np.testing.assert_allclose(raw.predict(test), (forest + ridge) / 2)
    np.testing.assert_allclose(clip.predict(test), expected)


def test_experiment_code_keeps_the_channels(tmp_path):
    """The standard runner must not join the channels into one series."""
    X, y = _data(channels=4)
    model = STRIDERRegressor(draws=100, trees=2)
    run_regression_experiment(X, y, X[:5], y[:5], model, str(tmp_path))
    assert model.metadata_["n_channels"] == 4
    assert model.transform_.n_channels_ == 12
    assert {len(c) for c in model.transform_.shapelet_channels_} == {1, 2, 3}


@pytest.mark.parametrize("length, points", [(14, 7), (20, 10), (22, 11), (90, 11)])
def test_short_series_use_fewer_points(length, points):
    """One length is halved below 22, and of the set only those that fit are used."""
    X, y = _data()
    X = np.concatenate([X, X, X], axis=2)[:, :, :length]
    model = STRIDERRegressor(draws=100, trees=2, lengths=None).fit(X, y)
    assert {s[1] for s in model.transform_.shapelets} == {points}
    model = STRIDERRegressor(draws=300, trees=2).fit(X, y)
    fit = {k for k in (5, 11, 23, 47) if k <= length}
    assert {s[1] for s in model.transform_.shapelets} == fit


def test_unequal_length():
    """Series of different lengths, as a list."""
    X, y = _data()
    X = [x[:, : 25 + i % 10] for i, x in enumerate(X)]
    prediction = STRIDERRegressor(draws=100, trees=2).fit(X, y).predict(X[:7])
    assert prediction.shape == (7,) and np.isfinite(prediction).all()


@pytest.mark.parametrize("difference", [False, True])
def test_forecasts_use_only_past_observations(difference):
    """Known training means check the window, origin and restoration of levels."""
    origins = 3
    series = np.arange(110, dtype=float) ** 2
    series[-origins:] = [3.0, 10.0, 12000.0]
    rows = regression.rolling_predictions(
        series, DummyRegressor(), difference, origins=origins
    )
    for j, origin in enumerate(range(len(series) - origins, len(series))):
        expected = series[100:origin].mean()
        if difference:
            expected = series[origin - 1] + np.diff(series[100:origin]).mean()
        np.testing.assert_allclose(rows[j], [origin, series[origin], expected])


def test_forecast_metrics():
    """Zero pairs contribute zero to percentage error."""
    rows = np.array([[110, 0, 0], [111, 1, 3]])
    assert regression.forecast_metrics(rows) == dict(mse=2, mae=1, smape=50)


def test_regression_output(tmp_path, monkeypatch):
    """Original TSER split retains the test targets in a readable result file."""
    rng = np.random.default_rng(7)
    dataset = "Synthetic"
    folder = tmp_path / dataset
    folder.mkdir()
    for split, n in (("TRAIN", 19), ("TEST", 5)):
        cases = rng.normal(size=(n, 24))
        targets = cases.mean(axis=1)
        with (folder / f"{dataset}_{split}.ts").open("w") as stream:
            stream.write(
                f"@problemName {dataset}\n@timestamps false\n@univariate true\n"
            )
            stream.write("@equalLength true\n@targetlabel true\n@data\n")
            for case, y in zip(cases, targets):
                stream.write(",".join(map(str, case)) + f":{y}\n")
    monkeypatch.setattr(
        regression, "STRIDERRegressor", partial(STRIDERRegressor, draws=40, trees=3)
    )
    task = ("TSER", dataset, 0)
    arm = "STRIDER-RankSplit"
    stats = regression.run_task(task, tmp_path, {}, tmp_path, arm)
    path = (
        tmp_path
        / "TSER"
        / arm
        / "Predictions"
        / dataset
        / "testResample0.csv"
    )
    result = load_regressor_results(str(path))
    np.testing.assert_allclose(result.target_labels, targets)
    assert stats["rmse"] == pytest.approx(np.sqrt(result.mean_squared_error))
    with pytest.raises(FileExistsError):
        regression.run_task(task, tmp_path, {}, tmp_path, arm)


def _curves(n=60, channels=2):
    rng = np.random.default_rng(8)
    y = rng.normal(size=n)
    X = rng.normal(size=(n, channels, 60))
    X[:, 0, 10:30] += y[:, None]
    return X, y


def test_forest_threads():
    """Threads change neither the trees nor the predictions."""
    rng = np.random.default_rng(2)
    X, y = rng.normal(size=(300, 12)).astype(np.float32), rng.normal(size=300)
    one, three = (
        SimpleRotationForestRegressor(7, random_state=0, n_jobs=j).fit(X, y)
        for j in (1, 3)
    )
    for a, b in zip(one.estimators_, three.estimators_):
        for left, right in zip(a, b):
            np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(one.predict(X), three.predict(X))


@pytest.mark.parametrize("name", ["STRIDER", "STRIDER-Clip"])
def test_threads_and_lengths(name):
    """The name sets the lengths, and threads change only the ridge's rounding."""
    X, y = _curves()
    out = []
    for jobs in (1, 3):
        reg = get_regressor_by_name(
            name, random_state=0, n_jobs=jobs, draws=300, trees=5
        )
        out.append(reg.fit(X[:40], y[:40]).predict(X[40:]))
        lengths = {s[1] for s in reg.transform_.shapelets}
        assert lengths == ({11} if name == "STRIDER-Clip" else {5, 11, 23, 47})
    np.testing.assert_allclose(*out, rtol=1e-4)


@pytest.mark.parametrize("jobs", [1, 3])
def test_out_of_bag(jobs):
    """Out-of-bag predictions leave the case out, and leave the forest unchanged."""
    rng = np.random.default_rng(2)
    X, y = rng.normal(size=(200, 6)).astype(np.float32), rng.normal(size=200)
    forest = SimpleRotationForestRegressor(60, random_state=0, n_jobs=jobs).fit(X, y)
    before = forest.predict(X)
    # Pure noise: fitted cases are reproduced, cases left out are not.
    noise = forest.out_of_bag(X, y)
    assert np.corrcoef(before, y)[0, 1] > 0.99 > 0.3 > np.corrcoef(noise, y)[0, 1]
    np.testing.assert_array_equal(forest.predict(X), before)
    one = SimpleRotationForestRegressor(60, random_state=0).fit(X, y)
    np.testing.assert_array_equal(one.out_of_bag(X, y), noise)
    y = X[:, 0] + 0.1 * y
    assert np.corrcoef(forest.fit(X, y).out_of_bag(X, y), y)[0, 1] > 0.9


def test_out_of_bag_does_not_use_its_own_target():
    """Changing one target changes no tree that predicts that case."""
    rng = np.random.default_rng(3)
    X, y = rng.normal(size=(60, 5)), rng.normal(size=60)
    changed = y.copy()
    changed[4] += 1000
    a, b = (
        SimpleRotationForestRegressor(30, random_state=1).fit(X, t).out_of_bag(X, t)
        for t in (y, changed)
    )
    np.testing.assert_array_equal(a[4], b[4])
    assert not np.allclose(np.delete(a, 4), np.delete(b, 4))


@pytest.mark.parametrize("p", [8, 90])
def test_ridge_leave_one_out(p):
    """They equal refits without the case, at the chosen penalty."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(30, p))
    y = 5 + X[:, 0] + rng.normal(size=30)
    ridge = BlockRidge().fit(X, y)
    # Standardised on all the cases, as in RidgeCV's own shortcut.
    Z = StandardScaler().fit_transform(X)
    expected = [
        Ridge(ridge.alpha_).fit(np.delete(Z, i, 0), np.delete(y, i)).predict(Z[[i]])[0]
        for i in range(30)
    ]
    np.testing.assert_allclose(ridge.loo_predictions_, expected)
    np.testing.assert_allclose(
        np.mean((y - ridge.loo_predictions_) ** 2), ridge.loo_error_
    )


@pytest.mark.parametrize("unequal", [False, True])
def test_heads_and_train_predictions(unequal):
    """The two heads average to the prediction, and stay in the training range."""
    X, y = _bumps(80, 1)
    test, _ = _bumps(40, 2)
    if unequal:
        X = [x[:, : 50 + i % 10] for i, x in enumerate(X)]
    model = STRIDERRegressor(draws=400, trees=30).fit(X, y)
    prediction = model.predict(test)
    np.testing.assert_array_equal(
        prediction, (model.heads_["forest"] + model.heads_["ridge"]) / 2
    )
    train = model.train_predictions(X, y)
    np.testing.assert_array_equal(model.predict(test), prediction)
    for part in (*model.heads_.values(), *train.values()):
        assert y.min() <= part.min() and part.max() <= y.max()
    for part in train.values():
        assert part.shape == (80,) and np.corrcoef(part, y)[0, 1] > 0.7
    constant = STRIDERRegressor(draws=100, trees=2).fit(X, np.ones(80))
    assert set(constant.train_predictions(X, np.ones(80))["ridge"]) == {1.0}
