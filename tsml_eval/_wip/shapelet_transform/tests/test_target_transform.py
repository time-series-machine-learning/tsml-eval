"""The Yeo-Johnson target wrapper for regressors other than STRIDER."""

import numpy as np
import pytest
from scipy.stats import spearmanr
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge

from tsml_eval._wip.shapelet_transform._strider_regressor import (
    STRIDERRegressor,
    _YeoJohnson,
)
from tsml_eval._wip.shapelet_transform._target_transform import (
    YeoJohnsonTargetRegressor,
)
from tsml_eval.experiments import run_regression_experiment
from tsml_eval.experiments._get_regressor import get_regressor_by_name

# The comparators for the TSER study, with settings that make a test quick.
COMPARATORS = {
    "MultiRocketHydra": {"n_kernels": 2},
    "RDST": {"max_shapelets": 100},
    "QUANT": {},
    "RotF": {"n_estimators": 3},
    "DrCIF": {"n_estimators": 10},
}


def _data(n, seed, channels=2):
    """Cases whose level gives a target with a long upper tail."""
    rng = np.random.default_rng(seed)
    level = rng.normal(size=n)
    X = rng.normal(scale=0.3, size=(n, channels, 40)) + level[:, None, None]
    return X, np.exp(2 * level)


def test_matches_scikit_learn():
    """Within the training range, the same as scikit-learn's own target wrapper."""
    X, y = _data(80, 0, channels=1)
    test, _ = _data(40, 1, channels=1)
    model = YeoJohnsonTargetRegressor(Ridge()).fit(X, y)
    target = _YeoJohnson().fit(y)
    other = TransformedTargetRegressor(
        Ridge(),
        func=target.transform,
        inverse_func=target.inverse,
        check_inverse=False,
    ).fit(X[:, 0], y)
    expected = np.clip(other.predict(test[:, 0]), y.min(), y.max())
    np.testing.assert_allclose(model.predict(test), expected)
    # No prediction leaves the range, however extreme the case.
    for scale in (1e3, -1e3):
        limited = model.predict(scale * test)
        assert np.isfinite(limited).all()
        assert y.min() <= limited.min() and limited.max() <= y.max()


@pytest.mark.parametrize("name", COMPARATORS)
def test_comparators(name):
    """Each comparator is built by name, keeps its settings, and learns."""
    options = COMPARATORS[name]
    model = get_regressor_by_name(name + "-YeoJohnson", random_state=3, **options)
    plain = get_regressor_by_name(name, random_state=3, **options)
    assert isinstance(model, YeoJohnsonTargetRegressor)
    assert type(model.regressor) is type(plain)
    assert str(model.regressor.get_params()) == str(plain.get_params())
    X, y = _data(60, 0)
    test, actual = _data(30, 1)
    prediction = model.fit(X, y).predict(test)
    assert spearmanr(prediction, actual)[0] > 0.8
    # The same as fitting the regressor to the transformed target by hand.
    target = _YeoJohnson().fit(y)
    hand = model._aeon_regressor().fit(X, target.transform(y)).predict(test)
    low, high = target.transform(np.array([y.min(), y.max()]))
    hand = target.inverse(np.clip(hand, low, high))
    np.testing.assert_allclose(prediction, hand, rtol=1e-6)


def test_strider_keeps_its_own_arm():
    """STRIDER transforms the target itself."""
    model = get_regressor_by_name("STRIDER-YeoJohnson", random_state=3)
    assert isinstance(model, STRIDERRegressor)
    with pytest.raises(ValueError, match="UNKNOWN"):
        get_regressor_by_name("nothing-YeoJohnson")


def test_constant_target_and_capabilities():
    """A constant target is not transformed; capabilities are the regressor's."""
    X, _ = _data(20, 0)
    model = YeoJohnsonTargetRegressor(Ridge()).fit(X, np.full(20, 4.0))
    np.testing.assert_allclose(model.predict(X), 4)
    inner = get_regressor_by_name("DrCIF")
    model = YeoJohnsonTargetRegressor(inner)
    for name in ("multivariate", "unequal_length", "missing_values"):
        tag = "capability:" + name
        assert model.get_tag(tag) == inner.get_tag(tag)


@pytest.mark.parametrize("name", ["QUANT", "RotF"])
def test_experiment_code(tmp_path, name):
    """The standard runner takes it, with the channels handled as without it."""
    X, y = _data(30, 0)
    options = COMPARATORS[name]
    model = get_regressor_by_name(name + "-YeoJohnson", random_state=0, **options)
    run_regression_experiment(
        X, y, X[:5], y[:5], model, str(tmp_path), regressor_name=name + "-YeoJohnson"
    )
    files = list(tmp_path.rglob("*.csv"))
    assert len(files) == 1 and name + "-YeoJohnson" in str(files[0])
    assert model.metadata_["n_channels"] == 2
