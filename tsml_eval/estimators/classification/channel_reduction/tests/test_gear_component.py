"""Tests for GEARComponentClassifier."""

import numpy as np
import pytest

from tsml_eval.estimators.classification.channel_reduction import (
    GEARComponentClassifier,
)
from tsml_eval.estimators.classification.channel_reduction._gear_component import (
    _CHECKPOINTING,
)
from tsml_eval.experiments import get_classifier_by_name

pytest.importorskip("aeon_neuro")


def _make_data(n_cases=40, n_channels=8, n_timepoints=128, seed=0):
    """Two classes that differ in the power of channels 0 and 1 only."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_cases, n_channels, n_timepoints))
    y = np.array(["a", "b"] * (n_cases // 2))
    X[y == "b", :2] *= 3.0
    return X, y


def _arsenal_kwargs():
    return {"component": "Arsenal", "random_state": 0}


def _small_component_params(component):
    """Return settings that keep each component fast, with several checkpoints."""
    if component == "arsenal":
        return {"n_estimators": 4, "n_kernels": 100}
    if component == "drcif-500":
        return {"n_estimators": 6, "n_intervals": 2}
    from aeon.classification.sklearn import RotationForestClassifier

    return {
        "n_shapelet_samples": 60,
        "max_shapelets": 10,
        "batch_size": 20,
        "estimator": RotationForestClassifier(n_estimators=6),
    }


class _SmallArsenalGEAR(GEARComponentClassifier):
    """The wrapper with small components, to keep the tests fast."""

    def _reduce_train(self, X, y):
        Xt = super()._reduce_train(X, y)
        self.component_.set_params(**_small_component_params(self._component_key()))
        return Xt


class _Interrupted(Exception):
    pass


class _StopAfterTwo(_SmallArsenalGEAR):
    """Raises after its second checkpoint, as if the job had been killed."""

    saves = 0

    def save_checkpoint(self, filepath):
        super().save_checkpoint(filepath)
        type(self).saves += 1
        if type(self).saves == 2:
            raise _Interrupted


def test_native_train_estimate_and_reduction():
    """fit_predict_proba returns one row per case from the reduced component."""
    X, y = _make_data()
    clf = _SmallArsenalGEAR(**_arsenal_kwargs())
    probs = clf.fit_predict_proba(X, y)

    assert probs.shape == (40, 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    assert clf.train_output_shape_[1] < 8
    X_test, _ = _make_data(n_cases=10, seed=1)
    assert clf.predict_proba(X_test).shape == (10, 2)
    assert set(clf.predict(X_test)) <= {"a", "b"}


@pytest.mark.skipif(not _CHECKPOINTING, reason="aeon without checkpointing")
@pytest.mark.parametrize("component", ["Arsenal", "DrCIF-500", "STC-aeon"])
def test_resume_matches_uninterrupted(tmp_path, component):
    """A fit stopped after its second checkpoint resumes to the same estimates."""
    X, y = _make_data()
    X_test, _ = _make_data(n_cases=10, seed=1)
    kwargs = {"component": component, "random_state": 0}

    full = _SmallArsenalGEAR(**kwargs)
    expected_train = full.fit_predict_proba(X, y)
    expected_test = full.predict_proba(X_test)

    path = tmp_path / "ckpt.pkl"
    _StopAfterTwo.saves = 0
    stopped = _StopAfterTwo(
        **kwargs, checkpoint_path=str(path), checkpoint_interval=1e-9
    )
    with pytest.raises(_Interrupted):
        stopped.fit_predict_proba(X, y)

    resumed = _StopAfterTwo.load_checkpoint(path)
    _StopAfterTwo.saves = 10
    resumed.set_params(checkpoint_interval=None)
    train = resumed.resume_fit_predict_proba(X, y)

    np.testing.assert_allclose(train, expected_train)
    np.testing.assert_allclose(resumed.predict_proba(X_test), expected_test)


def test_bandpower_route():
    """With band power first, GEAR chooses among 5 * n_channels band series."""
    pytest.importorskip(
        "aeon_neuro.transformations.collection.channel_creation",
        reason="needs aeon-neuro with BandPowerSeries",
    )
    from aeon_neuro.transformations.collection import channel_creation

    if not hasattr(channel_creation, "BandPowerSeries"):
        pytest.skip("needs aeon-neuro with BandPowerSeries")
    X, y = _make_data(n_timepoints=256)
    clf = _SmallArsenalGEAR(transform="bandpower", sfreq=64, **_arsenal_kwargs())
    clf.fit(X, y)
    assert clf.train_input_shape_ == (40, 8, 256)
    assert len(clf.pre_transformer_.channel_names_) == 40
    assert clf.predict_proba(X).shape == (40, 2)


@pytest.mark.parametrize(
    "name, component, transform",
    [
        ("GEAR-Arsenal", "arsenal", None),
        ("GEAR-DrCIF-500", "drcif-500", None),
        ("bandpower-GEAR-STC-aeon", "stc-aeon", "bandpower"),
    ],
)
def test_names(name, component, transform):
    """tsml-eval names build the matching component and transform."""
    clf = get_classifier_by_name(name, random_state=1, sfreq=128)
    assert isinstance(clf, GEARComponentClassifier)
    assert (clf.component, clf.transform, clf.sfreq) == (component, transform, 128)


def test_bad_settings():
    """Unknown components and band power without sfreq raise."""
    X, y = _make_data()
    with pytest.raises(ValueError, match="component must be"):
        GEARComponentClassifier(component="TDE").fit(X, y)
    with pytest.raises(ValueError, match="needs sfreq"):
        GEARComponentClassifier(transform="bandpower").fit(X, y)
