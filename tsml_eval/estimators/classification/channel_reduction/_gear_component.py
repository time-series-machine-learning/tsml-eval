"""One HC2 component fitted after GEAR channel and series-length reduction."""

__all__ = ["GEARComponentClassifier", "make_gear_reducer"]

import time

import numpy as np
from aeon.classification import BaseClassifier
from sklearn.utils import check_random_state

from tsml_eval.estimators.classification.channel_reduction._guarded_multiaxis import (
    GuardedMultiAxisReducer,
)

try:
    from aeon.base import CheckpointableMixin

    _CHECKPOINTING = True
except ImportError:  # released aeon 1.6.0 (Hali): no checkpointing, same fit

    class CheckpointableMixin:
        """Stand-in when aeon has no checkpointing."""

    _CHECKPOINTING = False

# GEAR's proxy for each component, keyed by the tsml-eval name of the component.
_COMPONENT_PROXIES = {"arsenal": "arsenal", "drcif-500": "drcif", "stc-aeon": "stc"}
_TRANSFORMS = (None, "bandpower")


def make_gear_reducer(proxy_component, random_state=None, n_jobs=1):
    """GEAR with the settings of the Neurocomputing channel selection paper.

    Detach-ROCKET keeps a quarter of the channels, then a guarded search over
    downsampled and sliced series (slices only for series of at least 1000 points)
    keeps a shorter series only if a light proxy for the component loses at most
    one point of balanced accuracy on a held-out third of the training data. If
    channel selection alone loses more than that, the full data is kept.
    """
    return GuardedMultiAxisReducer(
        channel_selector="detachrocket",
        proxy_component=proxy_component,
        strategy="time",
        reference="channel",
        raw_fallback=True,
        separate_proxy_selection=True,
        evaluate_combinations=False,
        refit_channel_selector=True,
        min_slice_timepoints=1000,
        max_score_loss=0.01,
        aggressive_fraction=0.25,
        aggressive_margin=0.0,
        random_state=random_state,
        n_jobs=n_jobs,
    )


class GEARComponentClassifier(CheckpointableMixin, BaseClassifier):
    """GEAR reduction followed by one HC2 component, with its native train estimate.

    The training data are reduced once by GEAR (Guarded Estimator-Aware
    Reduction), guided by a proxy for the component, and the component is fitted
    to the reduced data. ``fit_predict_proba`` returns the component's own train
    estimate (out-of-bag for Arsenal, DrCIF and STC), so the train files needed to
    build HC2 from its components cost one fit rather than ten. Test cases are
    reduced with the fitted reducer. Nothing is stored on disk except checkpoints:
    the reduction happens inside the fit.

    With ``transform="bandpower"``, each channel is first replaced by its five band
    power series (aeon-neuro ``BandPowerSeries``: delta, theta, alpha, beta and
    gamma, 1 s Hann window every 0.1 s, log power), and GEAR selects among those.

    The train estimate is computed after GEAR has seen all the training data, so it
    is slightly optimistic, as in the paper.

    Checkpointing needs an aeon with ``CheckpointableMixin``; with released aeon
    1.6.0 the classifier fits the same way without it. Checkpointing follows aeon: the component is a checkpoint child, so each of its
    safe boundaries saves this classifier, fitted reducer included. On resume the
    reducer re-applies the saved reduction, and the component checks that the
    reduced data match those it was fitted on.

    Parameters
    ----------
    component : {"Arsenal", "DrCIF-500", "STC-aeon"}, default="Arsenal"
        The HC2 component, built by tsml-eval's ``get_classifier_by_name`` with
        the bake-off settings.
    transform : {None, "bandpower"}, default=None
        Transform applied before GEAR.
    sfreq : float or None, default=None
        Sampling frequency in Hz, required for ``transform="bandpower"``.
    random_state : int or None, default=None
        Seed for GEAR and the component.
    n_jobs : int, default=1
        Threads for GEAR and the component.
    checkpoint_path : str or None, default=None
        Checkpoint file.
    checkpoint_interval : float or None, default=None
        Minimum minutes between periodic checkpoints.
    """

    _tags = {
        "X_inner_type": "numpy3D",
        "capability:multivariate": True,
        "capability:train_estimate": True,
        "capability:checkpointing": _CHECKPOINTING,
        "capability:multithreading": True,
        "python_dependencies": "aeon_neuro",
    }

    def __init__(
        self,
        component="Arsenal",
        transform=None,
        sfreq=None,
        random_state=None,
        n_jobs=1,
        checkpoint_path=None,
        checkpoint_interval=None,
    ):
        self.component = component
        self.transform = transform
        self.sfreq = sfreq
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.checkpoint_path = checkpoint_path
        self.checkpoint_interval = checkpoint_interval
        super().__init__()

    def _component_key(self):
        key = str(self.component).casefold()
        if key not in _COMPONENT_PROXIES:
            raise ValueError(
                f"component must be one of Arsenal, DrCIF-500 or STC-aeon, got "
                f"{self.component}"
            )
        return key

    def _pre_transform(self, X):
        if self.transform is None:
            return X
        if self.transform != "bandpower":
            raise ValueError(f"transform must be one of {_TRANSFORMS}")
        if self.sfreq is None:
            raise ValueError("transform='bandpower' needs sfreq")
        if not hasattr(self, "pre_transformer_"):
            from aeon_neuro.transformations.collection.channel_creation import (
                BandPowerSeries,
            )

            self.pre_transformer_ = BandPowerSeries(sfreq=float(self.sfreq)).fit(X)
        return self.pre_transformer_.transform(X)

    def _reduce_train(self, X, y):
        """Fit the pre-transform and GEAR, and build the component."""
        from tsml_eval.experiments._get_classifier import get_classifier_by_name

        key = self._component_key()
        self.train_input_shape_ = tuple(int(v) for v in X.shape)
        start = time.perf_counter_ns()
        Xp = self._pre_transform(X)
        self.reducer_ = make_gear_reducer(
            _COMPONENT_PROXIES[key], random_state=self.random_state, n_jobs=self.n_jobs
        )
        Xt, yt = self.reducer_.fit_resample(Xp, y)
        # the same layout as _reduce_test gives on resume: aeon's checkpoint
        # check hashes the array, layout included
        Xt = np.ascontiguousarray(Xt)
        if len(yt) != len(y) or not np.array_equal(yt, y):
            raise RuntimeError("GEAR must keep every training case, in order.")
        self.transform_fit_time_millis_ = (time.perf_counter_ns() - start) / 1e6
        self.train_output_shape_ = tuple(int(v) for v in Xt.shape)

        self.component_ = get_classifier_by_name(
            self.component, random_state=self.random_state, n_jobs=self.n_jobs
        )
        self._attach_component()
        # the reducer is fitted and the component built: a checkpoint can now
        # restore everything needed to continue
        self._checkpoint_ready = True
        return Xt

    def _attach_component(self):
        self.component_.set_params(n_jobs=self.n_jobs)
        if _CHECKPOINTING and self.component_.get_tag(
            "capability:checkpointing", False, False
        ):
            # the component's boundaries save this classifier, which holds the
            # component and the fitted reducer. It also gets the path and interval,
            # since Arsenal only fits in checkpointable batches when it has both;
            # a child never writes to the path itself, it defers to the parent
            self.component_.set_params(
                checkpoint_path=self.checkpoint_path,
                checkpoint_interval=self.checkpoint_interval,
            )
            self.component_._set_checkpoint_parent(self)

    def _reduce_test(self, X):
        return np.ascontiguousarray(self.reducer_.transform(self._pre_transform(X)))

    def _fit_component(self, Xt, y, train_estimate):
        """Fit the component as its public fit or fit_predict_proba would.

        The public methods begin with ``reset``, which removes the checkpoint
        parent link, so the steps are run here with the link restored after it.
        """
        start = time.perf_counter_ns()
        Xc, yc = self.component_._fit_setup(Xt, y)
        self._attach_component()
        if train_estimate:
            out = self.component_._fit_predict_proba(Xc, yc)
        else:
            out = self.component_._fit(Xc, yc)
        if hasattr(self.component_, "_fit_complete"):
            self.component_._fit_complete()
        else:  # aeon without checkpointing ends fit this way
            self.component_.is_fitted = True
        self.component_fit_time_millis_ = (time.perf_counter_ns() - start) / 1e6
        return out

    def _fit(self, X, y):
        self._fit_component(self._reduce_train(X, y), y, train_estimate=False)
        return self

    def _fit_predict_proba(self, X, y, **kwargs):
        return self._fit_component(self._reduce_train(X, y), y, train_estimate=True)

    def _resume_component(self, X, method):
        self._attach_component()
        Xt = self._reduce_test(X)
        if getattr(self.component_, "_checkpoint_ready", False):
            return getattr(self.component_, f"resume_{method}")(Xt, self._resume_y)
        # saved before the component reached its first boundary: start it again
        return getattr(self.component_, method)(Xt, self._resume_y)

    def _resume_fit(self, X, y):
        self._resume_y = y
        self._resume_component(X, "fit")
        del self._resume_y
        return self

    def _resume_fit_predict_proba(self, X, y):
        self._resume_y = y
        probabilities = self._resume_component(X, "fit_predict_proba")
        del self._resume_y
        return probabilities

    def _predict_proba(self, X):
        self.test_input_shape_ = tuple(int(v) for v in X.shape)
        return self.component_.predict_proba(self._reduce_test(X))

    def _predict(self, X):
        probabilities = self._predict_proba(X)
        rng = check_random_state(self.random_state)
        return np.asarray(
            [
                self.classes_[rng.choice(np.flatnonzero(row == row.max()))]
                for row in probabilities
            ]
        )

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        return {"component": "Arsenal", "random_state": 0}
