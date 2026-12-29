"""LITETime with its networks spread over raw series, differences and Hilbert.

``LITETimeClassifier`` in aeon trains five networks on the raw series and averages
their class probabilities. ``LITEViewsClassifier`` trains ``n_per_view`` networks on
each view of the series and averages in the same way. ``LITEViewClassifier`` is one of
those networks, so any ensemble can also be put together from saved predictions.
"""

__all__ = ["LITEViewClassifier", "LITEViewsClassifier"]

import tempfile

import numpy as np
from aeon.classification.base import BaseClassifier
from scipy.signal import hilbert
from sklearn.utils import check_random_state

VIEWS = ("raw", "diff", "hilbert")


def _view(X, view):
    """Return one view of X, (n_cases, n_channels, n_timepoints), same shape.

    The conventions are STRIDER's: differences have a leading zero, and the Hilbert
    transform is negated.
    """
    if view == "raw":
        return X
    if view == "diff":
        return np.diff(X, axis=-1, prepend=X[..., :1])
    if view == "hilbert":
        return -np.imag(hilbert(X, axis=-1))
    raise ValueError(f"view must be one of {VIEWS}, got {view!r}")


def _seed(random_state, view, member):
    """Return a different seed for every network of an ensemble."""
    words = [random_state, VIEWS.index(view), member]
    return int(np.random.SeedSequence(words).generate_state(1)[0] >> 1)


class LITEViewClassifier(BaseClassifier):
    """One LITE network trained on one view of the series.

    Differences are multiplied by a constant for each channel, so that their standard
    deviation over the training set equals that of the raw series. On smooth series they
    are otherwise so small that the constant in batch normalisation shrinks them.

    Parameters
    ----------
    view : {"raw", "diff", "hilbert"}, default="raw"
        The version of the series the network sees.
    member : int, default=1
        Which network this is for the view. It only changes the seed.
    use_litemv : bool, default=False
        Whether to use the multivariate network, LITEMV.
    n_epochs : int, default=1500
        Number of training epochs.
    random_state : int, RandomState instance or None, default=None
        Seed, combined with ``view`` and ``member``.
    """

    _tags = {
        "capability:multivariate": True,
        "algorithm_type": "deeplearning",
        "python_dependencies": "tensorflow",
        "non_deterministic": True,
        "cant_pickle": True,
    }

    def __init__(
        self,
        view="raw",
        member=1,
        use_litemv=False,
        n_epochs=1500,
        random_state=None,
    ):
        self.view = view
        self.member = member
        self.use_litemv = use_litemv
        self.n_epochs = n_epochs
        self.random_state = random_state
        super().__init__()

    def _fit(self, X, y):
        from aeon.classification.deep_learning import IndividualLITEClassifier

        V = _view(X, self.view)
        self.scale_ = np.ones((1, X.shape[1], 1))
        if self.view == "diff":
            raw, diff = X.std(axis=(0, 2)), V.std(axis=(0, 2))
            ok = (raw > 0) & (diff > 0)
            self.scale_[0, ok, 0] = raw[ok] / diff[ok]
        seed = self.random_state
        if not isinstance(seed, (int, np.integer)):
            seed = check_random_state(seed).randint(np.iinfo(np.int32).max)
        self.seed_ = _seed(int(seed), self.view, self.member)
        # The best weights so far go to a file: a folder of its own for every fit.
        with tempfile.TemporaryDirectory() as folder:
            self.network_ = IndividualLITEClassifier(
                use_litemv=self.use_litemv,
                n_epochs=self.n_epochs,
                file_path=folder + "/",
                random_state=self.seed_,
            )
            self.network_.fit(V * self.scale_, y)
        return self

    def _predict_proba(self, X):
        return self.network_.predict_proba(_view(X, self.view) * self.scale_)

    def _predict(self, X):
        return self.classes_[self._predict_proba(X).argmax(axis=1)]

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        return {"n_epochs": 2}


class LITEViewsClassifier(BaseClassifier):
    """Mean of the probabilities of ``n_per_view`` LITE networks on each view.

    Parameters
    ----------
    views : tuple of str, default=("raw", "diff", "hilbert")
        The versions of the series to use.
    n_per_view : int, default=2
        Number of networks trained on each view.
    use_litemv, n_epochs, random_state
        As for ``LITEViewClassifier``.
    """

    _tags = LITEViewClassifier._tags

    def __init__(
        self,
        views=VIEWS,
        n_per_view=2,
        use_litemv=False,
        n_epochs=1500,
        random_state=None,
    ):
        self.views = views
        self.n_per_view = n_per_view
        self.use_litemv = use_litemv
        self.n_epochs = n_epochs
        self.random_state = random_state
        super().__init__()

    def _fit(self, X, y):
        seed = self.random_state
        if not isinstance(seed, (int, np.integer)):
            seed = check_random_state(seed).randint(np.iinfo(np.int32).max)
        self.networks_ = [
            LITEViewClassifier(
                view=view,
                member=member,
                use_litemv=self.use_litemv,
                n_epochs=self.n_epochs,
                random_state=int(seed),
            ).fit(X, y)
            for view in self.views
            for member in range(1, self.n_per_view + 1)
        ]
        return self

    def _predict_proba(self, X):
        return np.mean([n.predict_proba(X) for n in self.networks_], axis=0)

    def _predict(self, X):
        return self.classes_[self._predict_proba(X).argmax(axis=1)]

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        return {"n_per_view": 1, "n_epochs": 2}
