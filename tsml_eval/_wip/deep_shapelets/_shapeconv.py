"""ShapeConv: a convolutional layer whose kernels are shapelets.

Clean-room PyTorch port from Qu, Wang, Luo, He, Ren and Li, "CNN Kernels Can Be
the Best Shapelets", ICLR 2024 (sections 3.1 to 3.3, Theorem 3.1, Eqs. 4 to 8,
Appendices C, D.1, E and G.2).

The layer outputs the minimum unnormalised squared Euclidean distance between
each kernel and every window, computed as a cross-correlation minus the squared
norm term before pooling (Theorem 3.1). Training adds the shape regulariser
``R_shape`` (Eq. 6) and the diversity regulariser ``R_div`` (Eq. 7).

Fixed defaults replace the paper's per-dataset grid search (Appendix G.2): three
shapelets per class, length 0.2T, both regulariser weights 0.1 and learning rate
0.01 sit in the middle of the searched ranges. The paper gives neither the MLP
head, the number of epochs nor the batch size.
"""

__maintainer__ = []
__all__ = ["ShapeConvClassifier"]

import numpy as np
from aeon.utils.validation._dependencies import _check_soft_dependencies

from tsml_eval._wip.deep_shapelets._base import _BaseTorchClassifier

if _check_soft_dependencies("torch", severity="none"):
    import torch
    import torch.nn.functional as F
    from torch import nn

    from tsml_eval._wip.deep_shapelets._layers import (
        pairwise_euclidean,
        sliding_sq_dist_grouped,
        sliding_sq_dist_joint,
    )

    class _ShapeConvModule(nn.Module):
        """Shapelet distance layer plus an optional neural head."""

        def __init__(
            self, init, channel_mode, head, n_classes, hidden, normalise, length
        ):
            super().__init__()
            self.shapelets = nn.Parameter(torch.as_tensor(init, dtype=torch.float32))
            self.channel_mode = channel_mode
            self.normalise = normalise
            self.length = length
            if channel_mode == "independent":
                n_features = init.shape[0] * init.shape[1]
            else:
                n_features = init.shape[0]
            if head == "mlp":
                self.head = nn.Sequential(
                    nn.Linear(n_features, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, n_classes),
                )
            elif head == "linear":
                self.head = nn.Linear(n_features, n_classes)
            else:
                self.head = None

        def features(self, x):
            """Minimum squared distance per shapelet, (B, n_features)."""
            if self.channel_mode == "independent":
                d2 = sliding_sq_dist_grouped(x, self.shapelets)
            else:
                d2 = sliding_sq_dist_joint(x, self.shapelets)
            if self.normalise:
                d2 = d2 / self.length
            return d2.amin(dim=-1).reshape(x.shape[0], -1)

        def forward(self, x):
            f = self.features(x)
            return (None if self.head is None else self.head(f)), f

        def diversity(self):
            """Eq. 7: Frobenius norm of exp(-pairwise L2) between shapelets."""
            if self.channel_mode == "independent":
                groups = self.shapelets
            else:
                groups = self.shapelets.reshape(1, self.shapelets.shape[0], -1)
            sim = torch.exp(-pairwise_euclidean(groups))
            return torch.sqrt((sim * sim).sum())


def segment_init(X, y, n_classes, n_per_class, length, channel_mode):
    """Class and temporal-segment initialisation (section 3.3, Fig. 2 left).

    For class c and segment j of ``n_per_class`` equal time segments, the kernel
    is the mean of every length-``length`` window of every class-c series whose
    start lies in segment j (starts clipped so windows fit).
    """
    n_timepoints = X.shape[2]
    kernels = []
    for c in range(n_classes):
        class_mean = X[y == c].mean(axis=0)
        bounds = np.linspace(0, n_timepoints, n_per_class + 1)
        for j in range(n_per_class):
            lo, hi = int(bounds[j]), max(int(bounds[j]) + 1, int(bounds[j + 1]))
            starts = np.unique(np.clip(np.arange(lo, hi), 0, n_timepoints - length))
            windows = np.stack([class_mean[:, s : s + length] for s in starts])
            kernels.append(windows.mean(axis=0))
    W = np.stack(kernels)
    return np.ascontiguousarray(
        W.transpose(1, 0, 2) if channel_mode == "independent" else W
    )


def kmeans_init(X, n_out, length, channel_mode, rng, max_windows=2000):
    """K-means centres of random training windows (section 3.4 style)."""
    from sklearn.cluster import KMeans

    n_cases, n_channels, n_timepoints = X.shape
    n_starts = n_timepoints - length + 1
    n_windows = max(n_out, min(max_windows, n_cases * n_starts))
    cases = rng.randint(0, n_cases, n_windows)
    starts = rng.randint(0, n_starts, n_windows)
    windows = np.stack([X[i, :, s : s + length] for i, s in zip(cases, starts)])

    def centres(data):
        km = KMeans(n_clusters=n_out, n_init=3, random_state=rng.randint(2**31 - 1))
        return km.fit(data).cluster_centers_

    if channel_mode == "independent":
        W = np.stack([centres(windows[:, m, :]) for m in range(n_channels)])
    else:
        W = centres(windows.reshape(n_windows, -1)).reshape(n_out, n_channels, length)
    return W.astype(np.float32)


class ShapeConvClassifier(_BaseTorchClassifier):
    """ShapeConv: shapelet kernels with shape and diversity regularisation.

    Parameters
    ----------
    n_shapelets_per_class : int, default=3
        Kernels per class; the layer has ``n_shapelets_per_class * n_classes``
        kernels (per channel when ``channel_mode="independent"``).
    shapelet_length : float or int, default=0.2
        Kernel length as a fraction of the series length (float) or in time
        points (int); at least 3 and at most the series length.
    lambda_shape : float, default=0.1
        Weight of ``R_shape``, the mean over kernels of the minimum distance to
        any window in the batch (Eq. 6).
    lambda_div : float, default=0.1
        Weight of ``R_div`` (Eq. 7).
    head : {"mlp", "linear", "svm"}, default="mlp"
        ``"mlp"`` (paper default) is one hidden ReLU layer, ``"linear"`` a single
        layer, both trained end to end with cross-entropy. ``"svm"`` trains the
        layer on ``R_shape + R_div`` only, then fits a scaled linear SVC on the
        distances (Appendix D.1).
    hidden_size : int, default=128
        Width of the MLP hidden layer (not given in the paper).
    init : {"segment", "kmeans", "random"}, default="segment"
        ``"segment"`` is the paper's supervised initialisation (class by temporal
        segment means); ``"kmeans"`` uses k-means centres of random training
        windows; ``"random"`` draws N(0, std(X)).
    channel_mode : {"independent", "joint"}, default="independent"
        Multivariate handling: kernels per channel (Appendix E) or one kernel
        across all channels (a Conv1d with ``n_channels`` inputs).
    normalise_distance : bool, default=True
        Divide distances by the kernel length, a constant rescale that keeps the
        features near unit scale for the head.
    n_epochs : int, default=500
    batch_size : int or None, default=None
        None uses ``min(16, n_cases // 10)``, at least 1.
    learning_rate : float, default=0.01
    checkpoint_mode, val_size, device, random_state, n_jobs, verbose
        See ``_BaseTorchClassifier``.

    References
    ----------
    Qu E., Wang Y., Luo X., He W., Ren K. and Li D. CNN Kernels Can Be the Best
    Shapelets. ICLR 2024.
    """

    _tags = {
        "capability:multivariate": True,
        "algorithm_type": "shapelet",
    }

    def __init__(
        self,
        n_shapelets_per_class=3,
        shapelet_length=0.2,
        lambda_shape=0.1,
        lambda_div=0.1,
        head="mlp",
        hidden_size=128,
        init="segment",
        channel_mode="independent",
        normalise_distance=True,
        n_epochs=500,
        batch_size=None,
        learning_rate=0.01,
        checkpoint_mode="best_train_loss",
        val_size=0.2,
        device="auto",
        random_state=None,
        n_jobs=1,
        verbose=False,
    ):
        self.n_shapelets_per_class = n_shapelets_per_class
        self.shapelet_length = shapelet_length
        self.lambda_shape = lambda_shape
        self.lambda_div = lambda_div
        self.head = head
        self.hidden_size = hidden_size
        self.init = init
        self.channel_mode = channel_mode
        self.normalise_distance = normalise_distance
        super().__init__(
            n_epochs=n_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            checkpoint_mode=checkpoint_mode,
            val_size=val_size,
            device=device,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
        )

    def _shapelet_length(self, n_timepoints):
        if isinstance(self.shapelet_length, (int, np.integer)):
            length = int(self.shapelet_length)
        else:
            length = int(round(float(self.shapelet_length) * n_timepoints))
        return int(min(n_timepoints, max(3, length)))

    def _build_model(self, X, y):
        if self.head not in ("mlp", "linear", "svm"):
            raise ValueError(
                f"head must be 'mlp', 'linear' or 'svm', got {self.head!r}"
            )
        if self.channel_mode not in ("independent", "joint"):
            raise ValueError(
                f"channel_mode must be 'independent' or 'joint', got "
                f"{self.channel_mode!r}"
            )
        length = self._shapelet_length(X.shape[2])
        n_out = int(self.n_shapelets_per_class) * self.n_classes_
        rng = np.random.RandomState(self._seed)
        if self.init == "segment":
            W = segment_init(
                X,
                y,
                self.n_classes_,
                int(self.n_shapelets_per_class),
                length,
                self.channel_mode,
            )
        elif self.init == "kmeans":
            W = kmeans_init(X, n_out, length, self.channel_mode, rng)
        elif self.init == "random":
            shape = (
                (X.shape[1], n_out, length)
                if self.channel_mode == "independent"
                else (n_out, X.shape[1], length)
            )
            W = rng.normal(0.0, float(X.std()) or 1.0, size=shape)
        else:
            raise ValueError(
                f"init must be 'segment', 'kmeans' or 'random', got {self.init!r}"
            )
        self.shapelet_length_ = length
        return _ShapeConvModule(
            init=np.asarray(W, dtype=np.float32),
            channel_mode=self.channel_mode,
            head=self.head,
            n_classes=self.n_classes_,
            hidden=int(self.hidden_size),
            normalise=self.normalise_distance,
            length=length,
        )

    def _loss(self, model, xb, yb):
        logits, f = model(xb)
        loss = self.lambda_shape * f.amin(dim=0).mean() + self.lambda_div * (
            model.diversity()
        )
        if logits is not None:
            loss = loss + F.cross_entropy(logits, yb)
        return loss

    def _forward_logits(self, model, xb):
        return model(xb)[0]

    def _features(self, X, device):
        model = self.model_.to(device).eval()
        out = []
        with torch.no_grad():
            for start in range(0, X.shape[0], self._predict_batch_size):
                xb = torch.from_numpy(X[start : start + self._predict_batch_size])
                out.append(model.features(xb.to(device)).cpu())
        model.to("cpu")
        return torch.cat(out).double().numpy()

    def _fit_torch(self, X, y, device):
        super()._fit_torch(X, y, device)
        if self.head == "svm":
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            from sklearn.svm import SVC

            self.svm_ = make_pipeline(
                StandardScaler(),
                SVC(kernel="linear", probability=True, random_state=self._seed),
            ).fit(self._features(X, device), y)

    def _predict_proba_torch(self, X, device):
        if self.head == "svm":
            proba = np.zeros((X.shape[0], self.n_classes_))
            svc_proba = self.svm_.predict_proba(self._features(X, device))
            proba[:, self.svm_.classes_] = svc_proba
            return proba
        return super()._predict_proba_torch(X, device)

    def transform(self, X):
        """Return the learned shapelet distances for ``X``."""
        self._check_is_fitted()
        X = np.asarray(self._preprocess_collection(X, store_metadata=False))
        with self._torch_context() as device:
            return self._features(X.astype(np.float32), device)

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        return {
            "n_shapelets_per_class": 1,
            "shapelet_length": 0.3,
            "hidden_size": 8,
            "n_epochs": 2,
            "batch_size": 4,
            "device": "cpu",
        }
