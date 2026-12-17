"""CSL: Contrastive Shapelet Learning with a frozen RBF-SVM probe.

Clean-room PyTorch port from Liang, Zhang, Liang, Wang, Liang and Pan,
"Contrastive Shapelet Learning for Unsupervised Multivariate Time Series
Representation Learning", PVLDB 17(3), 2023 (sections 4.1 to 4.5, 5.1).

The Shapelet Transformer encoder has R scales of multivariate shapelets
(lengths r * 0.1T) and three measures per scale: Euclidean distance (Eq. 2,
minimised), cosine similarity and cross-correlation (Eq. 3, summed over
channels, maximised). It is trained without labels on the training series only,
using multi-grained InfoNCE (Eqs. 5 to 8) and multi-scale alignment with a soft
decorrelation penalty (Eqs. 9 to 13). The frozen embedding is scaled with a
RobustScaler fitted on the training data and classified by an RBF SVC whose C is
chosen by stratified cross-validation on the training data.

Notes and deviations:

* the output width per scale K = repr_dim / R (40 by default) is not divisible
  by the three measures, so it is split as evenly as possible (14/13/13);
* the paper tunes tau over {0.1, 0.01, 0.001}; tau is fixed here;
* augmentations (jitter, crop-and-resize, time warp, quantise, pool) are
  implemented here in torch; the paper used tsaug defaults;
* the paper gives no epoch count or SVC grid.
"""

__maintainer__ = []
__all__ = ["CSLClassifier"]

import numpy as np
from aeon.utils.validation._dependencies import _check_soft_dependencies

from tsml_eval._wip.deep_shapelets._base import _BaseTorchClassifier, znormalise

MEASURES = ("euclidean", "cosine", "cross_correlation")

if _check_soft_dependencies("torch", severity="none"):
    import torch
    import torch.nn.functional as F
    from torch import nn

    from tsml_eval._wip.deep_shapelets._layers import sliding_sq_dist_joint

    class _CSLEncoder(nn.Module):
        """Shapelet Transformer: R scales x 3 measures, concatenated, then BN."""

        def __init__(self, inits, counts):
            super().__init__()
            self.counts = list(counts)
            self.shapelets = nn.ParameterList(
                [nn.Parameter(torch.as_tensor(w, dtype=torch.float32)) for w in inits]
            )
            self.width = sum(self.counts)
            self.bn = nn.BatchNorm1d(self.width * len(inits))

        def scale_features(self, x, shapelets):
            n_euc, n_cos, n_xc = self.counts
            parts = []
            if n_euc:
                d2 = sliding_sq_dist_joint(x, shapelets[:n_euc])
                parts.append(torch.sqrt(d2 + 1e-8).amin(dim=-1))
            if n_cos:
                parts.append(_cosine_max(x, shapelets[n_euc : n_euc + n_cos]))
            if n_xc:
                parts.append(F.conv1d(x, shapelets[n_euc + n_cos :]).amax(dim=-1))
            return torch.cat(parts, dim=1)

        def forward(self, x):
            z = torch.cat([self.scale_features(x, s) for s in self.shapelets], dim=1)
            return self.bn(z)

    def _cosine_max(x, shapelets, eps=1e-8):
        """Max over windows of the per-channel cosine similarity summed over channels.

        x (B, D, T), shapelets (V, D, L) -> (B, V).
        """
        n_cases, n_channels, _ = x.shape
        n_shapelets, _, length = shapelets.shape
        weight = shapelets.permute(1, 0, 2).reshape(n_channels * n_shapelets, 1, length)
        dots = F.conv1d(x, weight, groups=n_channels)
        dots = dots.reshape(n_cases, n_channels, n_shapelets, -1)
        ones = x.new_ones(n_channels, 1, length)
        window_norm = torch.sqrt(F.conv1d(x * x, ones, groups=n_channels) + eps)
        shapelet_norm = torch.sqrt((shapelets * shapelets).sum(-1) + eps).t()
        cos = dots / (window_norm[:, :, None, :] * shapelet_norm[None, :, :, None])
        return cos.sum(dim=1).amax(dim=-1)

    def _interp_time(x, positions):
        """Linear interpolation of x (B, D, T) at float positions (B, T')."""
        n_timepoints = x.shape[-1]
        positions = positions.clamp(0, n_timepoints - 1)
        lo = positions.floor().long()
        hi = (lo + 1).clamp(max=n_timepoints - 1)
        w = (positions - lo.float())[:, None, :]
        index_lo = lo[:, None, :].expand(-1, x.shape[1], -1)
        index_hi = hi[:, None, :].expand(-1, x.shape[1], -1)
        return x.gather(2, index_lo) * (1 - w) + x.gather(2, index_hi) * w

    def augment(x, op):
        """Apply augmentation ``op`` to a batch, identically on every channel."""
        n_cases, _, n_timepoints = x.shape
        device = x.device
        if op == "jitter":
            return x + 0.1 * torch.randn(x.shape, device=device)
        if op == "crop":
            ratio = float(torch.empty(1).uniform_(0.5, 0.9))
            size = max(2, int(round(ratio * n_timepoints)))
            if size >= n_timepoints:
                return x
            starts = torch.randint(0, n_timepoints - size + 1, (n_cases,))
            offsets = (
                starts[:, None].float()
                + torch.linspace(0, size - 1, n_timepoints)[None, :]
            )
            return _interp_time(x, offsets.to(device))
        if op == "time_warp":
            n_knots = 4
            speeds = torch.empty(n_cases, n_knots).uniform_(1.0, 3.0)
            speeds = F.interpolate(
                speeds[:, None, :],
                size=n_timepoints,
                mode="linear",
                align_corners=True,
            )[:, 0, :]
            cum = torch.cumsum(speeds, dim=1)
            cum = (cum - cum[:, :1]) / (cum[:, -1:] - cum[:, :1]).clamp_min(1e-8)
            return _interp_time(x, (cum * (n_timepoints - 1)).to(device))
        if op == "quantise":
            n_levels = 10
            lo = x.amin(dim=-1, keepdim=True)
            span = (x.amax(dim=-1, keepdim=True) - lo).clamp_min(1e-8)
            return (
                torch.round((x - lo) / span * (n_levels - 1)) / (n_levels - 1) * (span)
                + lo
            )
        if op == "pool":
            size = 2
            if n_timepoints < size:
                return x
            pooled = F.avg_pool1d(x, size, stride=size, ceil_mode=True)
            return pooled.repeat_interleave(size, dim=-1)[..., :n_timepoints]
        raise ValueError(f"unknown augmentation {op!r}")

    def info_nce(z_a, z_b, tau):
        """Eq. 5/6: each z_a[i] against z_b with z_b[i] positive, mean over i."""
        sim = F.normalize(z_a, dim=1) @ F.normalize(z_b, dim=1).t() / tau
        return F.cross_entropy(sim, torch.arange(z_a.shape[0], device=z_a.device))


AUGMENTATIONS = ("jitter", "crop", "time_warp", "quantise", "pool")


def measure_counts(width):
    """Split ``width`` shapelets over the three measures as evenly as possible."""
    return [len(part) for part in np.array_split(np.arange(width), len(MEASURES))]


def csl_lengths(n_timepoints, n_scales, min_ratio, max_ratio):
    """Lengths evenly spaced over [min_ratio * T, max_ratio * T], in [3, T]."""
    ratios = np.linspace(min_ratio, max_ratio, n_scales)
    return [
        int(min(n_timepoints, max(min(3, n_timepoints), round(r * n_timepoints))))
        for r in ratios
    ]


def select_svc_c(Z, y, c_grid, random_state):
    """Choose the RBF SVC ``C`` by stratified CV on the training embedding.

    The number of folds is ``min(5, smallest class count)``. The ``C`` with the
    highest mean accuracy wins. Ties go to the ``C`` closest to 1 (the sklearn
    default) on a log scale, then to the larger ``C``: accuracy often ties across
    the whole grid on easy problems, and for very small ``C`` the Platt-scaled
    ``predict_proba`` of the final SVC is near uniform, so its argmax is
    unreliable (on BasicMotions, ``C=1e-4`` gave 0.25 test accuracy by argmax
    probability against 0.95 by ``predict``). If the smallest class has fewer
    than two cases, no CV is run and ``C = 1``.

    Returns
    -------
    best_c : float
    scores : np.ndarray of mean CV accuracy per C (NaN when CV was skipped).
    """
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.svm import SVC

    c_grid = [float(c) for c in c_grid]
    min_count = int(np.unique(y, return_counts=True)[1].min())
    n_folds = min(5, min_count)
    if n_folds < 2:
        return 1.0, np.full(len(c_grid), np.nan)
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    scores = np.array(
        [
            cross_val_score(SVC(C=c, kernel="rbf", gamma="scale"), Z, y, cv=cv).mean()
            for c in c_grid
        ]
    )
    tied = [c for c, score in zip(c_grid, scores) if score >= scores.max() - 1e-12]
    best_c = min(tied, key=lambda c: (abs(np.log10(c)), -c))
    return best_c, scores


class CSLClassifier(_BaseTorchClassifier):
    """Contrastive Shapelet Learning encoder with a train-only RBF-SVM probe.

    Parameters
    ----------
    repr_dim : int, default=320
        Embedding width, ``n_scales * K``.
    n_scales : int, default=8
        Number of shapelet lengths R.
    min_length_ratio, max_length_ratio : float, default=0.1, 0.8
        Shortest and longest shapelet lengths as fractions of the series length.
    temperature : float, default=0.1
        InfoNCE temperature tau (fixed; the paper tunes it per dataset).
    alpha : float, default=0.5
        Decay of the running covariance (Eq. 10).
    lambda_align : float, default=0.01
        Weight of the alignment loss L_A (Eq. 14).
    lambda_s : float, default=1.0
        Weight of the soft orthogonality loss inside L_A (Eq. 13).
    init : {"kmeans", "random"}, default="kmeans"
        Shapelet initialisation: k-means centres of random multivariate training
        windows, or N(0, 1).
    c_grid : tuple of float, default=10 ** -4 ... 10 ** 4
        Candidate SVC ``C`` values.
    n_epochs : int, default=200
    batch_size : int, default=8
    learning_rate : float, default=0.01
        SGD learning rate.
    checkpoint_mode, val_size, device, random_state, n_jobs, verbose
        See ``_BaseTorchClassifier``. The monitored loss is the unsupervised CSL
        loss; ``"val_split"`` computes it on a held-out part of the training series
        and the SVC is then fitted on all training cases.

    References
    ----------
    Liang Z., Zhang C., Liang Z., Wang D., Liang J. and Pan J. Contrastive
    Shapelet Learning for Unsupervised Multivariate Time Series Representation
    Learning. PVLDB 17(3), 2023.
    """

    _tags = {
        "capability:multivariate": True,
        "algorithm_type": "shapelet",
    }

    def __init__(
        self,
        repr_dim=320,
        n_scales=8,
        min_length_ratio=0.1,
        max_length_ratio=0.8,
        temperature=0.1,
        alpha=0.5,
        lambda_align=0.01,
        lambda_s=1.0,
        init="kmeans",
        c_grid=(1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4),
        n_epochs=200,
        batch_size=8,
        learning_rate=0.01,
        checkpoint_mode="best_train_loss",
        val_size=0.2,
        device="auto",
        random_state=None,
        n_jobs=1,
        verbose=False,
    ):
        self.repr_dim = repr_dim
        self.n_scales = n_scales
        self.min_length_ratio = min_length_ratio
        self.max_length_ratio = max_length_ratio
        self.temperature = temperature
        self.alpha = alpha
        self.lambda_align = lambda_align
        self.lambda_s = lambda_s
        self.init = init
        self.c_grid = c_grid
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

    def _min_batch(self):
        return 2

    def _make_optimiser(self, model):
        return torch.optim.SGD(model.parameters(), lr=self.learning_rate)

    def _init_shapelets(self, X, lengths, width, rng):
        n_cases, n_channels, n_timepoints = X.shape
        inits = []
        for length in lengths:
            if self.init == "random":
                inits.append(rng.normal(size=(width, n_channels, length)))
                continue
            from sklearn.cluster import KMeans

            n_starts = n_timepoints - length + 1
            n_windows = max(width, min(2000, n_cases * n_starts))
            cases = rng.randint(0, n_cases, n_windows)
            starts = rng.randint(0, n_starts, n_windows)
            windows = np.stack(
                [X[i, :, s : s + length].ravel() for i, s in zip(cases, starts)]
            )
            km = KMeans(
                n_clusters=width, n_init=3, random_state=rng.randint(2**31 - 1)
            )
            centres = km.fit(windows).cluster_centers_
            inits.append(centres.reshape(width, n_channels, length))
        return [np.asarray(w, dtype=np.float32) for w in inits]

    def _build_model(self, X, y):
        if self.init not in ("kmeans", "random"):
            raise ValueError(f"init must be 'kmeans' or 'random', got {self.init!r}")
        n_scales = int(self.n_scales)
        width = int(self.repr_dim) // n_scales
        if width < len(MEASURES):
            raise ValueError("repr_dim // n_scales must be at least 3")
        self.lengths_ = csl_lengths(
            X.shape[2], n_scales, self.min_length_ratio, self.max_length_ratio
        )
        self.measure_counts_ = measure_counts(width)
        rng = np.random.RandomState(self._seed)
        inits = self._init_shapelets(X, self.lengths_, width, rng)
        self._cov = [None] * n_scales
        self._cov_count = 0.0
        return _CSLEncoder(inits, self.measure_counts_)

    def _alignment_loss(self, z, width, update):
        """Eq. 13 for one view: scale consensus plus soft decorrelation."""
        n_scales = len(self._cov)
        scales = [z[:, r * width : (r + 1) * width] for r in range(n_scales)]
        mean = torch.stack(scales).mean(dim=0)
        consensus = sum(((zr - mean) ** 2).sum() for zr in scales) / z.shape[0]
        count = self.alpha * self._cov_count + 1.0
        ortho = 0.0
        for r, zr in enumerate(scales):
            cov_batch = zr.t() @ zr / max(1, zr.shape[0] - 1)
            prev = self._cov[r]
            acc = cov_batch if prev is None else self.alpha * prev + cov_batch
            ortho = ortho + torch.triu(acc / count, diagonal=1).abs().sum()
            if update:
                self._cov[r] = acc.detach()
        if update:
            self._cov_count = count
        return consensus + self.lambda_s * ortho

    def _loss(self, model, xb, yb):
        ops = np.random.RandomState(
            int(torch.randint(0, 2**31 - 1, (1,)).item())
        ).choice(len(AUGMENTATIONS), 2, replace=False)
        z1 = model(augment(xb, AUGMENTATIONS[ops[0]]))
        z2 = model(augment(xb, AUGMENTATIONS[ops[1]]))
        width = model.width
        tau = float(self.temperature)
        loss = info_nce(z1, z2, tau)
        for r in range(len(self._cov)):
            sl = slice(r * width, (r + 1) * width)
            loss = loss + info_nce(z1[:, sl], z2[:, sl], tau)
        update = model.training
        align = self._alignment_loss(z1, width, update) + self._alignment_loss(
            z2, width, update
        )
        return loss + self.lambda_align * align

    def _encode(self, X, device):
        model = self.model_.to(device).eval()
        out = []
        with torch.no_grad():
            for start in range(0, X.shape[0], self._predict_batch_size):
                xb = torch.from_numpy(X[start : start + self._predict_batch_size])
                out.append(model(xb.to(device)).cpu())
        model.to("cpu")
        return torch.cat(out).double().numpy()

    def _fit_torch(self, X, y, device):
        from sklearn.preprocessing import RobustScaler
        from sklearn.svm import SVC

        X = znormalise(X)
        super()._fit_torch(X, y, device)
        Z = self._encode(X, device)
        self.scaler_ = RobustScaler().fit(Z)
        Z = self.scaler_.transform(Z)
        self.best_c_, self.cv_scores_ = select_svc_c(Z, y, self.c_grid, self._seed)
        self.svc_ = SVC(
            C=self.best_c_,
            kernel="rbf",
            gamma="scale",
            probability=True,
            random_state=self._seed,
        ).fit(Z, y)
        del self._cov

    def _predict_proba_torch(self, X, device):
        Z = self.scaler_.transform(self._encode(znormalise(X), device))
        proba = np.zeros((X.shape[0], self.n_classes_))
        proba[:, self.svc_.classes_] = self.svc_.predict_proba(Z)
        return proba

    def transform(self, X):
        """Return the frozen (unscaled) CSL embedding for ``X``."""
        self._check_is_fitted()
        X = np.asarray(self._preprocess_collection(X, store_metadata=False))
        with self._torch_context() as device:
            return self._encode(znormalise(X.astype(np.float32)), device)

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        return {
            "repr_dim": 12,
            "n_scales": 2,
            "c_grid": (0.1, 1.0),
            "n_epochs": 2,
            "batch_size": 4,
            "device": "cpu",
        }
