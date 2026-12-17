"""MILLET: multiple instance learning pooling for deep TSC backbones.

Clean-room PyTorch port from Early, Cheung, Cutajar, Xie, Kandola and Twomey,
"Inherently Interpretable Time Series Classification via Multiple Instance
Learning", ICLR 2024 (sections 3.1 to 3.4, Appendix B.1 Tables A.1 to A.5,
Appendix B.2).

A backbone (FCN, ResNet or InceptionTime, with replicate "same" padding) maps a
univariate series to time point embeddings Z of shape (t, 128). MIL heads add a
fixed sinusoidal positional encoding and dropout 0.1, then pool:

* ``"embedding"``: mean then linear (the GAP baseline; no encoding or dropout);
* ``"attention"``: attention-weighted mean then linear;
* ``"instance"``: linear per time point then mean;
* ``"additive"``: attention-scaled embeddings, linear per time point, then mean;
* ``"conjunctive"``: attention and linear in parallel, multiplied, then mean.

The attention head is Linear(128, 8) + tanh then Linear(8, 1) + sigmoid. Training
follows Appendix B.2: Adam (lr 0.001), 1500 epochs, batch ``min(16, n // 10)``,
lowest training loss checkpoint, no validation data. The paper's results are
five-network ensembles, so ``n_estimators=5`` is the default; probabilities are
averaged.
"""

__maintainer__ = []
__all__ = ["MILLETClassifier"]

import numpy as np
from aeon.utils.validation._dependencies import _check_soft_dependencies

from tsml_eval._wip.deep_shapelets._base import _BaseTorchClassifier, _softmax

BACKBONES = ("inception", "fcn", "resnet")
POOLINGS = ("conjunctive", "additive", "instance", "attention", "embedding")

if _check_soft_dependencies("torch", severity="none"):
    import torch
    from torch import nn

    from tsml_eval._wip.deep_shapelets._layers import (
        FCNBody,
        SameConv1d,
        sinusoidal_encoding,
    )

    class _ResNetBody(nn.Module):
        """ResNet (Wang et al. 2017): 3 blocks of 3 convs (8, 5, 3), 64/128/128."""

        def __init__(self, in_channels, filters=(64, 128, 128), kernels=(8, 5, 3)):
            super().__init__()
            self.blocks = nn.ModuleList()
            self.shortcuts = nn.ModuleList()
            prev = in_channels
            for n_filters in filters:
                layers = []
                c_in = prev
                for i, kernel in enumerate(kernels):
                    layers += [
                        SameConv1d(c_in, n_filters, kernel, "replicate"),
                        nn.BatchNorm1d(n_filters),
                    ]
                    if i < len(kernels) - 1:
                        layers.append(nn.ReLU())
                    c_in = n_filters
                self.blocks.append(nn.Sequential(*layers))
                if prev == n_filters:
                    self.shortcuts.append(nn.BatchNorm1d(n_filters))
                else:
                    self.shortcuts.append(
                        nn.Sequential(
                            nn.Conv1d(prev, n_filters, 1), nn.BatchNorm1d(n_filters)
                        )
                    )
                prev = n_filters
            self.out_channels = prev

        def forward(self, x):
            for block, shortcut in zip(self.blocks, self.shortcuts):
                x = torch.relu(block(x) + shortcut(x))
            return x

    class _InceptionModule(nn.Module):
        def __init__(self, in_channels, n_filters, kernels, bottleneck):
            super().__init__()
            self.bottleneck = (
                nn.Conv1d(in_channels, bottleneck, 1, bias=False)
                if in_channels > 1
                else None
            )
            c_in = bottleneck if self.bottleneck is not None else in_channels
            self.convs = nn.ModuleList(
                [
                    SameConv1d(c_in, n_filters, k, "replicate", bias=False)
                    for k in kernels
                ]
            )
            self.pool = nn.MaxPool1d(3, stride=1)
            self.pool_conv = nn.Conv1d(in_channels, n_filters, 1, bias=False)
            self.bn = nn.BatchNorm1d(n_filters * (len(kernels) + 1))

        def forward(self, x):
            z = x if self.bottleneck is None else self.bottleneck(x)
            pooled = self.pool(nn.functional.pad(x, (1, 1), mode="replicate"))
            out = [conv(z) for conv in self.convs] + [self.pool_conv(pooled)]
            return torch.relu(self.bn(torch.cat(out, dim=1)))

    class _InceptionBody(nn.Module):
        """InceptionTime network (Ismail Fawaz et al. 2020), depth 6.

        Modules have a 32-filter bottleneck, kernels 40/20/10 and a max-pool
        branch (4 x 32 = 128 channels), with a residual every third module.
        """

        def __init__(
            self,
            in_channels,
            depth=6,
            n_filters=32,
            kernels=(40, 20, 10),
            bottleneck=32,
        ):
            super().__init__()
            width = n_filters * (len(kernels) + 1)
            self.layers = nn.ModuleList()
            self.shortcuts = nn.ModuleList()
            prev = in_channels
            residual_in = in_channels
            for d in range(depth):
                self.layers.append(
                    _InceptionModule(prev, n_filters, kernels, bottleneck)
                )
                prev = width
                if d % 3 == 2:
                    self.shortcuts.append(
                        nn.Sequential(
                            nn.Conv1d(residual_in, width, 1, bias=False),
                            nn.BatchNorm1d(width),
                        )
                    )
                    residual_in = width
            self.out_channels = width

        def forward(self, x):
            residual = x
            for d, module in enumerate(self.layers):
                x = module(x)
                if d % 3 == 2:
                    x = torch.relu(x + self.shortcuts[d // 3](residual))
                    residual = x
            return x

    class _MILLETNet(nn.Module):
        def __init__(self, backbone, pooling, n_classes, dropout, d_attn):
            super().__init__()
            if backbone == "fcn":
                self.backbone = FCNBody(1, padding_mode="replicate")
            elif backbone == "resnet":
                self.backbone = _ResNetBody(1)
            else:
                self.backbone = _InceptionBody(1)
            d_model = self.backbone.out_channels
            self.pooling = pooling
            self.dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(d_model, n_classes)
            if pooling in ("attention", "additive", "conjunctive"):
                self.attention = nn.Sequential(
                    nn.Linear(d_model, d_attn),
                    nn.Tanh(),
                    nn.Linear(d_attn, 1),
                    nn.Sigmoid(),
                )
            else:
                self.attention = None

        def forward(self, x, return_timepoints=False):
            z = self.backbone(x).transpose(1, 2)
            if self.pooling == "embedding":
                logits = self.classifier(z.mean(dim=1))
                return (logits, None) if return_timepoints else logits
            z = z + sinusoidal_encoding(z.shape[1], z.shape[2], z.device)
            z = self.dropout(z)
            if self.pooling == "instance":
                tp = self.classifier(z)
            elif self.pooling == "attention":
                a = self.attention(z)
                logits = self.classifier((a * z).mean(dim=1))
                return (logits, a) if return_timepoints else logits
            elif self.pooling == "additive":
                a = self.attention(z)
                tp = self.classifier(a * z)
                tp_out = a * tp
            else:
                a = self.attention(z)
                tp = a * self.classifier(z)
            logits = tp.mean(dim=1)
            if return_timepoints:
                return logits, tp_out if self.pooling == "additive" else tp
            return logits


class MILLETClassifier(_BaseTorchClassifier):
    """MILLET: MIL pooling heads on FCN, ResNet or InceptionTime (univariate).

    Parameters
    ----------
    backbone : {"inception", "fcn", "resnet"}, default="inception"
    pooling : {"conjunctive", "additive", "instance", "attention", "embedding"},
        default="conjunctive"
        MIL pooling head (Tables A.1 to A.5); ``"embedding"`` is the GAP baseline.
    n_estimators : int, default=5
        Networks in the ensemble, each from a different seed; probabilities are
        averaged. The paper's results are 5-network ensembles; use 1 for a
        single network.
    dropout : float, default=0.1
        Dropout after the positional encoding (MIL heads only).
    d_attn : int, default=8
        Attention head width.
    n_epochs : int, default=1500
    batch_size : int or None, default=None
        None uses ``min(16, n_cases // 10)``, at least 1.
    learning_rate : float, default=0.001
    checkpoint_mode, val_size, device, random_state, n_jobs, verbose
        See ``_BaseTorchClassifier``. Applied to each ensemble member.

    References
    ----------
    Early J., Cheung G., Cutajar K., Xie H., Kandola J. and Twomey N. Inherently
    Interpretable Time Series Classification via Multiple Instance Learning.
    ICLR 2024.
    """

    _tags = {
        "capability:multivariate": False,
        "algorithm_type": "deeplearning",
    }

    def __init__(
        self,
        backbone="inception",
        pooling="conjunctive",
        n_estimators=5,
        dropout=0.1,
        d_attn=8,
        n_epochs=1500,
        batch_size=None,
        learning_rate=0.001,
        checkpoint_mode="best_train_loss",
        val_size=0.2,
        device="auto",
        random_state=None,
        n_jobs=1,
        verbose=False,
    ):
        self.backbone = backbone
        self.pooling = pooling
        self.n_estimators = n_estimators
        self.dropout = dropout
        self.d_attn = d_attn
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

    def _build_model(self, X, y):
        return _MILLETNet(
            self.backbone,
            self.pooling,
            self.n_classes_,
            float(self.dropout),
            int(self.d_attn),
        )

    def _fit_torch(self, X, y, device):
        if self.backbone not in BACKBONES:
            raise ValueError(
                f"backbone must be one of {BACKBONES}, got {self.backbone!r}"
            )
        if self.pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}, got {self.pooling!r}")
        if int(self.n_estimators) < 1:
            raise ValueError("n_estimators must be at least 1")
        seeds = np.random.RandomState(self._seed).randint(
            0, np.iinfo(np.int32).max, int(self.n_estimators)
        )
        self.estimators_ = []
        infos = []
        for seed in seeds:
            torch.manual_seed(int(seed))
            model = self._build_model(X, y)
            infos.append(self._train_model(model, X, y, device))
            self.estimators_.append(model.to("cpu").eval())
        self.checkpoint_mode_ = infos[0]["checkpoint_mode"]
        self.best_epoch_ = [info["best_epoch"] for info in infos]
        self.n_epochs_run_ = [info["n_epochs_run"] for info in infos]
        self.loss_history_ = [info["loss_history"] for info in infos]

    def _loss(self, model, xb, yb):
        return torch.nn.functional.cross_entropy(model(xb), yb)

    def _forward_logits(self, model, xb):
        return model(xb)

    def _predict_proba_torch(self, X, device):
        proba = np.zeros((X.shape[0], self.n_classes_))
        for model in self.estimators_:
            proba += _softmax(self._predict_logits(model, X, device))
        return proba / len(self.estimators_)

    def predict_timepoints(self, X):
        """Return per-time-point class logits (or attention for ``"attention"``).

        The output is averaged over the ensemble and has shape
        ``(n_cases, n_timepoints, n_classes)`` (``(n_cases, n_timepoints, 1)`` for
        ``"attention"``). Not available for ``"embedding"``.
        """
        self._check_is_fitted()
        if self.pooling == "embedding":
            raise ValueError("the embedding (GAP) head has no time point outputs")
        X = np.asarray(self._preprocess_collection(X, store_metadata=False))
        X = X.astype(np.float32)
        total = None
        with self._torch_context() as device:
            for model in self.estimators_:
                model.to(device).eval()
                parts = []
                with torch.no_grad():
                    for start in range(0, X.shape[0], self._predict_batch_size):
                        xb = torch.from_numpy(
                            X[start : start + self._predict_batch_size]
                        )
                        parts.append(
                            model(xb.to(device), return_timepoints=True)[1].cpu()
                        )
                model.to("cpu")
                tp = torch.cat(parts).double().numpy()
                total = tp if total is None else total + tp
        return total / len(self.estimators_)

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        return {
            "backbone": "fcn",
            "n_estimators": 1,
            "n_epochs": 2,
            "batch_size": 4,
            "device": "cpu",
        }
