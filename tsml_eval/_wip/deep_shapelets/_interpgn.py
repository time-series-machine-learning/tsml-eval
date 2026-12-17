"""Shapelet Bottleneck Model (SBM) and Interpretability Gated Network (InterpGN).

Clean-room PyTorch port from Wen, Ma, Luss, Bhattacharjya, Fokoue and Julius,
"Shedding Light on Time Series Classification using Interpretability Gated
Networks", ICLR 2025 (sections 3 to 4.5, Table 3, Appendix A.3).

Deviations from the paper, all documented on the estimators:

* distances are length-normalised (d = ||s - x|| / sqrt(l)), following the
  authors' Appendix A.3 listing that averages over the shapelet length; with
  epsilon = 1 the plain Euclidean form of Eq. 1 underflows exp(-d^2) for long
  shapelets. ``normalise_distance=False`` gives Eq. 1 exactly.
* the L1 sparsity term is the mean absolute head weight, not the sum. Table 12
  shows accuracy flat for lambda_reg from 0 to 1, which a summed L1 cannot give:
  summed over every weight at lambda_reg = 0.1 it stops the SBM learning at all
  on a separable toy problem (train accuracy 0.40 against 1.00 without it).
* the straight-through max uses the gradient of sum(softmax(p / tau) * p); the
  paper gives no temperature.
* the paper does not give the number of epochs or the constant beta.
* checkpoints never use test data (the reference pipeline selected on test).
"""

__maintainer__ = []
__all__ = ["SBMClassifier", "InterpGNClassifier"]

import math

import numpy as np
from aeon.utils.validation._dependencies import _check_soft_dependencies

from tsml_eval._wip.deep_shapelets._base import _BaseTorchClassifier

if _check_soft_dependencies("torch", severity="none"):
    import torch
    import torch.nn.functional as F
    from torch import nn

    from tsml_eval._wip.deep_shapelets._layers import (
        FCNBody,
        instance_norm,
        pairwise_euclidean,
        sliding_sq_dist_grouped,
    )

    class _SBMModule(nn.Module):
        """Multi-scale channel-independent RBF shapelet predicates + linear head."""

        def __init__(
            self,
            n_channels,
            lengths,
            n_shapelets,
            n_classes,
            epsilon,
            temperature,
            normalise,
            strides,
        ):
            super().__init__()
            self.lengths = list(lengths)
            self.strides = list(strides)
            self.epsilon = float(epsilon)
            self.temperature = float(temperature)
            self.normalise = bool(normalise)
            self.shapelets = nn.ParameterList(
                [
                    nn.Parameter(torch.randn(n_channels, n_shapelets, length))
                    for length in self.lengths
                ]
            )
            n_predicates = n_channels * n_shapelets * len(self.lengths)
            self.head = nn.Linear(n_predicates, n_classes, bias=False)

        def predicates(self, x):
            """Existence probabilities p in (0, 1], shape (B, M * K * |L|)."""
            out = []
            for shapelets, length, stride in zip(
                self.shapelets, self.lengths, self.strides
            ):
                d2 = sliding_sq_dist_grouped(x, shapelets, stride)
                if self.normalise:
                    d2 = d2 / length
                p = torch.exp(-(self.epsilon**2) * d2)
                hard = p.amax(dim=-1)
                soft = (torch.softmax(p / self.temperature, dim=-1) * p).sum(-1)
                out.append((soft + (hard - soft).detach()).reshape(x.shape[0], -1))
            return torch.cat(out, dim=1)

        def forward(self, x):
            return self.head(self.predicates(x))

        def diversity_loss(self):
            """Eq. 4: mean pairwise exp(-||s_k1 - s_k2||) within each (m, l)."""
            total = 0.0
            n_groups = 0
            for shapelets in self.shapelets:
                n_channels, n_shapelets, _ = shapelets.shape
                if n_shapelets < 2:
                    continue
                sim = torch.exp(-pairwise_euclidean(shapelets))
                off_diag = sim.sum() - sim.diagonal(dim1=1, dim2=2).sum()
                total = total + off_diag
                n_groups += n_channels
            if n_groups == 0:
                return torch.zeros((), device=self.head.weight.device)
            n_shapelets = self.shapelets[0].shape[1]
            return total / (2.0 * n_shapelets * n_groups)

        def l1_loss(self):
            """Mean absolute head weight (see module notes on normalisation)."""
            return self.head.weight.abs().mean()

    def _gini_confidence(logits):
        """Eq. 5: (C * sum(q^2) - 1) / (C - 1) of q = softmax(logits), (B, 1)."""
        n_classes = logits.shape[1]
        q = torch.softmax(logits, dim=1)
        return (n_classes * (q * q).sum(1, keepdim=True) - 1.0) / (n_classes - 1.0)

    class _InterpGNModule(nn.Module):
        """SBM and FCN experts sharing the instance-normalised input."""

        def __init__(self, sbm, n_channels, n_classes):
            super().__init__()
            self.sbm = sbm
            self.fcn = FCNBody(n_channels)
            self.fcn_head = nn.Linear(self.fcn.out_channels, n_classes)

        def forward(self, x):
            x = instance_norm(x)
            r = self.sbm(x)
            z = self.fcn_head(self.fcn(x).mean(dim=-1))
            return r, z, _gini_confidence(r)


def shapelet_lengths(n_timepoints, length_ratios):
    """Shapelet lengths max(ceil(delta * T), 3), clamped to T, duplicates kept."""
    return [
        int(min(n_timepoints, max(math.ceil(r * n_timepoints), 3)))
        for r in length_ratios
    ]


def _strides(lengths, stride):
    if stride == "log":
        return [max(1, int(math.log(length))) for length in lengths]
    return [int(stride)] * len(lengths)


class SBMClassifier(_BaseTorchClassifier):
    """Shapelet Bottleneck Model: differentiable RBF shapelet predicates.

    Each channel gets ``n_shapelets`` univariate shapelets at every length in
    ``length_ratios`` (lengths ``max(ceil(delta * T), 3)``). A shapelet's predicate
    is ``max_t exp(-(epsilon * d)^2)`` over its sliding distance, and a bias-free
    linear layer maps predicates to class logits. The loss is cross-entropy plus
    ``lambda_div`` times the within-(channel, length) diversity loss (Eq. 4) and
    ``lambda_reg`` times the L1 norm of the head weights. Inputs are standardised
    per case and channel inside the network.

    Parameters
    ----------
    n_shapelets : int, default=10
        Shapelets per channel and length (K).
    length_ratios : tuple of float, default=(0.05, 0.1, 0.2, 0.3, 0.5, 0.8)
        Relative shapelet lengths.
    epsilon : float, default=1.0
        RBF steepness.
    lambda_div : float, default=0.1
        Diversity loss weight.
    lambda_reg : float, default=0.1
        Weight of the L1 penalty (mean absolute head weight) on the head.
    normalise_distance : bool, default=True
        Divide squared distances by the shapelet length (see module notes).
    temperature : float, default=0.1
        Softmax temperature for the straight-through gradient of the max.
    stride : int or "log", default=1
        Sliding stride; "log" uses ``max(1, int(log(l)))`` (Appendix A.3).
    n_epochs : int, default=500
    batch_size : int, default=32
    learning_rate : float, default=0.005
    checkpoint_mode, val_size, device, random_state, n_jobs, verbose
        See ``_BaseTorchClassifier``.

    References
    ----------
    Wen Y., Ma T., Luss R., Bhattacharjya D., Fokoue A. and Julius A. A.
    Shedding Light on Time Series Classification using Interpretability Gated
    Networks. ICLR 2025.
    """

    _tags = {
        "capability:multivariate": True,
        "algorithm_type": "shapelet",
    }

    def __init__(
        self,
        n_shapelets=10,
        length_ratios=(0.05, 0.1, 0.2, 0.3, 0.5, 0.8),
        epsilon=1.0,
        lambda_div=0.1,
        lambda_reg=0.1,
        normalise_distance=True,
        temperature=0.1,
        stride=1,
        n_epochs=500,
        batch_size=32,
        learning_rate=0.005,
        checkpoint_mode="best_train_loss",
        val_size=0.2,
        device="auto",
        random_state=None,
        n_jobs=1,
        verbose=False,
    ):
        self.n_shapelets = n_shapelets
        self.length_ratios = length_ratios
        self.epsilon = epsilon
        self.lambda_div = lambda_div
        self.lambda_reg = lambda_reg
        self.normalise_distance = normalise_distance
        self.temperature = temperature
        self.stride = stride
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

    def _make_sbm(self, X):
        self.lengths_ = shapelet_lengths(X.shape[2], self.length_ratios)
        return _SBMModule(
            n_channels=X.shape[1],
            lengths=self.lengths_,
            n_shapelets=self.n_shapelets,
            n_classes=self.n_classes_,
            epsilon=self.epsilon,
            temperature=self.temperature,
            normalise=self.normalise_distance,
            strides=_strides(self.lengths_, self.stride),
        )

    def _build_model(self, X, y):
        return self._make_sbm(X)

    def _sbm_loss(self, sbm, r, yb):
        return (
            F.cross_entropy(r, yb)
            + self.lambda_div * sbm.diversity_loss()
            + self.lambda_reg * sbm.l1_loss()
        )

    def _loss(self, model, xb, yb):
        return self._sbm_loss(model, model(instance_norm(xb)), yb)

    def _forward_logits(self, model, xb):
        return model(instance_norm(xb))

    def shapelets(self):
        """Return the learned shapelets as a list of (M, K, l) arrays, one per l."""
        return [s.detach().cpu().numpy().copy() for s in self._sbm().shapelets]

    def _sbm(self):
        return self.model_

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        return {
            "n_shapelets": 2,
            "length_ratios": (0.2, 0.5),
            "n_epochs": 2,
            "batch_size": 4,
            "device": "cpu",
        }


class InterpGNClassifier(SBMClassifier):
    """Interpretability Gated Network: SBM gated with an FCN expert.

    SBM logits ``r`` and FCN logits ``z`` are mixed as
    ``h = r * eta + z * (1 - eta)``, where ``eta`` is the modified Gini
    concentration of ``softmax(r)`` (Eq. 5). Training minimises
    ``beta * L_int + CE(h)`` (section 4.5). At prediction, cases with
    ``eta > gating_threshold`` use the SBM alone.

    Parameters
    ----------
    beta : float, default=1.0
        Weight of the SBM loss. Table 3 of the paper says "constant" without a
        value; 1.0 is an assumption.
    beta_schedule : {"constant", "cosine"}, default="constant"
        Constant, or cosine decay from ``beta`` to 0 over the epochs.
    gating_threshold : float, default=1.0
        Inference cut-off. 1.0 is the paper's default soft mixture (the FCN is
        never dropped); below 1.0, confident cases use the SBM only.
    All other parameters as ``SBMClassifier``.
    """

    _tags = {
        "capability:multivariate": True,
        "algorithm_type": "shapelet",
    }

    def __init__(
        self,
        n_shapelets=10,
        length_ratios=(0.05, 0.1, 0.2, 0.3, 0.5, 0.8),
        epsilon=1.0,
        lambda_div=0.1,
        lambda_reg=0.1,
        normalise_distance=True,
        temperature=0.1,
        stride=1,
        beta=1.0,
        beta_schedule="constant",
        gating_threshold=1.0,
        n_epochs=500,
        batch_size=32,
        learning_rate=0.005,
        checkpoint_mode="best_train_loss",
        val_size=0.2,
        device="auto",
        random_state=None,
        n_jobs=1,
        verbose=False,
    ):
        self.beta = beta
        self.beta_schedule = beta_schedule
        self.gating_threshold = gating_threshold
        super().__init__(
            n_shapelets=n_shapelets,
            length_ratios=length_ratios,
            epsilon=epsilon,
            lambda_div=lambda_div,
            lambda_reg=lambda_reg,
            normalise_distance=normalise_distance,
            temperature=temperature,
            stride=stride,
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
        if self.beta_schedule not in ("constant", "cosine"):
            raise ValueError(
                f"beta_schedule must be 'constant' or 'cosine', got "
                f"{self.beta_schedule!r}"
            )
        self._beta_now = float(self.beta)
        return _InterpGNModule(self._make_sbm(X), X.shape[1], self.n_classes_)

    def _on_epoch_start(self, model, epoch):
        if self.beta_schedule == "cosine":
            frac = epoch / max(1, int(self.n_epochs))
            self._beta_now = float(self.beta) * 0.5 * (1.0 + math.cos(math.pi * frac))
        else:
            self._beta_now = float(self.beta)

    def _loss(self, model, xb, yb):
        r, z, eta = model(xb)
        h = r * eta + z * (1.0 - eta)
        beta = getattr(self, "_beta_now", float(self.beta))
        return beta * self._sbm_loss(model.sbm, r, yb) + F.cross_entropy(h, yb)

    def _gate(self, eta):
        if self.gating_threshold < 1.0:
            eta = torch.where(eta > self.gating_threshold, torch.ones_like(eta), eta)
        return eta

    def _forward_logits(self, model, xb):
        r, z, eta = model(xb)
        eta = self._gate(eta)
        return r * eta + z * (1.0 - eta)

    def _sbm(self):
        return self.model_.sbm

    def predict_components(self, X):
        """Return SBM logits, FCN logits and gate values for ``X``.

        Returns
        -------
        r : np.ndarray (n_cases, n_classes)
        z : np.ndarray (n_cases, n_classes)
        eta : np.ndarray (n_cases,), before the inference cut-off.
        """
        self._check_is_fitted()
        X = np.asarray(self._preprocess_collection(X, store_metadata=False))
        X = X.astype(np.float32)
        parts = ([], [], [])
        with self._torch_context() as device:
            model = self.model_.to(device).eval()
            with torch.no_grad():
                for start in range(0, X.shape[0], self._predict_batch_size):
                    xb = torch.from_numpy(X[start : start + self._predict_batch_size])
                    for part, value in zip(parts, model(xb.to(device))):
                        part.append(value.cpu())
            model.to("cpu")
        r, z, eta = (torch.cat(p).double().numpy() for p in parts)
        return r, z, eta[:, 0]

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        return {
            "n_shapelets": 2,
            "length_ratios": (0.2, 0.5),
            "n_epochs": 2,
            "batch_size": 4,
            "device": "cpu",
        }
