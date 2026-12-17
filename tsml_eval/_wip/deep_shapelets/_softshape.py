"""SoftShape: soft sparse shapes for univariate time series classification.

Clean-room PyTorch port from Liu, Luo, Li, Eldele, Wu and Ma, "Learning Soft
Sparse Shapes for Efficient Time-Series Classification", ICML 2025 (sections 4.1
to 4.4, Algorithm 1, Appendix A.3).

Overlapping shape embeddings from a strided 1D convolution get learnable
positional embeddings and a LayerNorm. A MIL attention head (tanh then sigmoid,
d_attn = 8) scores every shape; after the warm-up the top ``keep_ratio`` shapes
are scaled by their scores and the rest are merged into one fused shape. Each
Soft Shape Learning Block adds a top-k mixture of class-count GeLU experts
(intra-shape) and a three-branch 1D Inception module over the shape sequence
(inter-shape) to its input, then applies GeLU. Logits come from conjunctive
pooling: the mean over shapes of attention times a linear classifier.

Notes and deviations:

* the shape length ``m`` is fixed (8, the paper's Fixed-8 variant) rather than
  chosen per dataset on validation data, and is clamped for short series;
* the embedding width d and the Inception kernel sizes are not given in the
  paper (128 and (3, 5, 7) here);
* with top-1 routing the renormalised gate (Eq. 9) is always 1, so the router
  learns only through the importance loss; the load loss counts assignments
  and passes no gradient;
* the residual connection of section 4.3.1 is the block input term of
  S_out = S + S_intra + S_inter;
* the attention head and block are shared across depths (Algorithm 1);
* checkpoints are taken only after the warm-up, because sparsification changes
  the forward pass.
"""

__maintainer__ = []
__all__ = ["SoftShapeClassifier"]

import math

import numpy as np
from aeon.utils.validation._dependencies import _check_soft_dependencies

from tsml_eval._wip.deep_shapelets._base import _BaseTorchClassifier, znormalise

if _check_soft_dependencies("torch", severity="none"):
    import torch
    import torch.nn.functional as F
    from torch import nn

    def _cv_squared(values, eps=1e-10):
        """Squared coefficient of variation (Shazeer et al. 2017)."""
        if values.numel() <= 1:
            return values.new_zeros(())
        return values.float().var(unbiased=False) / (values.float().mean() ** 2 + eps)

    class _AttentionHead(nn.Module):
        """MIL attention: sigmoid(W2 tanh(W1 s + b1) + b2), shape (B, N)."""

        def __init__(self, d_model, d_attn):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d_model, d_attn), nn.Tanh(), nn.Linear(d_attn, 1)
            )

        def forward(self, s):
            return torch.sigmoid(self.net(s)).squeeze(-1)

    class _MoE(nn.Module):
        """Top-k router over single-layer GeLU experts (Eqs. 6 to 11)."""

        def __init__(self, d_model, n_experts, top_k):
            super().__init__()
            self.router = nn.Linear(d_model, n_experts)
            self.experts = nn.ModuleList(
                [nn.Linear(d_model, d_model) for _ in range(n_experts)]
            )
            self.top_k = min(top_k, n_experts)

        def forward(self, s):
            tokens = s.reshape(-1, s.shape[-1])
            probs = torch.softmax(self.router(tokens), dim=-1)
            top_vals, top_idx = probs.topk(self.top_k, dim=-1)
            gate_g = torch.zeros_like(probs).scatter(-1, top_idx, top_vals)
            weights = torch.softmax(top_vals, dim=-1)
            out = torch.zeros_like(tokens)
            for e, expert in enumerate(self.experts):
                chosen = top_idx == e
                rows = chosen.any(dim=-1)
                if not rows.any():
                    continue
                w = (weights * chosen).sum(dim=-1, keepdim=True)[rows]
                out[rows] = out[rows] + w * F.gelu(expert(tokens[rows]))
            importance = gate_g.sum(dim=0)
            load = F.one_hot(top_idx, probs.shape[-1]).sum(dim=(0, 1))
            aux = _cv_squared(importance) + _cv_squared(load.detach())
            return out.reshape(s.shape), aux

    class _Inception(nn.Module):
        """Three parallel conv branches over the shape axis, merged by 1x1 conv.

        No batch normalisation: with batch size 1 and one shape it cannot train.
        """

        def __init__(self, d_model, kernels):
            super().__init__()
            self.branches = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv1d(d_model, d_model, k, padding=k // 2), nn.GELU()
                    )
                    for k in kernels
                ]
            )
            self.merge = nn.Conv1d(d_model * len(kernels), d_model, 1)

        def forward(self, s):
            q = s.transpose(1, 2)
            n = q.shape[-1]
            out = torch.cat([b(q)[..., :n] for b in self.branches], dim=1)
            return self.merge(out).transpose(1, 2)

    class _SoftShapeNet(nn.Module):
        def __init__(
            self,
            n_timepoints,
            shape_length,
            stride,
            d_model,
            depth,
            keep_ratio,
            d_attn,
            n_experts,
            top_k,
            n_classes,
            kernels,
        ):
            super().__init__()
            self.embed = nn.Conv1d(1, d_model, shape_length, stride=stride)
            n_shapes = (n_timepoints - shape_length) // stride + 1
            self.pos = nn.Parameter(torch.zeros(1, n_shapes, d_model))
            nn.init.trunc_normal_(self.pos, std=0.02)
            self.embed_norm = nn.LayerNorm(d_model)
            self.attention = _AttentionHead(d_model, d_attn)
            self.block_norm = nn.LayerNorm(d_model)
            self.moe = _MoE(d_model, n_experts, top_k)
            self.inception = _Inception(d_model, kernels)
            self.classifier = nn.Linear(d_model, n_classes)
            self.depth = depth
            self.keep_ratio = keep_ratio
            self.sparse = False

        def sparsify(self, s):
            """Eqs. 3 to 5: scale the top shapes, fuse the rest into one."""
            n = s.shape[1]
            if n <= 1:
                return s
            alpha = self.attention(s)
            keep = int(min(n - 1, max(1, math.floor(self.keep_ratio * n))))
            top = alpha.topk(keep, dim=1).indices.sort(dim=1).values
            mask = torch.zeros_like(alpha, dtype=torch.bool).scatter(1, top, True)
            scaled = alpha[..., None] * s
            kept = scaled.gather(1, top[..., None].expand(-1, -1, s.shape[-1]))
            fused = (scaled * (~mask)[..., None]).sum(dim=1, keepdim=True)
            return torch.cat([kept, fused], dim=1)

        def forward(self, x):
            s = self.embed(x).transpose(1, 2) + self.pos
            s = self.embed_norm(s)
            aux = s.new_zeros(())
            for _ in range(self.depth):
                if self.sparse:
                    s = self.sparsify(s)
                normed = self.block_norm(s)
                intra, block_aux = self.moe(normed)
                s = F.gelu(s + intra + self.inception(normed))
                aux = aux + block_aux
            alpha = self.attention(s)
            logits = (alpha[..., None] * self.classifier(s)).mean(dim=1)
            return logits, aux


def softshape_geometry(n_timepoints, shape_length, stride):
    """Clamp shape length and stride so at least one shape fits."""
    length = int(max(1, min(int(shape_length), n_timepoints)))
    step = int(max(1, min(int(stride), max(1, length - 1))))
    return length, step


class SoftShapeClassifier(_BaseTorchClassifier):
    """SoftShape: soft sparse shapes with MoE and Inception blocks (univariate).

    Parameters
    ----------
    shape_length : int, default=8
        Shape (patch) length m, clamped to the series length.
    stride : int, default=4
        Stride q between shapes, clamped below the shape length.
    d_model : int, default=128
        Shape embedding width d.
    depth : int, default=2
        Number of Soft Shape Learning Blocks L.
    keep_ratio : float, default=0.5
        Fraction eta of shapes kept after sparsification.
    d_attn : int, default=8
        Attention head width.
    top_k : int, default=1
        Experts activated per shape.
    n_experts : int or None, default=None
        Number of experts; None uses the number of classes.
    lambda_moe : float, default=0.001
        Weight of the importance and load balancing losses.
    inception_kernels : tuple of int, default=(3, 5, 7)
        Kernel sizes of the shared Inception expert.
    warmup_epochs : int, default=150
        Epochs before sparsification starts.
    n_epochs : int, default=500
    batch_size : int or None, default=None
        None uses ``min(16, n_cases // 10)``, at least 1.
    learning_rate : float, default=0.001
    checkpoint_mode, val_size, device, random_state, n_jobs, verbose
        See ``_BaseTorchClassifier``. Checkpoints are only taken after the warm-up
        (or at any epoch if ``n_epochs <= warmup_epochs``, in which case
        sparsification never starts).

    References
    ----------
    Liu Z., Luo Y., Li B., Eldele E., Wu M. and Ma Q. Learning Soft Sparse Shapes
    for Efficient Time-Series Classification. ICML 2025.
    """

    _tags = {
        "capability:multivariate": False,
        "algorithm_type": "deeplearning",
    }

    def __init__(
        self,
        shape_length=8,
        stride=4,
        d_model=128,
        depth=2,
        keep_ratio=0.5,
        d_attn=8,
        top_k=1,
        n_experts=None,
        lambda_moe=0.001,
        inception_kernels=(3, 5, 7),
        warmup_epochs=150,
        n_epochs=500,
        batch_size=None,
        learning_rate=0.001,
        checkpoint_mode="best_train_loss",
        val_size=0.2,
        device="auto",
        random_state=None,
        n_jobs=1,
        verbose=False,
    ):
        self.shape_length = shape_length
        self.stride = stride
        self.d_model = d_model
        self.depth = depth
        self.keep_ratio = keep_ratio
        self.d_attn = d_attn
        self.top_k = top_k
        self.n_experts = n_experts
        self.lambda_moe = lambda_moe
        self.inception_kernels = inception_kernels
        self.warmup_epochs = warmup_epochs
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

    def _uses_sparsity(self):
        return int(self.n_epochs) > int(self.warmup_epochs)

    def _build_model(self, X, y):
        if not 0 < self.keep_ratio <= 1:
            raise ValueError(f"keep_ratio must be in (0, 1], got {self.keep_ratio}")
        self.shape_length_, self.stride_ = softshape_geometry(
            X.shape[2], self.shape_length, self.stride
        )
        n_experts = self.n_classes_ if self.n_experts is None else int(self.n_experts)
        return _SoftShapeNet(
            n_timepoints=X.shape[2],
            shape_length=self.shape_length_,
            stride=self.stride_,
            d_model=int(self.d_model),
            depth=int(self.depth),
            keep_ratio=float(self.keep_ratio),
            d_attn=int(self.d_attn),
            n_experts=max(1, n_experts),
            top_k=int(self.top_k),
            n_classes=self.n_classes_,
            kernels=tuple(int(k) for k in self.inception_kernels),
        )

    def _on_epoch_start(self, model, epoch):
        model.sparse = self._uses_sparsity() and epoch >= int(self.warmup_epochs)

    def _checkpoint_allowed(self, epoch):
        return not self._uses_sparsity() or epoch >= int(self.warmup_epochs)

    def _loss(self, model, xb, yb):
        logits, aux = model(xb)
        return F.cross_entropy(logits, yb) + self.lambda_moe * aux

    def _forward_logits(self, model, xb):
        return model(xb)[0]

    def _fit_torch(self, X, y, device):
        super()._fit_torch(znormalise(X), y, device)
        self.model_.sparse = self._uses_sparsity()

    def _predict_proba_torch(self, X, device):
        return super()._predict_proba_torch(znormalise(X), device)

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        return {
            "d_model": 8,
            "warmup_epochs": 1,
            "n_epochs": 2,
            "batch_size": 4,
            "device": "cpu",
        }
