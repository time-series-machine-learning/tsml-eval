"""PyTorch building blocks shared by the deep shapelet classifiers.

Sliding distances use the expansion ||x - s||^2 = ||x||^2 + ||s||^2 - 2 <x, s>
with ``conv1d`` for the cross term and the window energy, so memory grows with
the output size O(T * K) rather than the O(T * l) of an ``unfold`` (InterpGN
Appendix A.3; ShapeConv Theorem 3.1).
"""

__maintainer__ = []

from aeon.utils.validation._dependencies import _check_soft_dependencies

if _check_soft_dependencies("torch", severity="none"):
    import math

    import torch
    import torch.nn.functional as F
    from torch import nn

    def instance_norm(x, eps=1e-5):
        """Per-case, per-channel standardisation over time (no affine)."""
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + eps)

    def sliding_sq_dist_grouped(x, shapelets, stride=1):
        """Squared Euclidean distance of univariate shapelets per channel.

        Parameters
        ----------
        x : Tensor (B, M, T)
        shapelets : Tensor (M, K, l), shapelet k of channel m slides over channel m.
        stride : int

        Returns
        -------
        Tensor (B, M, K, T') with T' = (T - l) // stride + 1, clamped at zero.
        """
        n_cases = x.shape[0]
        n_channels, n_shapelets, length = shapelets.shape
        weight = shapelets.reshape(n_channels * n_shapelets, 1, length)
        cross = F.conv1d(x, weight, stride=stride, groups=n_channels)
        ones = x.new_ones(n_channels, 1, length)
        energy = F.conv1d(x * x, ones, stride=stride, groups=n_channels)
        norms = (shapelets * shapelets).sum(-1)
        dist = (
            energy.reshape(n_cases, n_channels, 1, -1)
            + norms.reshape(1, n_channels, n_shapelets, 1)
            - 2.0 * cross.reshape(n_cases, n_channels, n_shapelets, -1)
        )
        return dist.clamp_min(0.0)

    def sliding_sq_dist_joint(x, shapelets, stride=1):
        """Squared Euclidean distance of multivariate shapelets over all channels.

        Parameters
        ----------
        x : Tensor (B, D, T)
        shapelets : Tensor (V, D, L)

        Returns
        -------
        Tensor (B, V, T'), the squared distance summed over channels.
        """
        n_channels, length = shapelets.shape[1], shapelets.shape[2]
        cross = F.conv1d(x, shapelets, stride=stride)
        ones = x.new_ones(1, n_channels, length)
        energy = F.conv1d(x * x, ones, stride=stride)
        norms = (shapelets * shapelets).sum(dim=(1, 2)).reshape(1, -1, 1)
        return (energy + norms - 2.0 * cross).clamp_min(0.0)

    def pairwise_euclidean(S):
        """Pairwise Euclidean distances within groups, (G, K, l) -> (G, K, K).

        The squared distance is clamped before the square root so the diagonal
        (zero distance) has a finite, zero gradient.
        """
        sq = (S * S).sum(-1)
        d2 = sq[:, :, None] + sq[:, None, :] - 2.0 * S @ S.transpose(1, 2)
        return d2.clamp_min(1e-12).sqrt()

    def sinusoidal_encoding(length, d_model, device=None):
        """Fixed sine/cosine positional encoding (Vaswani et al. 2017), (T, d)."""
        position = torch.arange(1, length + 1, device=device, dtype=torch.float32)
        div = torch.exp(
            torch.arange(0, d_model, 2, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(length, d_model, device=device)
        pe[:, 0::2] = torch.sin(position[:, None] * div)
        pe[:, 1::2] = torch.cos(position[:, None] * div[: d_model // 2])
        return pe

    class SameConv1d(nn.Module):
        """Conv1d with 'same' output length and zero or replicate padding.

        Even kernels pad one more on the right, as Keras 'same' does.
        """

        def __init__(
            self, in_channels, out_channels, kernel_size, padding_mode, bias=True
        ):
            super().__init__()
            self.left = (kernel_size - 1) // 2
            self.right = kernel_size - 1 - self.left
            self.mode = "replicate" if padding_mode == "replicate" else "constant"
            self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, bias=bias)

        def forward(self, x):
            if self.left or self.right:
                x = F.pad(x, (self.left, self.right), mode=self.mode)
            return self.conv(x)

    class FCNBody(nn.Module):
        """FCN feature extractor (Wang et al. 2017) without the GAP/linear head.

        Three Conv-BN-ReLU blocks (128, 256, 128 filters; kernels 8, 5, 3) with
        'same' padding. Output (B, 128, T).
        """

        def __init__(
            self,
            in_channels,
            filters=(128, 256, 128),
            kernels=(8, 5, 3),
            padding_mode="zeros",
        ):
            super().__init__()
            layers = []
            prev = in_channels
            for n_filters, kernel in zip(filters, kernels):
                layers += [
                    SameConv1d(prev, n_filters, kernel, padding_mode),
                    nn.BatchNorm1d(n_filters),
                    nn.ReLU(),
                ]
                prev = n_filters
            self.net = nn.Sequential(*layers)
            self.out_channels = prev

        def forward(self, x):
            return self.net(x)
