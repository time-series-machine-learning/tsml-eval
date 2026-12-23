"""VQShape: frozen shape tokens with a linear classifier.

Wen, Ma, Weng, Nguyen and Julius, "Abstracted Shapes as Tokens", NeurIPS 2024.
Network code and weights are the authors' (github.com/YunshiWen/VQShape, commit
24fc5074, MIT licence), loaded from an external checkout. Each channel is resampled
to 512 points and encoded separately, giving 64 tokens (code, position, length,
offset, scale) or a histogram of code counts; the channels are concatenated.

The classifier follows ``benchmarks/mtsc.py``: a linear layer on scaled features,
Adam at 0.005, batches of 64, 100 epochs, over six weight decays and four dropout
rates. That script's default picks the setting and the best epoch on the test set. Here
the setting comes from five-fold cross-validation on the training data and the last
epoch is kept.
"""

__maintainer__ = []
__all__ = ["VQShapeClassifier"]

import itertools
import warnings

import numpy as np

from tsml_eval._wip.deep_shapelets._base import _BaseTorchClassifier
from tsml_eval._wip.shape_foundation._external import external_root, load_vqshape_class

WEIGHT_DECAYS = (0.0, 0.01, 0.1, 1.0, 10.0, 100.0)
DROPOUTS = (0.0, 0.2, 0.5, 0.8)


class VQShapeClassifier(_BaseTorchClassifier):
    """VQShape features with a cross-validated linear classifier.

    Parameters
    ----------
    features : {"token", "histogram"}, default="token"
    checkpoint : str, default="uea_dim512_codebook512"
        The paper's main model.
    n_epochs : int, default=100
        Epochs for the linear classifier.
    batch_size : int or None, default=None
        ``None`` uses 64.
    learning_rate : float, default=0.005
    encode_batch_size : int, default=1024
        Number of channels encoded at once.
    model_dir : str or None, default=None
        Folder with the ``vqshape`` checkout; ``None`` reads ``SHAPE_FM_DIR``.
    device, random_state, n_jobs, verbose
        See ``_BaseTorchClassifier``.
    """

    def __init__(
        self,
        features="token",
        checkpoint="uea_dim512_codebook512",
        n_epochs=100,
        batch_size=None,
        learning_rate=0.005,
        encode_batch_size=1024,
        model_dir=None,
        device="auto",
        random_state=None,
        n_jobs=1,
        verbose=False,
    ):
        self.features = features
        self.checkpoint = checkpoint
        self.encode_batch_size = encode_batch_size
        self.model_dir = model_dir
        super().__init__(
            n_epochs=n_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            device=device,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
        )

    # -------------------------------------------------------------- features
    def _load_model(self):
        import torch

        root = external_root(self.model_dir)
        path = root / "vqshape" / "checkpoints" / self.checkpoint / "VQShape.ckpt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        h = saved["hyper_parameters"]
        model = load_vqshape_class(root)(
            len_input=h["normalize_length"],
            dim_embedding=h["dim_embedding"],
            patch_size=h["patch_size"],
            num_patch=h["num_patch"],
            num_token=h["num_token"],
            num_enc_head=h["num_transformer_enc_heads"],
            num_enc_layer=h["num_transformer_enc_layers"],
            num_tokenizer_head=h["num_tokenizer_heads"],
            num_tokenizer_layer=h["num_tokenizer_layers"],
            num_dec_head=h["num_transformer_dec_heads"],
            num_dec_layer=h["num_transformer_dec_layers"],
            len_s=h["len_s"],
            s_smooth_factor=h["s_smooth_factor"],
            num_code=h["num_code"],
            dim_code=h["dim_code"],
            codebook_type=h["codebook_type"],
            mask_ratio=h["mask_ratio"],
        )
        state = saved["state_dict"]
        model.load_state_dict({k.removeprefix("model."): v for k, v in state.items()})
        self._skip_reconstruction(model)
        return model.eval()

    @staticmethod
    def _skip_reconstruction(model):
        """Drop the two decoders: they draw shapes and do not affect the features."""
        import torch
        from torch import nn

        class _NoSeries(nn.Module):
            def forward(self, x):
                return x.new_zeros(x.shape[0], 1), None

        class _NoShapes(nn.Module):
            def forward(self, z):
                return torch.zeros_like(z[..., :1]), None, None

        model.decoder = _NoSeries()
        model.shape_decoder = _NoShapes()

    def _encode(self, X, device):
        """Return features of shape (n_cases, n_channels * features per channel)."""
        import torch

        if self.features not in ("token", "histogram"):
            raise ValueError(f"features must be token or histogram: {self.features}")
        n_cases, n_channels, n_timepoints = X.shape
        model = self._load_model().to(device)
        series = X.reshape(n_cases * n_channels, 1, n_timepoints)
        out = []
        with torch.no_grad():
            for start in range(0, len(series), int(self.encode_batch_size)):
                xb = series[start : start + int(self.encode_batch_size)]
                xb = torch.from_numpy(xb).to(device)
                xb = torch.nn.functional.interpolate(xb, 512, mode="linear")
                found = model(xb.squeeze(1), mode="tokenize")[0][self.features]
                out.append(found.reshape(len(xb), -1).float().cpu())
        return torch.cat(out).numpy().reshape(n_cases, -1)

    def _scale(self, F, fit=False):
        """Standardise tokens; scale histograms to 0 to 1 (as the authors do)."""
        if fit:
            if self.features == "token":
                self._shift, scale = F.mean(axis=0), F.std(axis=0)
            else:
                self._shift = F.min(axis=0)
                scale = F.max(axis=0) - self._shift
            self._scale_ = np.where(scale < 1e-8, 1.0, scale)
        return ((F - self._shift) / self._scale_).astype(np.float32)

    # ------------------------------------------------------------ classifier
    def _fit_heads(self, F, y, settings, seed, device):
        """Train one linear layer per (weight decay, dropout) setting, in parallel.

        Gradients of the summed loss are independent across settings and Adam works
        element by element, so this equals training each setting on its own with
        the same batches.
        """
        import torch

        n_cases, n_features = F.shape
        n_classes, n_settings = len(self.classes_), len(settings)
        generator = torch.Generator(device=device).manual_seed(seed)
        order_generator = torch.Generator().manual_seed(seed)
        bound = 1.0 / np.sqrt(n_features)  # nn.Linear's default start
        shapes = [(n_settings, n_features, n_classes), (n_settings, 1, n_classes)]
        W, b = (
            (torch.rand(s, device=device, generator=generator) * 2 - 1) * bound
            for s in shapes
        )
        W.requires_grad_(True)
        b.requires_grad_(True)
        decay = torch.tensor([s[0] for s in settings], device=device).float()
        keep = 1 - torch.tensor([s[1] for s in settings], device=device).float()
        decay, keep = decay.view(-1, 1, 1), keep.view(-1, 1, 1)
        optimiser = torch.optim.Adam([W, b], lr=self.learning_rate)
        F, y = torch.from_numpy(F).to(device), torch.from_numpy(y).to(device)
        size = 64 if self.batch_size is None else int(self.batch_size)
        any_dropout = bool((keep < 1).any())
        for _ in range(int(self.n_epochs)):
            for batch in torch.randperm(n_cases, generator=order_generator).split(size):
                batch = batch.to(device)
                xb = F[batch].expand(n_settings, -1, -1)
                if any_dropout:
                    u = torch.rand(xb.shape, device=device, generator=generator)
                    xb = xb * (u < keep) / keep
                logits = torch.bmm(xb, W) + b
                target = y[batch].repeat(n_settings)
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, n_classes), target, reduction="sum"
                ) / len(batch)
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                W.grad += decay * W.detach()
                b.grad += decay * b.detach()
                optimiser.step()
        return W.detach(), b.detach()

    def _choose(self, F, y, settings, seed, device):
        """Pick the setting with the best cross-validated accuracy, then log loss."""
        import torch
        from sklearn.model_selection import StratifiedKFold

        n_folds = min(5, int(np.bincount(y).max()), len(y))
        if n_folds < 2:
            return settings.index((0.0, 0.0))
        correct, log_loss = np.zeros(len(settings)), np.zeros(len(settings))
        folds = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # classes below five cases
            splits = list(folds.split(F, y))
        for train, val in splits:
            W, b = self._fit_heads(
                self._scale(F[train], fit=True), y[train], settings, seed, device
            )
            xb = torch.from_numpy(self._scale(F[val])).to(device)
            truth = torch.from_numpy(y[val]).to(device)
            for i in range(len(settings)):
                logp = torch.log_softmax(xb @ W[i] + b[i], dim=1)
                correct[i] += float((logp.argmax(dim=1) == truth).sum())
                log_loss[i] -= float(logp[torch.arange(len(val)), truth].sum())
        return min(range(len(settings)), key=lambda i: (-correct[i], log_loss[i]))

    def _fit_torch(self, X, y, device):
        F = self._encode(X, device)
        settings = list(itertools.product(WEIGHT_DECAYS, DROPOUTS))
        seed = self._seed
        best = settings[self._choose(F, y, settings, seed, device)]
        self.weight_decay_, self.dropout_ = best
        W, b = self._fit_heads(self._scale(F, fit=True), y, [best], seed, device)
        self.coef_ = W[0].cpu().numpy().astype(np.float64)
        self.intercept_ = b[0].cpu().numpy().astype(np.float64)

    def _predict_proba_torch(self, X, device):
        from tsml_eval._wip.deep_shapelets._base import _softmax

        F = self._scale(self._encode(X, device)).astype(np.float64)
        return _softmax(F @ self.coef_ + self.intercept_)

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        return {"n_epochs": 2, "device": "cpu"}
