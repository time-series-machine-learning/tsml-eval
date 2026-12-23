"""UniShape: fine-tuned shape-aware foundation model (univariate).

Liu, Wang, Li, Zheng, Eldele, Wu and Ma, "A Unified Shape-Aware Foundation Model for
Time Series Classification", AAAI 2026. Network code and weights are the authors'
(github.com/qianlima-lab/UniShape, commit 78d32659), loaded from an external
checkout. The training loop follows ``unishape_finetune.py``: an ensemble of five
copies, each with a new classification layer, AdamW at 0.001 with weight decay 0.05,
300 epochs, and the epoch with the lowest training loss in evaluation mode.

Differences from the authors' script, all needed for a fair or safe run:

* the script reads window size and batch size for each UCR problem from a table with
  no stated selection rule. Here they are the script's defaults for every problem:
  the smallest window (4) and a batch of 512, reduced for long series so that
  attention fits in memory;
* the script passes test labels to ``forward``, which moves the class prototypes used
  in later training. Here prediction passes dummy labels and restores the prototypes;
* cases are shuffled every epoch (the script keeps file order).
"""

__maintainer__ = []
__all__ = ["UniShapeClassifier"]

import contextlib
import types

import numpy as np

from tsml_eval._wip.deep_shapelets._base import _BaseTorchClassifier, n_batches_for
from tsml_eval._wip.shape_foundation._external import (
    external_root,
    load_unishape_class,
)

# parameters that the authors' loader also leaves untrained
_NEW = ("fc.", "class_proto_centers", "transformer_enc.pos_encoder.pe")


class UniShapeClassifier(_BaseTorchClassifier):
    """Fine-tuned UniShape ensemble.

    Parameters
    ----------
    n_epochs : int, default=300
    batch_size : int or None, default=None
        ``None`` uses 512, reduced so batch size times squared token count stays
        below ``2 ** 25``.
    learning_rate : float, default=0.001
    scale_len : int, default=5
        Window: 1 to 5 for 64, 32, 16, 8 and 4 points.
    n_models : int, default=5
        Ensemble size.
    pretrained : bool, default=True
        False trains the same network from scratch, as a control.
    model_dir : str or None, default=None
        Folder with the ``unishape`` checkout; ``None`` reads ``SHAPE_FM_DIR``.
    device, random_state, n_jobs, verbose
        See ``_BaseTorchClassifier``.
    """

    _tags = {"capability:multivariate": False}

    def __init__(
        self,
        n_epochs=300,
        batch_size=None,
        learning_rate=0.001,
        scale_len=5,
        n_models=5,
        pretrained=True,
        model_dir=None,
        device="auto",
        random_state=None,
        n_jobs=1,
        verbose=False,
    ):
        self.scale_len = scale_len
        self.n_models = n_models
        self.pretrained = pretrained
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

    def _geometry(self, n_timepoints):
        """Return (window, stride, number of windows)."""
        if self.scale_len not in (1, 2, 3, 4, 5):
            raise ValueError(f"scale_len must be 1 to 5, got {self.scale_len}")
        window = (64, 32, 16, 8, 4)[self.scale_len - 1]
        stride = 2 if n_timepoints < 64 else 4
        n_windows = (n_timepoints - window) // stride + 1
        if n_windows < 2:
            raise ValueError(
                f"Series of length {n_timepoints} are too short for window {window}"
            )
        return window, stride, n_windows

    def _batch(self, n_cases, n_timepoints):
        if self.batch_size is not None:
            return max(2, min(int(self.batch_size), n_cases))
        tokens = self._geometry(n_timepoints)[2] + 1
        return max(2, min(512, n_cases, 2**25 // tokens**2))

    def _new_model(self, n_timepoints, n_classes, state):
        import torch

        cls = load_unishape_class(external_root(self.model_dir))
        original = torch.Tensor.cuda
        # the class token is created with .cuda(); the model is moved to its device later
        torch.Tensor.cuda = lambda tensor, *args, **kwargs: tensor
        try:
            model = cls(
                config=types.SimpleNamespace(),
                series_size=n_timepoints,
                in_channels=128,
                window_emb_dim=128,
                out_channels=n_classes,
                shape_ratio=0.6,
                scale_len=self.scale_len,
                shape_alpha=0.01,
            )
        finally:
            torch.Tensor.cuda = original
        if state is not None:
            result = model.load_state_dict(state, strict=False)
            missed = [k for k in result.missing_keys if not k.startswith(_NEW)]
            if missed or result.unexpected_keys:
                raise RuntimeError(f"Checkpoint does not fit the model: {result}")
        return model

    def _pretrained_state(self):
        import torch

        path = (
            external_root(self.model_dir)
            / "unishape/pretrained_model_ckpt/unishape_checkpoint_finetune.pth"
        )
        full = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
        prefix = "backbone."
        state = {k[len(prefix) :]: v for k, v in full.items() if k.startswith(prefix)}
        return {k: v for k, v in state.items() if not k.startswith(_NEW)}

    def _fit_torch(self, X, y, device):
        import torch

        n_cases, _, n_timepoints = X.shape
        n_classes = len(self.classes_)
        self._geometry(n_timepoints)
        state = self._pretrained_state() if self.pretrained else None
        models = [
            self._new_model(n_timepoints, n_classes, state).to(device)
            for _ in range(self.n_models)
        ]
        optimisers = [
            torch.optim.AdamW(m.parameters(), lr=self.learning_rate, weight_decay=0.05)
            for m in models
        ]
        X_train = torch.from_numpy(X).to(device)
        y_train = torch.from_numpy(y).to(device)
        self.batch_size_ = self._batch(n_cases, n_timepoints)
        n_batches = n_batches_for(n_cases, self.batch_size_, min_batch=2)
        seed = int(torch.randint(0, np.iinfo(np.int32).max, (1,)).item())
        generator = torch.Generator().manual_seed(seed)

        best, best_states, best_epoch, history = np.inf, None, -1, []
        for epoch in range(int(self.n_epochs)):
            for model, optimiser in zip(models, optimisers):
                model.train()
                order = torch.randperm(n_cases, generator=generator).to(device)
                for batch in torch.tensor_split(order, n_batches):
                    optimiser.zero_grad(set_to_none=True)
                    _, loss = model(X_train[batch], y_train[batch])
                    loss.backward()
                    optimiser.step()
            total = 0.0
            with torch.no_grad():
                for model in models:
                    model.eval()
                    with _fixed_prototypes(model):
                        for batch in torch.tensor_split(
                            torch.arange(n_cases, device=device), n_batches
                        ):
                            loss = model(X_train[batch], y_train[batch])[1]
                            total += float(loss) * len(batch)
            total /= n_cases * len(models)
            history.append(total)
            if total < best:
                best, best_epoch = total, epoch
                best_states = [
                    {k: v.detach().clone() for k, v in m.state_dict().items()}
                    for m in models
                ]
            if self.verbose and epoch % max(1, int(self.n_epochs) // 10) == 0:
                print(f"epoch {epoch}: training loss {total:.5f}")
        if best_states is not None:
            for model, best_state in zip(models, best_states):
                model.load_state_dict(best_state)
        self.models_ = [m.to("cpu").eval() for m in models]
        self._set_training_info(
            {
                "checkpoint_mode": "best_train_loss",
                "best_epoch": best_epoch,
                "n_epochs_run": int(self.n_epochs),
                "loss_history": history,
            }
        )

    def _predict_proba_torch(self, X, device):
        import torch

        n_cases = X.shape[0]
        step = self._batch(max(n_cases, 2), X.shape[2])
        total = np.zeros((n_cases, len(self.classes_)))
        with torch.no_grad():
            for model in self.models_:
                model.to(device).eval()
                with _fixed_prototypes(model):
                    for start in range(0, n_cases, step):
                        xb = torch.from_numpy(X[start : start + step]).to(device)
                        size = len(xb)
                        if size == 1:  # the network squeezes away a batch of one
                            xb = xb.repeat(2, 1, 1)
                        dummy = torch.zeros(len(xb), dtype=torch.long, device=device)
                        logits = model(xb, dummy)[0][:size].double()
                        proba = torch.softmax(logits, dim=1).cpu().numpy()
                        total[start : start + size] += proba
                model.to("cpu")
        return total / total.sum(axis=1, keepdims=True)

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        return {"n_epochs": 2, "n_models": 1, "device": "cpu"}


@contextlib.contextmanager
def _fixed_prototypes(model):
    """Undo the prototype update that ``forward`` makes even in evaluation mode."""
    saved = model.class_proto_centers.data.clone()
    try:
        yield
    finally:
        model.class_proto_centers.data = saved
