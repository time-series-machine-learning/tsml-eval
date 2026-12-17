"""Shared PyTorch base class for the deep shapelet classifiers.

Handles the parts every estimator in this package shares: label encoding through
aeon's class dictionary, seeding, device and thread handling, the training loop
with a train-only checkpoint rule, and batched prediction. Test data is never
seen by ``fit``.
"""

__maintainer__ = []
__all__ = ["_BaseTorchClassifier", "default_batch_size", "znormalise"]

import contextlib
import math

import numpy as np
from aeon.classification.base import BaseClassifier
from aeon.utils.validation import check_n_jobs
from sklearn.utils import check_random_state
from threadpoolctl import threadpool_limits

CHECKPOINT_MODES = ("best_train_loss", "val_split", "last")
DEVICES = ("auto", "cpu", "cuda")


def default_batch_size(n_cases, cap=16):
    """Return ``min(cap, n_cases // 10)``, at least 1 (Wang et al. 2017)."""
    return int(max(1, min(cap, n_cases // 10)))


def znormalise(X, axis=-1):
    """Z-normalise along ``axis``; constant series become zero."""
    mean = X.mean(axis=axis, keepdims=True)
    std = X.std(axis=axis, keepdims=True)
    return ((X - mean) / np.where(std < 1e-8, 1.0, std)).astype(np.float32)


def n_batches_for(n_cases, batch_size, min_batch=1):
    """Number of near-equal batches so no batch exceeds ``batch_size``.

    Batches are made with ``torch.tensor_split``, so sizes differ by at most one
    and a lone single-case batch at the end cannot occur unless every batch has
    one case. ``min_batch`` caps the count so each batch has at least that many.
    """
    n_batches = max(1, math.ceil(n_cases / batch_size))
    if min_batch > 1:
        n_batches = max(1, min(n_batches, n_cases // min_batch))
    return n_batches


class _BaseTorchClassifier(BaseClassifier):
    """Base for PyTorch classifiers on equal-length numpy3D collections.

    Subclasses implement ``_build_model``, ``_loss`` and ``_forward_logits``,
    and may override ``_fit_torch`` (ensembles, non-neural heads),
    ``_on_epoch_start`` and ``_checkpoint_allowed``.

    Parameters
    ----------
    n_epochs : int
        Number of training epochs.
    batch_size : int or None
        Training batch size. ``None`` uses the estimator's default rule.
    learning_rate : float
        Optimiser learning rate.
    checkpoint_mode : {"best_train_loss", "val_split", "last"}
        Which weights to keep. ``"best_train_loss"`` keeps the epoch with the lowest
        mean training objective (as aeon's Keras classifiers and MILLET do).
        ``"val_split"`` holds out a stratified ``val_size`` part of the *training*
        data and keeps the epoch with the lowest loss on it; the model is not
        refit on the full training set. It falls back to ``"best_train_loss"``
        when any class has fewer than two training cases or the split cannot
        place every class on both sides. ``"last"`` keeps the final epoch.
    val_size : float
        Fraction of the training data held out when ``checkpoint_mode="val_split"``.
    device : {"auto", "cpu", "cuda"}
        ``"auto"`` uses CUDA when available, else CPU.
    random_state : int, RandomState or None
        Seed for NumPy and PyTorch (CPU and CUDA).
    n_jobs : int
        Number of CPU threads for PyTorch during fit and predict. The previous
        thread count is restored afterwards.
    verbose : bool
        Print the training loss every 10% of epochs.
    """

    _tags = {
        "X_inner_type": "numpy3D",
        "python_dependencies": "torch",
        "capability:multivariate": True,
        "capability:multithreading": True,
        "non_deterministic": False,
        "cant_pickle": False,
        "algorithm_type": "deeplearning",
    }

    _predict_batch_size = 64

    def __init__(
        self,
        n_epochs=100,
        batch_size=None,
        learning_rate=0.001,
        checkpoint_mode="best_train_loss",
        val_size=0.2,
        device="auto",
        random_state=None,
        n_jobs=1,
        verbose=False,
    ):
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.checkpoint_mode = checkpoint_mode
        self.val_size = val_size
        self.device = device
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose
        super().__init__()

    # ------------------------------------------------------------------ fit
    def _fit(self, X, y):
        self._check_common_params()
        y_idx = np.array([self._class_dictionary[c] for c in y], dtype=np.int64)
        self._n_jobs = check_n_jobs(self.n_jobs)
        rng = check_random_state(self.random_state)
        self._seed = int(rng.randint(0, np.iinfo(np.int32).max))
        with self._torch_context(seed=self._seed) as device:
            self._fit_torch(np.asarray(X, dtype=np.float32), y_idx, device)
        return self

    def _fit_torch(self, X, y, device):
        model = self._build_model(X, y)
        info = self._train_model(model, X, y, device)
        self.model_ = model.to("cpu").eval()
        self._set_training_info(info)

    def _set_training_info(self, info):
        self.checkpoint_mode_ = info["checkpoint_mode"]
        self.best_epoch_ = info["best_epoch"]
        self.n_epochs_run_ = info["n_epochs_run"]
        self.loss_history_ = info["loss_history"]

    def _check_common_params(self):
        if self.checkpoint_mode not in CHECKPOINT_MODES:
            raise ValueError(
                f"checkpoint_mode must be one of {CHECKPOINT_MODES}, "
                f"got {self.checkpoint_mode!r}"
            )
        if self.device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {self.device!r}")
        if not 0 < self.val_size < 1:
            raise ValueError(f"val_size must be in (0, 1), got {self.val_size}")
        if int(self.n_epochs) < 1:
            raise ValueError(f"n_epochs must be at least 1, got {self.n_epochs}")

    def _resolve_device(self):
        import torch

        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("device='cuda' requested but CUDA is not available")
        return torch.device(self.device)

    @contextlib.contextmanager
    def _torch_context(self, seed=None):
        """Set threads, determinism and (optionally) seeds; restore on exit.

        ``n_jobs`` caps torch intra-op threads and, through threadpoolctl, the BLAS
        and OpenMP pools used by numpy and sklearn (k-means, SVC) inside fit and
        predict.

        The global torch RNG state is forked, so seeding inside does not leak.
        """
        import torch

        device = self._resolve_device()
        n_jobs = getattr(self, "_n_jobs", None) or check_n_jobs(self.n_jobs)
        threads = torch.get_num_threads()
        det = torch.are_deterministic_algorithms_enabled()
        det_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        cudnn_det = torch.backends.cudnn.deterministic
        cudnn_bench = torch.backends.cudnn.benchmark
        devices = [torch.cuda.current_device()] if device.type == "cuda" else []
        try:
            torch.set_num_threads(n_jobs)
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            with (
                threadpool_limits(limits=n_jobs),
                torch.random.fork_rng(devices=devices),
            ):
                if seed is not None:
                    torch.manual_seed(seed)
                yield device
        finally:
            torch.set_num_threads(threads)
            torch.use_deterministic_algorithms(det, warn_only=det_warn)
            torch.backends.cudnn.deterministic = cudnn_det
            torch.backends.cudnn.benchmark = cudnn_bench

    def _get_batch_size(self, n_cases):
        if self.batch_size is None:
            return default_batch_size(n_cases)
        return int(max(1, min(int(self.batch_size), n_cases)))

    def _checkpoint_split(self, y, seed):
        """Return (train_idx, val_idx, mode) for the checkpoint rule."""
        all_idx = np.arange(len(y))
        if self.checkpoint_mode != "val_split":
            return all_idx, None, self.checkpoint_mode
        classes, counts = np.unique(y, return_counts=True)
        n_classes = len(classes)
        n_val = max(n_classes, int(math.ceil(self.val_size * len(y))))
        if counts.min() < 2 or len(y) - n_val < n_classes:
            return all_idx, None, "best_train_loss"
        from sklearn.model_selection import StratifiedShuffleSplit

        split = StratifiedShuffleSplit(n_splits=1, test_size=n_val, random_state=seed)
        train_idx, val_idx = next(split.split(np.zeros(len(y)), y))
        return np.sort(train_idx), np.sort(val_idx), "val_split"

    def _make_optimiser(self, model):
        import torch

        return torch.optim.Adam(model.parameters(), lr=self.learning_rate)

    def _min_batch(self):
        return 1

    def _on_epoch_start(self, model, epoch):
        """Update epoch-dependent state (schedules, warm-up switches)."""

    def _checkpoint_allowed(self, epoch):
        """Whether the weights after ``epoch`` may be kept as the checkpoint."""
        return True

    def _train_model(self, model, X, y, device):
        """Train ``model`` in place and load the checkpointed weights."""
        import torch

        seed = int(torch.randint(0, np.iinfo(np.int32).max, (1,)).item())
        train_idx, val_idx, mode = self._checkpoint_split(y, seed)
        model.to(device)
        X_train = torch.from_numpy(X[train_idx])
        y_train = torch.from_numpy(y[train_idx])
        n_train = len(train_idx)
        n_batches = n_batches_for(
            n_train, self._get_batch_size(n_train), self._min_batch()
        )
        generator = torch.Generator().manual_seed(seed)
        optimiser = self._make_optimiser(model)

        best_loss, best_state, best_epoch = math.inf, None, -1
        history = []
        n_epochs = int(self.n_epochs)
        epoch = -1
        for epoch in range(n_epochs):
            self._on_epoch_start(model, epoch)
            model.train()
            order = torch.randperm(n_train, generator=generator)
            total = 0.0
            for batch in torch.tensor_split(order, n_batches):
                xb = X_train[batch].to(device)
                yb = y_train[batch].to(device)
                optimiser.zero_grad(set_to_none=True)
                loss = self._loss(model, xb, yb)
                loss.backward()
                optimiser.step()
                total += float(loss.detach()) * len(batch)
            train_loss = total / n_train
            if mode == "val_split":
                monitor = self._evaluate_loss(model, X[val_idx], y[val_idx], device)
            else:
                monitor = train_loss
            history.append((train_loss, monitor))
            if self.verbose and (epoch % max(1, n_epochs // 10) == 0):
                print(f"epoch {epoch}: train {train_loss:.5f} monitor {monitor:.5f}")
            allowed = self._checkpoint_allowed(epoch)
            if mode != "last" and allowed and monitor < best_loss:
                best_loss, best_epoch = monitor, epoch
                best_state = {
                    k: v.detach().to("cpu").clone()
                    for k, v in model.state_dict().items()
                }
            if mode == "best_train_loss" and allowed and train_loss <= 0.0:
                break
        if mode == "last" or best_state is None:
            best_epoch = epoch
        else:
            model.load_state_dict(best_state)
        model.eval()
        return {
            "checkpoint_mode": mode,
            "best_epoch": best_epoch,
            "n_epochs_run": epoch + 1,
            "loss_history": history,
        }

    def _evaluate_loss(self, model, X, y, device):
        import torch

        model.eval()
        total = 0.0
        with torch.no_grad():
            for start in range(0, len(y), self._predict_batch_size):
                xb = torch.from_numpy(X[start : start + self._predict_batch_size])
                yb = torch.from_numpy(y[start : start + self._predict_batch_size])
                loss = self._loss(model, xb.to(device), yb.to(device))
                total += float(loss) * len(yb)
        return total / len(y)

    # -------------------------------------------------------------- predict
    def _predict_logits(self, model, X, device):
        import torch

        model.to(device).eval()
        out = []
        with torch.no_grad():
            for start in range(0, X.shape[0], self._predict_batch_size):
                xb = torch.from_numpy(X[start : start + self._predict_batch_size])
                out.append(self._forward_logits(model, xb.to(device)).cpu())
        model.to("cpu")
        return torch.cat(out).double().numpy()

    def _predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        with self._torch_context() as device:
            proba = self._predict_proba_torch(X, device)
        return proba

    def _predict_proba_torch(self, X, device):
        return _softmax(self._predict_logits(self.model_, X, device))

    def _predict(self, X):
        proba = self._predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    # ------------------------------------------------------------ subclass
    def _build_model(self, X, y):
        raise NotImplementedError

    def _loss(self, model, xb, yb):
        raise NotImplementedError

    def _forward_logits(self, model, xb):
        raise NotImplementedError


def _softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
