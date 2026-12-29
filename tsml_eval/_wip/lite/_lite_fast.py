"""LITE networks trained together, with the whole training loop on the device.

The model and the training rules are those of aeon's LITETimeClassifier with its default
settings: the same layers, initial distributions, Adam, batches of 64 in a new random
order every epoch, learning rate halved after 50 epochs without improvement, and the
weights of the epoch with the lowest training loss. Three things differ, none of which
changes the model:

1. The best weights are kept in memory, not written to disk.
2. All networks are trained at once. LITE is almost entirely depthwise convolutions, so
   K networks are one network with K times the channels. Every network has its own
   weights, batches, loss, learning rate and best epoch.
3. Many epochs run in one call, with the data on the device. The outputs of LITE's fixed
   filters never change, so they are computed once.
"""

__all__ = ["LITEFastClassifier"]

import numpy as np
from aeon.classification.base import BaseClassifier
from sklearn.utils import check_random_state

from tsml_eval._wip.lite._lite_views import _seed, _view

EPSILON = 1e-3  # Keras batch normalisation
MOMENTUM = 0.99


def _fixed_filters():
    """Return LITE's 17 fixed filters, in the order aeon concatenates them."""
    out = []
    for sign in (1.0, -1.0):
        for k in (2, 4, 8, 16, 32, 64):
            f = np.full(k, sign)
            f[::2] *= -1
            out.append(f)
    for k in (4, 8, 16, 32, 64):
        left = np.linspace(0, 1, k // 4 + 1)[1:] ** 2
        right = left[::-1]
        out.append(np.concatenate([-left, -right, 2 * left, 2 * right, -left, -right]))
    return out


def _fixed_features(X):
    """Outputs of the fixed filters after ReLU, (n_cases, n_timepoints, 17).

    X is (n_cases, n_timepoints, n_channels). The filters add the channels together.
    """
    import tensorflow as tf

    x = tf.reduce_sum(X, axis=2, keepdims=True)
    return tf.concat(
        [
            tf.nn.relu(tf.nn.conv1d(x, f[:, None, None].astype("float32"), 1, "SAME"))
            for f in _fixed_filters()
        ],
        axis=2,
    )


def _initial_weights(seeds, n_channels, n_classes, n_filters, kernel_size):
    """Glorot uniform weights with the fans Keras uses, one network per seed."""
    F, M, k2 = n_filters, 3 * n_filters + 17, kernel_size // 2
    # name: shape, fan in + fan out
    shapes = {
        f"conv{i}": ((k, n_channels, F), k * (n_channels + F))
        for i, k in enumerate(kernel_size // 2**i for i in range(3))
    }
    shapes["depth1"] = ((k2, M), k2 * (M + 1))
    shapes["point1"] = ((M, F), M + F)
    shapes["depth2"] = ((k2 // 2, F), (k2 // 2) * (F + 1))
    shapes["point2"] = ((F, F), F + F)
    shapes["dense"] = ((F, n_classes), F + n_classes)
    weights = {name: [] for name in shapes}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for name, (shape, fans) in shapes.items():
            limit = np.sqrt(6 / fans)
            weights[name].append(rng.uniform(-limit, limit, shape))
    weights = {name: np.stack(w).astype("float32") for name, w in weights.items()}
    K = len(seeds)
    weights["bias"] = np.zeros((K, n_classes), "float32")
    stats = {}
    for i, size in enumerate((M, F, F)):
        weights[f"gamma{i}"] = np.ones((K, size), "float32")
        weights[f"beta{i}"] = np.zeros((K, size), "float32")
        stats[f"mean{i}"] = np.zeros((K, size), "float32")
        stats[f"var{i}"] = np.ones((K, size), "float32")
    return weights, stats


def _depthwise(x, kernel, dilation=1):
    """Depthwise convolution over time of x, (batch, time, network, channel)."""
    import tensorflow as tf

    b, t, k, c = x.shape
    x = tf.reshape(x, (b, 1, t, k * c))
    kernel = tf.reshape(tf.transpose(kernel, (1, 0, 2)), (1, -1, k * c, 1))
    out = tf.nn.depthwise_conv2d(
        x, kernel, (1, 1, 1, 1), "SAME", dilations=(1, dilation)
    )
    return tf.reshape(out, (b, t, k, c))


def _forward(weights, stats, x, fixed, training):
    """Logits, (batch, network, class), and the updated moving statistics.

    x is (batch, time, network, channel) and fixed is (batch, time, network, 17).
    """
    import tensorflow as tf

    new = {}

    def norm(z, i):
        if training:
            mean, var = tf.nn.moments(z, axes=(0, 1))
            for name, value in ((f"mean{i}", mean), (f"var{i}", var)):
                new[name] = tf.stop_gradient(
                    MOMENTUM * stats[name] + (1 - MOMENTUM) * value
                )
        else:
            mean, var = stats[f"mean{i}"], stats[f"var{i}"]
        z = (z - mean) * tf.math.rsqrt(var + EPSILON)
        return tf.nn.relu(z * weights[f"gamma{i}"] + weights[f"beta{i}"])

    b, t, K, C = x.shape
    flat = tf.reshape(x, (b, 1, t, K * C))
    blocks = []
    for i in range(3):
        w = weights[f"conv{i}"]
        F = w.shape[-1]
        kernel = tf.reshape(tf.transpose(w, (1, 0, 2, 3)), (1, -1, K * C, F))
        z = tf.nn.depthwise_conv2d(flat, kernel, (1, 1, 1, 1), "SAME")
        blocks.append(tf.reduce_sum(tf.reshape(z, (b, t, K, C, F)), axis=3))
    z = norm(tf.concat([*blocks, fixed], axis=3), 0)
    for i in (1, 2):
        z = _depthwise(z, weights[f"depth{i}"], 2**i)
        z = norm(tf.einsum("btkm,kmf->btkf", z, weights[f"point{i}"]), i)
    z = tf.einsum("bkf,kfc->bkc", tf.reduce_mean(z, axis=1), weights["dense"])
    return z + weights["bias"], new


def _make_trainer(X, fixed, Y, view_index, batch_size, shuffle, jit):
    """Return a function that trains for a number of epochs on the device.

    X is (n_views * n_cases, time, channel), fixed the matching outputs of the fixed
    filters, Y the one-hot labels and view_index the view of each network.
    """
    import tensorflow as tf

    n = Y.shape[0]
    K = len(view_index)
    n_full, rest = divmod(n, batch_size)
    offset = tf.constant(np.asarray(view_index) * n, tf.int32)[None]

    def wide(v, like):
        """One value per network, shaped to multiply a weight array."""
        return tf.reshape(v, (K,) + (1,) * (len(like.shape) - 1))

    def step(s, order, start, size, lr):
        case = tf.reshape(tf.slice(order, (start, 0), (size, K)), (size, K))
        x = tf.transpose(tf.gather(X, case + offset), (0, 2, 1, 3))
        f = tf.transpose(tf.gather(fixed, case + offset), (0, 2, 1, 3))
        with tf.GradientTape() as tape:
            tape.watch(s["weights"])
            logits, stats = _forward(s["weights"], s["stats"], x, f, True)
            loss = tf.reduce_mean(
                tf.nn.softmax_cross_entropy_with_logits(tf.gather(Y, case), logits),
                axis=0,
            )
            total = tf.reduce_sum(loss)
        grads = tape.gradient(total, s["weights"])
        it = s["step"] + 1.0
        alpha = lr * tf.sqrt(1 - tf.pow(0.999, it)) / (1 - tf.pow(0.9, it))
        w, m, v = {}, {}, {}
        for name, g in grads.items():
            m[name] = s["m"][name] + (g - s["m"][name]) * (1 - 0.9)
            v[name] = s["v"][name] + (tf.square(g) - s["v"][name]) * (1 - 0.999)
            w[name] = s["weights"][name] - m[name] * wide(alpha, g) / (
                tf.sqrt(v[name]) + 1e-7
            )
        new = {"weights": w, "stats": stats, "m": m, "v": v, "step": it}
        return new, s_loss(s, loss, size)

    def s_loss(s, loss, size):
        return s["loss"] + loss * size / n

    def epoch(seed, e, net, ctl):
        if shuffle:
            u = tf.random.stateless_uniform((n, K), tf.stack([seed, e]))
            order = tf.argsort(u, axis=0)
        else:
            order = tf.tile(tf.range(n)[:, None], (1, K))
        s = {**net, "loss": tf.zeros(K)}

        def body(i, s):
            new, loss = step(s, order, i * batch_size, batch_size, ctl["lr"])
            return i + 1, {**new, "loss": loss}

        if n_full:
            _, s = tf.while_loop(lambda i, s: i < n_full, body, (tf.constant(0), s))
        if rest:
            new, loss = step(s, order, n_full * batch_size, rest, ctl["lr"])
            s = {**new, "loss": loss}
        loss = s.pop("loss")

        # Keep the weights of the best epoch (Keras ModelCheckpoint).
        better = loss < ctl["best_loss"]
        ctl = dict(ctl)
        ctl["best"] = {
            part: {
                k: tf.where(wide(better, a), a, ctl["best"][part][k])
                for k, a in s[part].items()
            }
            for part in ("weights", "stats")
        }
        ctl["best_loss"] = tf.where(better, loss, ctl["best_loss"])
        # Halve the learning rate when the loss has stalled (ReduceLROnPlateau).
        gain = loss < ctl["plateau_best"] - 1e-4
        ctl["plateau_best"] = tf.where(gain, loss, ctl["plateau_best"])
        wait = tf.where(gain, 0, ctl["wait"] + 1)
        cut = (wait >= 50) & (ctl["lr"] > 1e-4)
        ctl["lr"] = tf.where(cut, tf.maximum(ctl["lr"] * 0.5, 1e-4), ctl["lr"])
        ctl["wait"] = tf.where(cut, 0, wait)
        return s, ctl, loss

    @tf.function(jit_compile=jit)
    def train(seed, first, last, net, ctl):
        def body(e, net, ctl, _):
            net, ctl, loss = epoch(seed, e, net, ctl)
            return e + 1, net, ctl, loss

        _, net, ctl, loss = tf.while_loop(
            lambda e, *_: e < last, body, (first, net, ctl, tf.zeros(K))
        )
        return net, ctl, loss

    return train


def _start(weights, stats):
    """Return the state of the networks and of the training rules before training."""
    import tensorflow as tf

    K = len(weights["dense"])
    weights = {k: tf.constant(v) for k, v in weights.items()}
    stats = {k: tf.constant(v) for k, v in stats.items()}
    zeros = {k: tf.zeros_like(v) for k, v in weights.items()}
    net = {
        "weights": weights,
        "stats": stats,
        "m": zeros,
        "v": dict(zeros),
        "step": tf.constant(0.0),
    }
    ctl = {
        "best": {"weights": weights, "stats": stats},
        "best_loss": tf.fill((K,), np.float32(np.inf)),
        "plateau_best": tf.fill((K,), np.float32(np.inf)),
        "wait": tf.zeros(K, tf.int32),
        "lr": tf.fill((K,), np.float32(1e-3)),
    }
    return net, ctl


class LITEFastClassifier(BaseClassifier):
    """LITETime, or LITE on several views, with all networks trained together.

    Parameters
    ----------
    views : tuple of str, default=("raw",)
        The versions of the series to use, from "raw", "diff" and "hilbert". See
        ``LITEViewsClassifier``.
    n_per_view : int, default=5
        Number of networks for each view. The defaults are aeon's LITETime.
    n_epochs : int, default=1500
        Number of training epochs.
    batch_size : int, default=64
        Cases in a batch, for each network.
    epochs_per_call : int, default=100
        Epochs that run on the device between returns to Python.
    jit : bool, default=False
        Whether to compile with XLA. Very slow on a CPU with several networks.
    random_state : int, RandomState instance or None, default=None
        Seed.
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
        views=("raw",),
        n_per_view=5,
        n_epochs=1500,
        batch_size=64,
        epochs_per_call=100,
        jit=False,
        random_state=None,
    ):
        self.views = views
        self.n_per_view = n_per_view
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.epochs_per_call = epochs_per_call
        self.jit = jit
        self.random_state = random_state
        super().__init__()

    def _prepare(self, X):
        """Every view of X on the device, and the fixed filters' outputs."""
        import tensorflow as tf

        V = [_view(X, v) * s for v, s in zip(self.views, self.scales_)]
        V = np.concatenate(V).transpose(0, 2, 1).astype("float32")
        # In parts, so that the filters' working memory stays small.
        fixed = [_fixed_features(V[i : i + 256]) for i in range(0, len(V), 256)]
        return tf.constant(V), tf.concat(fixed, axis=0)

    def _fit(self, X, y, weights=None, shuffle=True):
        import tensorflow as tf

        seed = self.random_state
        if not isinstance(seed, (int, np.integer)):
            seed = check_random_state(seed).randint(np.iinfo(np.int32).max)
        seed = int(seed)
        self.scales_ = []
        for view in self.views:
            scale = np.ones((1, X.shape[1], 1))
            if view == "diff":  # to the raw spread, as LITEViewClassifier
                raw, diff = X.std(axis=(0, 2)), _view(X, view).std(axis=(0, 2))
                ok = (raw > 0) & (diff > 0)
                scale[0, ok, 0] = raw[ok] / diff[ok]
            self.scales_.append(scale)
        members = [
            (i, _seed(seed, view, m))
            for i, view in enumerate(self.views)
            for m in range(1, self.n_per_view + 1)
        ]
        self.view_index_ = [i for i, _ in members]
        data, fixed = self._prepare(X)
        labels = np.searchsorted(self.classes_, y)
        Y = tf.constant(np.eye(self.n_classes_, dtype="float32")[labels])
        if weights is None:
            weights = _initial_weights(
                [s for _, s in members], X.shape[1], self.n_classes_, 32, 40
            )
        net, ctl = _start(*weights)
        train = _make_trainer(
            data, fixed, Y, self.view_index_, self.batch_size, shuffle, self.jit
        )
        order_seed = tf.constant(members[0][1], tf.int32)
        for first in range(0, self.n_epochs, self.epochs_per_call):
            last = min(first + self.epochs_per_call, self.n_epochs)
            net, ctl, _ = train(
                order_seed, tf.constant(first), tf.constant(last), net, ctl
            )
        self.best_loss_ = ctl["best_loss"].numpy()
        self.learning_rate_ = ctl["lr"].numpy()
        self.best_ = {
            part: {k: v.numpy() for k, v in d.items()}
            for part, d in ctl["best"].items()
        }
        return self

    def predict_proba_networks(self, X):
        """Class probabilities of each network, (n_networks, n_cases, n_classes)."""
        import tensorflow as tf

        n = len(X)
        out = []
        view = np.asarray(self.view_index_)
        for i in range(0, n, self.batch_size):
            part = X[i : i + self.batch_size]
            data, fixed = self._prepare(part)
            case = np.arange(len(part))[:, None] + view[None] * len(part)
            logits, _ = _forward(
                self.best_["weights"],
                self.best_["stats"],
                tf.transpose(tf.gather(data, case), (0, 2, 1, 3)),
                tf.transpose(tf.gather(fixed, case), (0, 2, 1, 3)),
                False,
            )
            out.append(tf.nn.softmax(logits).numpy())
        return np.concatenate(out).transpose(1, 0, 2)

    def _predict_proba(self, X):
        p = self.predict_proba_networks(X).astype(float).mean(axis=0)
        return p / p.sum(axis=1, keepdims=True)

    def _predict(self, X):
        return self.classes_[self._predict_proba(X).argmax(axis=1)]

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        return {"n_per_view": 2, "n_epochs": 2, "epochs_per_call": 1}
