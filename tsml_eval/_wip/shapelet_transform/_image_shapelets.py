"""Shapelets in the channel by channel correlation image of a case (COVARIANCE.md)."""

__all__ = ["ImageShapelets", "ORDERS"]

import numpy as np
from numba import njit
from sklearn.base import BaseEstimator, TransformerMixin

from ._shapelet_quality import _BINARY_F, _shapelet_quality

ORDERS = ("supplied", "clustered", "random")
# Patches are SIDE x SIDE pixels, spread out by a dilation.
SIDE = 3
# A window whose standard deviation is no more than this is flat.
FLAT = 1e-6
# Images held at once, in float64 values.
BLOCK_VALUES = 2**24


def case_images(x, measure="correlation"):
    """Channel by channel images of the raw series and of its first differences.

    The Hilbert transform would give almost the raw image again. A channel that
    does not move is uncorrelated with the others.
    """
    out = np.empty((2, len(x), len(x)))
    for image, series in zip(out, (x, np.diff(x, axis=1))):
        z = series - series.mean(axis=1, keepdims=True)
        if measure == "covariance":
            image[:] = z @ z.T / z.shape[1]
            continue
        size = np.sqrt((z**2).sum(axis=1))
        flat = size <= 1e-10 * np.maximum(np.abs(series).max(axis=1), 1e-300)
        z /= np.where(flat, np.inf, size)[:, None]
        image[:] = np.clip(z @ z.T, -1, 1)
        np.fill_diagonal(image, 1)
    return out


def channel_order(X, order, seed=0):
    """One order of the channels for every case, learned from training cases only."""
    d = len(X[0])
    if order == "supplied" or d < 3:
        return np.arange(d)
    if order == "random":
        return np.random.default_rng([seed, 12]).permutation(d)
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    # Strongly related channels, of either sign, are placed next to each other.
    mean = sum(case_images(x)[0] for x in X) / len(X)
    apart = 1 - np.abs(mean + mean.T) / 2
    np.fill_diagonal(apart, 0)
    tree = linkage(
        squareform(apart.clip(0), checks=False), "average", optimal_ordering=d <= 256
    )
    return leaves_list(tree).astype(np.int64)


@njit(cache=True)
def _scales(image, step, out):
    """One over the standard deviation of every window, 0 where it is flat."""
    n = len(image) - (SIDE - 1) * step
    sums, squares = np.empty(n), np.empty(n)
    for row in range(n):
        width = n - row
        sums[:width] = 0
        squares[:width] = 0
        for i in range(SIDE):
            line = image[row + i * step]
            for j in range(SIDE):
                first = row + j * step
                for c in range(width):
                    v = line[first + c]
                    sums[c] += v
                    squares[c] += v * v
        for c in range(width):
            mean = sums[c] / SIDE**2
            std = np.sqrt(max(squares[c] / SIDE**2 - mean * mean, 0.0))
            out[row, c] = 1 / std if std > FLAT else 0.0


@njit(cache=True)
def _activation_row(image, patch, step, row, scales, norm, out):
    """The activation map's row, from the diagonal on: the image is symmetric."""
    width = len(image) - (SIDE - 1) * step - row
    out[:width] = 0
    for i in range(SIDE):
        line = image[row + i * step]
        for j in range(SIDE):
            first, weight = row + j * step, patch[i * SIDE + j]
            for c in range(width):
                out[c] += weight * line[first + c]
    if norm:
        for c in range(width):
            out[c] *= scales[row, c]
    return width


@njit(cache=True)
def _activation_map(image, patch, step, norm):
    """Every value of the activation map in one array."""
    n = len(image) - (SIDE - 1) * step
    scales = np.empty((n, n))
    if norm:
        _scales(image, step, scales)
    line, out, at = np.empty(n), np.empty(n * (n + 1) // 2), 0
    for row in range(n):
        width = _activation_row(image, patch, step, row, scales, norm, line)
        out[at : at + width] = line[:width]
        at += width
    return out


@njit(cache=True)
def _pool_images(images, patches, views, steps, norms, cutoffs, maxima, ppv):
    """MAX and PPV of every activation map. Patches come sorted by view and step."""
    d = images.shape[2]
    line, scales = np.empty(d), np.empty((d, d))
    for case in range(len(images)):
        view, step = -1, -1
        for p in range(len(patches)):
            image = images[case, views[p]]
            if norms[p] and (views[p] != view or steps[p] != step):
                view, step = views[p], steps[p]
                _scales(image, step, scales)
            n = d - (SIDE - 1) * steps[p]
            best, hits, cutoff = -np.inf, 0, cutoffs[p]
            for row in range(n):
                width = _activation_row(
                    image, patches[p], steps[p], row, scales, norms[p], line
                )
                for c in range(width):
                    best = max(best, line[c])
                    hits += line[c] > cutoff
            maxima[case, p] = best
            ppv[case, p] = hits / (n * (n + 1) // 2)


@njit(cache=True)
def _rank_patches(maxima, ppv, sources, y, counts):
    """Binary F of the better of the two features, as for STRIDER's shapelets."""
    scores, nothing = np.empty(len(sources)), np.empty(0)
    for p in range(len(sources)):
        scores[p] = max(
            _shapelet_quality(maxima[:, p].copy(), y, sources[p], counts, nothing, 2),
            _shapelet_quality(ppv[:, p].copy(), y, sources[p], counts, nothing, 2),
        )
    return scores


assert _BINARY_F == 2


class ImageShapelets(TransformerMixin, BaseEstimator):
    """MAX and PPV of 3 x 3 patches convolved with each case's correlation image.

    A patch is cut from a training case's image, as a shapelet is from its series, and
    slides over the rows and columns of every other image. Its dilation is spread over
    channels. Patches are ranked by Binary F on up to ``score_cases`` cases, with a
    quota for each class. Below 3 channels there are no patches and no features.

    Parameters
    ----------
    order : {"supplied", "clustered", "random"}
        Order of the channels, the same for every case.
    measure : {"correlation", "covariance"}
        The image.
    draws : int
        Candidates. Rare classes get at least twice ``min_per_class``.
    max_patches : int
        Most patches kept, shared between classes.
    min_per_class : int
        Patches allowed to each class whatever the share.
    score_cases : int
        Most training cases used to rank candidates.
    proba_normalisation : float
        Chance that a patch and its windows are z-normalised.
    random_state : int
        Seed.
    """

    def __init__(
        self,
        order="supplied",
        measure="correlation",
        draws=2500,
        max_patches=500,
        min_per_class=25,
        score_cases=1000,
        proba_normalisation=0.5,
        random_state=0,
    ):
        self.order = order
        self.measure = measure
        self.draws = draws
        self.max_patches = max_patches
        self.min_per_class = min_per_class
        self.score_cases = score_cases
        self.proba_normalisation = proba_normalisation
        self.random_state = random_state

    def _images(self, x):
        return case_images(np.asarray(x, dtype=np.float64)[self.order_], self.measure)

    def _features(self, X, rows, chosen):
        """MAX columns then PPV columns, from images a block at a time."""
        width = len(chosen)
        out = np.empty((len(rows), 2 * width), dtype=np.float32)
        order = np.lexsort((self.steps_[chosen], self.views_[chosen]))
        ids = chosen[order]
        size = max(1, BLOCK_VALUES // (2 * len(self.order_) ** 2))
        for first in range(0, len(rows), size):
            images = np.stack([self._images(X[i]) for i in rows[first : first + size]])
            maxima, ppv = np.empty((2, len(images), width))
            _pool_images(
                images,
                self.patches_[ids],
                self.views_[ids],
                self.steps_[ids],
                self.norms_[ids],
                self.cutoffs_[ids],
                maxima,
                ppv,
            )
            out[first : first + size, order] = maxima
            out[first : first + size, width + order] = ppv
        return out

    def _draw(self, X, y, rng):
        """Cut the patches out, and set each PPV threshold on another case's map."""
        from .pooling import _calibration, _upper_cutoff

        d = len(X[0])
        cases = [np.resize(rng.permutation(len(y)), self.draws)]
        drawn = np.bincount(y[cases[0]], minlength=y.max() + 1)
        for label in np.flatnonzero(drawn < 2 * self.min_per_class):
            members = rng.permutation(np.flatnonzero(y == label))
            cases.append(np.resize(members, 2 * self.min_per_class - drawn[label]))
        cases = np.concatenate(cases)
        views = rng.integers(2, size=len(cases))
        limit = (d - 1) // (SIDE - 1)
        steps = (2.0 ** (rng.random(len(cases)) * np.log2(limit))).astype(np.int64)
        norms = rng.random(len(cases)) < self.proba_normalisation
        # The start is uniform over the diagonal and one side of it.
        starts = np.empty((len(cases), 2), dtype=np.int64)
        for i, u in enumerate(rng.random(len(cases))):
            n = d - (SIDE - 1) * steps[i]
            ends = np.cumsum(np.arange(n, 0, -1))
            at = int(u * ends[-1])
            row = np.searchsorted(ends, at, side="right")
            starts[i] = row, row + at - (ends[row] - (n - row))
        key = np.column_stack((cases, views, steps, norms, starts))
        keep = np.sort(np.unique(key, axis=0, return_index=True)[1])
        self.sources_, self.views_, self.steps_ = cases[keep], views[keep], steps[keep]
        self.norms_, self.starts_ = norms[keep], starts[keep]

        self.patches_ = np.empty((len(keep), SIDE**2))
        self.cutoffs_ = np.empty(len(keep))
        offsets = np.arange(SIDE)
        for case in np.unique(self.sources_):
            images = self._images(X[case])
            for p in np.flatnonzero(self.sources_ == case):
                row, column = self.starts_[p]
                step = self.steps_[p]
                patch = images[self.views_[p]][
                    np.ix_(row + offsets * step, column + offsets * step)
                ].ravel()
                if self.norms_[p]:
                    std = patch.std()
                    patch = (patch - patch.mean()) / std if std > FLAT else 0 * patch
                self.patches_[p] = patch
        refs, u = _calibration(y, len(keep), self.random_state, self.sources_)
        for case in np.unique(refs):
            images = self._images(X[case])
            for p in np.flatnonzero(refs == case):
                activations = _activation_map(
                    images[self.views_[p]],
                    self.patches_[p],
                    self.steps_[p],
                    self.norms_[p],
                )
                self.cutoffs_[p] = _upper_cutoff(activations, u[p])

    def fit(self, X, y):
        """Order the channels, draw patches and keep the best of each class."""
        from ._class_floor import _score_rows

        measures = ("correlation", "covariance")
        if self.order not in ORDERS or self.measure not in measures:
            raise ValueError("Unknown order or measure")
        y = np.unique(y, return_inverse=True)[1]
        self.order_ = channel_order(X, self.order, self.random_state)
        self.kept_ = np.empty(0, dtype=np.int64)
        self.n_drawn_ = 0
        if len(self.order_) < SIDE:
            return self
        self._draw(X, y, np.random.default_rng([self.random_state, 11]))
        self.n_drawn_ = len(self.sources_)
        rows = np.arange(len(y))
        if len(y) > self.score_cases:
            rows = _score_rows(y, self.score_cases, self.random_state)
        features = self._features(X, rows, np.arange(self.n_drawn_)).astype(np.float64)
        counts = np.bincount(y[rows], minlength=y.max() + 1)
        labels = y[self.sources_]
        self.scores_ = _rank_patches(
            features[:, : self.n_drawn_],
            features[:, self.n_drawn_ :],
            labels,
            y[rows],
            counts,
        )
        quota = max(self.max_patches // len(counts), self.min_per_class)
        ranking = np.argsort(-self.scores_, kind="stable")
        ranking = ranking[self.scores_[ranking] > 0]
        best = [ranking[labels[ranking] == k][:quota] for k in range(len(counts))]
        self.kept_ = np.sort(np.concatenate(best))
        return self

    def transform(self, X):
        """MAX of each kept patch's activation map, then PPV."""
        if not len(self.kept_):
            return np.empty((len(X), 0), dtype=np.float32)
        return self._features(X, np.arange(len(X)), self.kept_)

    def stats(self):
        """Counts for the results files."""
        kept = self.kept_
        out = dict(
            image_order=self.order,
            image_measure=self.measure,
            image_drawn=self.n_drawn_,
            image_retained=len(kept),
        )
        if len(kept):
            out.update(
                image_normalised=int(self.norms_[kept].sum()),
                image_differences=int(self.views_[kept].sum()),
                image_max_step=int(self.steps_[kept].max()),
            )
        return out
