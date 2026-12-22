"""MAX and PPV of single-channel dilated shapelets on a PyTorch device.

A drop-in for ``pooling._fast_score`` and ``pooling._fast_predict``. Shapelets that
share a dilation and a normalisation flag are pooled together: their windows form one
matrix per channel, so every response is an entry of a batched matrix product. Drawing,
ranking and selection stay on the CPU with the code the CPU kernel uses, so the two give
the same model up to rounding.
"""

import numpy as np
from aeon.utils.numba.general import AEON_NUMBA_STD_THRESHOLD
from numba import njit

from ._batch_shapelet_transform import _template
from ._shapelet_distance import _channel

# Values held at once by the largest temporary array (512 MB in float64).
MAX_VALUES = 2**26


@njit(cache=True)
def _templates(values, offsets, channels, candidates, strides, flags):
    out = np.empty((len(candidates), candidates[0, 1]))
    for i in range(len(candidates)):
        case, length, pos, ch = candidates[i]
        source = _channel(values, offsets, channels, case, ch)
        out[i] = _template(source, pos, length, strides[i], flags[i])[0]
    return out


def _pad(values, offsets, channels, cases, dims=None):
    """Series as (case, channel, time), zero padded, and their lengths.

    With ``dims``, one channel per case: dims[i] of cases[i].
    """
    lengths = (offsets[cases + 1] - offsets[cases]) // channels
    longest = int(lengths.max())
    starts = offsets[cases]
    if dims is not None:
        starts = starts + dims * lengths
    height = channels if dims is None else 1
    if np.all(lengths == longest):
        index = starts[:, None] + np.arange(height * longest)
        return values[index].reshape(len(cases), height, longest), lengths
    out = np.zeros((len(cases), height, longest))
    for i, (start, m) in enumerate(zip(starts, lengths)):
        out[i, :, :m] = values[start : start + height * m].reshape(height, m)
    return out, lengths


class TorchKernel:
    """Pools shapelet responses on ``device``, in ``dtype`` arithmetic."""

    def __init__(self, device="cuda", dtype="float64", max_values=MAX_VALUES):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.dtype = getattr(torch, dtype)
        self.max_values = max_values
        self._held = None

    def release(self):
        """Free the scoring cases."""
        self._held = None

    def _put(self, x):
        return self.torch.as_tensor(x, dtype=self.dtype, device=self.device)

    def _windows(self, x, stride, k, norm):
        """Dilated windows of the last axis; z-normalised, or 0 if flat, with norm.

        Each window is shifted by its first value before its moments are taken, which
        keeps nearly flat windows and large offsets accurate.
        """
        w = x.unfold(-1, (k - 1) * stride + 1, 1)[..., ::stride]
        if not norm:
            return w
        w = w - w[..., :1]
        mean = w.mean(-1, keepdim=True)
        std = (w.square().mean(-1, keepdim=True) - mean.square()).clamp_(min=0).sqrt_()
        scale = self.torch.where(std > AEON_NUMBA_STD_THRESHOLD, 1 / std, 0.0)
        return w.sub_(mean).mul_(scale)

    def _starts(self, lengths, k, stride):
        n = lengths - (k - 1) * stride
        if np.min(n) <= 0:
            raise ValueError("Query shorter than the dilated shapelet span")
        return n

    def cutoffs(self, series, lengths, templates, strides, flags, fractions):
        """_upper_cutoff of each template's responses to its own reference series."""
        torch = self.torch
        out = np.empty(len(templates))
        k = templates.shape[1]
        for ids, stride, norm in _groups(strides, flags):
            n = self._starts(lengths[ids], k, stride)
            step = max(1, self.max_values // (int(n.max()) * k))
            for first in range(0, len(ids), step):
                part, m = ids[first : first + step], n[first : first + step]
                x = self._put(series[part, 0, : int(lengths[part].max())])
                w = self._windows(x, stride, k, norm)
                r = torch.matmul(w, self._put(templates[part])[:, :, None])[..., 0]
                size = torch.as_tensor(m, device=self.device)[:, None]
                past = torch.arange(r.shape[1], device=self.device) >= size
                r.masked_fill_(past, np.inf)
                r = r.sort(dim=1).values
                low, high = (self._percentile(r, size, q) for q in (0.90, 0.95))
                u = self._put(fractions[part])
                out[part] = (high + u * (low - high)).cpu().numpy()
        return out

    def _percentile(self, ordered, size, q):
        """numpy.percentile's linear rule on rows with ``size`` values each."""
        at = q * (size - 1).to(self.torch.float64)
        below = at.floor().long()
        above = self.torch.minimum(below + 1, size - 1)
        t = (at - below).to(self.dtype)
        a, b = ordered.gather(1, below), ordered.gather(1, above)
        return (a + (b - a) * t)[:, 0]

    def pool(self, x, lengths, dims, templates, strides, flags, cutoffs):
        """MAX and PPV, (case, shapelet), of the padded series ``x`` on the device."""
        torch = self.torch
        maxima = np.empty((len(x), len(templates)))
        ppv = np.empty_like(maxima)
        k = templates.shape[1]
        equal = np.all(lengths == lengths[0])
        for ids, stride, norm in _groups(strides, flags):
            n = self._starts(lengths, k, stride)
            width = int(n.max())
            # One row per channel, its shapelets padded to the longest row.
            channels, row = np.unique(dims[ids], return_inverse=True)
            order = np.argsort(row, kind="stable")
            ids, row = ids[order], row[order]
            counts = np.bincount(row)
            column = np.arange(len(ids)) - np.repeat(np.cumsum(counts) - counts, counts)
            deep = int(counts.max())
            cost = width * (k + deep)
            many = min(len(channels), max(1, self.max_values // cost))
            cases = max(1, self.max_values // (cost * many))
            for c in range(0, len(channels), many):
                here = (row >= c) & (row < c + many)
                part, r, q = ids[here], row[here] - c, column[here]
                size = min(many, len(channels) - c)
                t = np.zeros((size, k, deep))
                t[r, :, q] = templates[part]
                cut = np.full((size, 1, 1, deep), np.inf)
                cut[r, 0, 0, q] = cutoffs[part]
                t, cut = self._put(t), self._put(cut)
                chosen = torch.as_tensor(channels[c : c + many], device=self.device)
                r, q = (torch.as_tensor(v, device=self.device) for v in (r, q))
                for s in range(0, len(x), cases):
                    block = slice(s, s + cases)
                    series = x[block].index_select(1, chosen).transpose(0, 1)
                    w = self._windows(series, stride, k, norm)
                    rows = w.shape[1]
                    out = torch.bmm(w.reshape(size, rows * width, k), t)
                    out = out.reshape(size, rows, width, deep)
                    total = self._put(n[block])[:, None]
                    if not equal:
                        bad = torch.arange(width, device=self.device) >= total
                        out.masked_fill_(bad[None, :, :, None], -np.inf)
                    best = out.amax(2)[r, :, q]
                    hits = (out > cut).sum(2)[r, :, q]
                    at = np.ix_(np.arange(s, s + rows), part)
                    maxima[at] = best.T.cpu().numpy()
                    share = hits.T.to(torch.float64) / total.to(torch.float64)
                    ppv[at] = share.cpu().numpy()
        return maxima, ppv

    def _series(self, values, offsets, channels, rows):
        """The scoring cases on the device, kept between batches of one fit."""
        if (
            self._held is None
            or self._held[0] is not values
            or not np.array_equal(self._held[1], rows)
        ):
            self._held = None
            x, lengths = _pad(values, offsets, channels, rows)
            self._held = values, rows.copy(), self._put(x), lengths
        return self._held[2:]

    def features(
        self,
        values,
        offsets,
        channels,
        candidates,
        strides,
        flags,
        refs,
        fractions,
        rows,
    ):
        """MAX and PPV as (candidate, case) over ``rows``, and the PPV cutoffs."""
        templates = _templates(values, offsets, channels, candidates, strides, flags)
        dims = candidates[:, 3]
        cutoffs = self.cutoffs(
            *_pad(values, offsets, channels, refs, dims),
            templates,
            strides,
            flags,
            fractions,
        )
        x, lengths = self._series(values, offsets, channels, rows)
        maxima, ppv = self.pool(x, lengths, dims, templates, strides, flags, cutoffs)
        return maxima.T.copy(), ppv.T.copy(), cutoffs

    def predict(
        self,
        values,
        offsets,
        channels,
        dims,
        templates,
        bounds,
        strides,
        flags,
        cutoffs,
    ):
        """pooling._fast_predict."""
        cases = np.arange(len(offsets) - 1)
        x, lengths = _pad(values, offsets, channels, cases)
        # The bounds can start part way through the packed templates.
        templates = np.asarray(templates)[bounds[0] : bounds[-1]].reshape(len(dims), -1)
        return np.hstack(
            self.pool(
                self._put(x),
                lengths,
                np.asarray(dims),
                templates,
                np.asarray(strides),
                np.asarray(flags),
                np.asarray(cutoffs),
            )
        )


def _groups(strides, flags):
    """Indices, stride and flag of every (stride, flag) pair present."""
    keys = 2 * np.asarray(strides, dtype=np.int64) + np.asarray(flags, dtype=np.int64)
    for key in np.unique(keys):
        yield np.flatnonzero(keys == key), int(key // 2), bool(key % 2)
