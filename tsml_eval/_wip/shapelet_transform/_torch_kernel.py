"""MAX and PPV of dilated shapelets on a PyTorch device.

A drop-in for pooling's fast kernels. A shapelet has one piece for each of its channels,
and its response is the sum of theirs. Shapelets that share a dilation and a
normalisation flag are pooled together: their windows form one matrix per channel, so the
response of every piece is an entry of a batched matrix product. Drawing,
ranking and selection stay on the CPU with the code the CPU kernel uses, so the two give
the same model up to rounding.
"""

import numpy as np
from aeon.utils.numba.general import AEON_NUMBA_STD_THRESHOLD
from numba import njit

from ._batch_shapelet_transform import _channel_template

# Values held at once by the largest temporary array (512 MB in float64).
MAX_VALUES = 2**26


@njit(cache=True)
def _templates(
    values, offsets, channels, candidates, channel_sets, bounds, strides, flags
):
    """Templates and channels of the pieces, shapelet i's from bounds[i]."""
    k = candidates[0, 1]
    out = np.empty((bounds[-1], k))
    dims = np.empty(bounds[-1], dtype=np.int64)
    for i in range(len(candidates)):
        case, length, pos, _ = candidates[i]
        own = channel_sets[i, : bounds[i + 1] - bounds[i]]
        dims[bounds[i] : bounds[i + 1]] = own
        out[bounds[i] : bounds[i + 1]] = _channel_template(
            values, offsets, channels, case, own, pos, length, strides[i], flags[i]
        )[0].reshape((len(own), k))
    return out, dims


def _pieces(bounds, ids):
    """The pieces of shapelets ``ids``, by their place in the shapelet.

    Entry c holds the positions in ``ids`` of the shapelets with more than c pieces,
    and the index of that piece.
    """
    sizes = bounds[ids + 1] - bounds[ids]
    out = []
    for c in range(int(sizes.max())):
        owners = np.flatnonzero(sizes > c)
        out.append((owners, bounds[ids[owners]] + c))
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

    def _sum(self, responses, owners):
        """Add the responses of the pieces of each shapelet.

        ``owners`` lists the shapelets of successive blocks of ``responses``, as
        _pieces does. Adding a place at a time fixes the order, whatever the device.
        """
        first = len(owners[0])
        total = responses[:first]
        if len(owners) > 1:
            total = total.clone()
            for own in owners[1:]:
                at = self.torch.as_tensor(own, device=self.device)
                total[at] += responses[first : first + len(own)]
                first += len(own)
        return total

    def cutoffs(self, series, lengths, templates, bounds, strides, flags, fractions):
        """_upper_cutoff of each shapelet's responses to its own reference case.

        ``series`` and ``lengths`` have a row for each piece.
        """
        torch = self.torch
        out = np.empty(len(strides))
        k = templates.shape[1]
        most = int(np.diff(bounds).max())
        for ids, stride, norm in _groups(strides, flags):
            n = self._starts(lengths[bounds[ids]], k, stride)
            step = max(1, self.max_values // (int(n.max()) * k * most))
            for first in range(0, len(ids), step):
                part, m = ids[first : first + step], n[first : first + step]
                owners, at = zip(*_pieces(bounds, part))
                at = np.concatenate(at)
                x = self._put(series[at, 0, : int(lengths[at].max())])
                w = self._windows(x, stride, k, norm)
                r = torch.matmul(w, self._put(templates[at])[:, :, None])[..., 0]
                r = self._sum(r, owners)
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

    def _blocks(self, ids, bounds, dims, k, width):
        """Halve a group of shapelets until one case fits in the largest array.

        Yields the shapelets, the place, row, column and index of each piece, the
        channel of each row, and the values that one case needs.
        """
        owners, at = zip(*_pieces(bounds, ids))
        at = np.concatenate(at)
        channels, row = np.unique(dims[at], return_inverse=True)
        # Number the pieces of each channel.
        order = np.argsort(row, kind="stable")
        counts = np.bincount(row)
        column = np.empty(len(at), dtype=np.int64)
        column[order] = np.arange(len(at)) - np.repeat(
            np.cumsum(counts) - counts, counts
        )
        cost = width * (len(channels) * (k + int(counts.max())) + len(at) + len(ids))
        if cost > self.max_values and len(ids) > 1:
            half = len(ids) // 2
            yield from self._blocks(ids[:half], bounds, dims, k, width)
            yield from self._blocks(ids[half:], bounds, dims, k, width)
        else:
            yield ids, owners, at, row, column, channels, cost

    def pool(self, x, lengths, dims, templates, bounds, strides, flags, cutoffs):
        """MAX and PPV, (case, shapelet), of the padded series ``x`` on the device."""
        torch = self.torch
        maxima = np.empty((len(x), len(strides)))
        ppv = np.empty_like(maxima)
        k = templates.shape[1]
        equal = np.all(lengths == lengths[0])
        for ids, stride, norm in _groups(strides, flags):
            n = self._starts(lengths, k, stride)
            width = int(n.max())
            # Shapelets that share a channel share its windows.
            ids = ids[np.argsort(dims[bounds[ids]], kind="stable")]
            for part, owners, at, row, column, chosen, cost in self._blocks(
                ids, bounds, dims, k, width
            ):
                size, deep = len(chosen), int(column.max()) + 1
                t = np.zeros((size, k, deep))
                t[row, :, column] = templates[at]
                t = self._put(t)
                cut = self._put(cutoffs[part])[:, None, None]
                chosen = torch.as_tensor(chosen, device=self.device)
                r, q = (torch.as_tensor(v, device=self.device) for v in (row, column))
                cases = max(1, self.max_values // cost)
                for s in range(0, len(x), cases):
                    block = slice(s, s + cases)
                    series = x[block].index_select(1, chosen).transpose(0, 1)
                    w = self._windows(series, stride, k, norm)
                    rows = w.shape[1]
                    out = torch.bmm(w.reshape(size, rows * width, k), t)
                    out = self._sum(out[r, :, q], owners)
                    out = out.reshape(len(part), rows, width)
                    total = self._put(n[block])[:, None]
                    if not equal:
                        bad = torch.arange(width, device=self.device) >= total
                        out.masked_fill_(bad[None], -np.inf)
                    where = np.ix_(np.arange(s, s + rows), part)
                    maxima[where] = out.amax(2).T.cpu().numpy()
                    share = (out > cut).sum(2).T.to(torch.float64)
                    ppv[where] = (share / total.to(torch.float64)).cpu().numpy()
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
        channel_sets,
        set_sizes,
        strides,
        flags,
        refs,
        fractions,
        rows,
    ):
        """MAX and PPV as (candidate, case) over ``rows``, and the PPV cutoffs."""
        bounds = np.concatenate(([0], np.cumsum(set_sizes)))
        templates, dims = _templates(
            values, offsets, channels, candidates, channel_sets, bounds, strides, flags
        )
        cutoffs = self.cutoffs(
            *_pad(values, offsets, channels, np.repeat(refs, set_sizes), dims),
            templates,
            bounds,
            strides,
            flags,
            fractions,
        )
        x, lengths = self._series(values, offsets, channels, rows)
        maxima, ppv = self.pool(
            x, lengths, dims, templates, bounds, strides, flags, cutoffs
        )
        return maxima.T.copy(), ppv.T.copy(), cutoffs

    def predict(
        self,
        values,
        offsets,
        channels,
        set_bounds,
        set_channels,
        templates,
        bounds,
        strides,
        flags,
        cutoffs,
    ):
        """MAX and PPV columns, as pooling._features returns them."""
        cases = np.arange(len(offsets) - 1)
        x, lengths = _pad(values, offsets, channels, cases)
        # The bounds can start part way through the packed arrays.
        set_bounds = np.asarray(set_bounds)
        dims = np.asarray(set_channels)[set_bounds[0] : set_bounds[-1]]
        templates = np.asarray(templates)[bounds[0] : bounds[-1]].reshape(len(dims), -1)
        return np.hstack(
            self.pool(
                self._put(x),
                lengths,
                dims,
                templates,
                set_bounds - set_bounds[0],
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
