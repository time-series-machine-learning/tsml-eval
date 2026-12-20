"""Training-only proposal policies for the C3 split-zero sampling experiment."""

import numpy as np
from scipy.special import betainc

from ._batch_shapelet_transform import _channel_template


def weights(bad, total):
    """Downweight a region only when the posterior favours a bad majority."""
    q = betainc(2 + total - bad, 2 + bad, 0.5)
    return 1 - 0.9 * np.maximum(0, 2 * q - 1)


def pick(cumulative, u):
    """Select a positive-mass interval with the original uniform quantile."""
    total = cumulative[-1]
    return cumulative.searchsorted(min(u * total, np.nextafter(total, 0)), side="right")


def location(size, radius, weight, u):
    """Sample starts using the number of feasible centres in each relative bin."""
    n = size - 2 * radius
    edges = ((np.arange(11) * size + 9) // 10 - radius).clip(0, n)
    mass = np.cumsum(np.diff(edges) * weight)
    j = pick(mass, u)
    before = mass[j - 1] if j else 0.0
    pos = edges[j] + int((u * mass[-1] - before) / weight[j])
    return min(pos, edges[j + 1] - 1)


class Sampler:
    """Keep state for the initial proposal bank only, never the class top-ups."""

    def __init__(self, policy, sizes, channels, draws):
        if policy not in (
            "Uniform",
            "CovHard",
            "CovSoft",
            "SupChan",
            "SupLoc",
            "SupBoth",
        ):
            raise ValueError("Unknown C3 sampling policy")
        self.policy = policy
        self.sizes = sizes
        self.channels = channels
        self.pilot = max(1, draws // 5)
        self.visits = {}
        self.bins = np.empty(draws, dtype=np.int64)
        self.pair_scores = np.empty((draws, 2))
        self.channel_cdf = self.region_weights = None
        self.threshold = None
        self.total = np.zeros((channels, 10), dtype=np.int64)
        self.bad = np.zeros_like(self.total)

    def propose(self, first, draws, candidates, ids, strides):
        """Adjust coordinates after drawing dilation and before scoring."""
        for i, slot in enumerate(ids):
            case, length, pos, ch = candidates[slot]
            size = self.sizes[case]
            step = strides[slot]
            radius = (length // 2) * step
            if self.channel_cdf is not None:
                ch = pick(self.channel_cdf, draws[i, 0])
            if self.region_weights is not None:
                pos = location(size, radius, self.region_weights[ch], draws[i, 2])
            if self.policy.startswith("Cov"):
                key = (case, ch)
                if key not in self.visits:
                    self.visits[key] = np.zeros(size, dtype=np.int32)
                visits = self.visits[key]
                counts = visits[radius : size - radius]
                mass = counts == 0 if self.policy == "CovHard" else 1 / (1 + counts)
                cdf = np.cumsum(mass)
                if cdf[-1]:
                    pos = pick(cdf, draws[i, 2])
                visits[pos : pos + length * step : step] += 1
            candidates[slot, 2] = pos
            candidates[slot, 3] = ch
            self.bins[first + i] = (pos + radius) * 10 // size

    def update(self, bank, y, stop):
        """Freeze class medians at the pilot boundary, then update every 100 draws."""
        if not self.policy.startswith("Sup") or stop < self.pilot or stop == bank.draws:
            return
        start = 0 if self.threshold is None else stop - 100
        if self.threshold is None:
            assert stop == self.pilot
            labels = y[bank.sources[:stop]]
            scores = bank.scores[:stop]
            self.threshold = np.full(len(np.unique(y)), np.median(scores))
            for label in np.unique(labels):
                group = scores[labels == label]
                if len(group) >= 5:
                    self.threshold[label] = np.median(group)
        idx = slice(start, stop)
        cells = bank.candidates[idx, 3], self.bins[idx]
        below = bank.scores[idx] < self.threshold[y[bank.sources[idx]]]
        np.add.at(self.total, cells, 1)
        np.add.at(self.bad, cells, below)
        if self.policy in ("SupChan", "SupBoth"):
            self.channel_cdf = weights(self.bad.sum(1), self.total.sum(1)).cumsum()
        if self.policy in ("SupLoc", "SupBoth"):
            self.region_weights = weights(self.bad, self.total)

    def finish(self, model, bank, labels, retained, values, offsets):
        """Save proposal-level diagnostics, including rejected draws."""
        case, length, start, channel = bank.candidates.T
        cells = channel * 10 + self.bins
        model.sampling_trace_ = dict(
            draw=np.arange(bank.draws),
            case=case,
            label=labels[case],
            channel=channel,
            start=start,
            length=length,
            stride=bank.strides,
            normalised=bank.normalised,
            reference=bank.refs,
            region=self.bins,
            max_score=self.pair_scores[:, 0],
            ppv_score=self.pair_scores[:, 1],
            retained=np.isin(np.arange(bank.draws), retained),
        )
        coords = np.column_stack((case, channel, start, bank.strides, bank.normalised))
        unique = set()
        for j, (source, n, pos, ch) in enumerate(bank.candidates):
            step, norm = bank.strides[j], bank.normalised[j]
            template, _ = _channel_template(
                values,
                offsets,
                self.channels,
                source,
                bank.channel_sets[j, :1],
                pos,
                n,
                step,
                norm,
            )
            unique.add((ch, step, norm, template.tobytes()))
        model.pool_stats_.update(
            duplicate_templates=bank.draws - len(unique),
            policy=self.policy,
            distinct_regions=len(np.unique(cells)),
            distinct_case_regions=len(np.unique(case * self.channels * 10 + cells)),
            repeated_proposals=bank.draws - len(np.unique(coords, axis=0)),
            retained_regions=len(np.unique(cells[retained])),
            retained_channels=len(np.unique(channel[retained])),
        )
