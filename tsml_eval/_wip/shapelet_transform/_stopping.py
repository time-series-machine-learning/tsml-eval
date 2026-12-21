"""Stop drawing candidates once the ridge head's leave-one-out loss levels off.

Study C (NEXT_EXPERIMENTS.md). At checkpoints about sqrt(2) apart, from 2,000
draws, the current dictionary's training features (MAX and PPV of every
retained slot, as the batch selection holds them) are standardised and fitted
by the prevalidated ridge. Drawing stops when its leave-one-out log loss has
not improved on the best so far by ``tolerance`` (relative), and by at least
``floor`` (absolute), at ``patience`` checkpoints in a row. The floor matters on
easy problems, where the loss falls towards zero by large relative steps that
change no prediction. The class floor top-ups still run afterwards.

The leave-one-out estimate is optimistic: the shapelets were selected on all
training cases, held-out case included.
"""

from time import perf_counter

import numpy as np
from sklearn.preprocessing import StandardScaler

from ._probability_heads import PrevalidatedRidge


def checkpoints(limit, first=2000, ratio=np.sqrt(2), step=100):
    """Draw counts at which to check, multiples of ``step`` below ``limit``."""
    points = []
    k = 0
    while True:
        point = int(round(first * ratio**k / step)) * step
        if point >= limit:
            return points
        if not points or point > points[-1]:
            points.append(point)
        k += 1


class LooStopper:
    """Decide at each checkpoint whether to keep drawing.

    Parameters
    ----------
    limit : int
        The maximum number of draws. No check is made at the limit itself.
    patience : int, default=2
        Checkpoints in a row without improvement before stopping.
    tolerance : float, default=0.01
        Relative improvement on the best loss so far that counts.
    floor : float, default=0.001
        Smallest absolute improvement in log loss that counts.
    """

    def __init__(self, limit, patience=2, tolerance=0.01, floor=0.001):
        self.limit = limit
        self.patience = patience
        self.tolerance = tolerance
        self.floor = floor
        self.points = set(checkpoints(limit))
        self.trace = []
        self.best = np.inf
        self.stale = 0
        self.seconds = 0.0

    def due(self, draws):
        """Whether ``draws`` is a checkpoint."""
        return draws in self.points

    def check(self, draws, features, y):
        """Record the loss at this checkpoint and return True to stop.

        ``features`` holds one row per training case.
        """
        start = perf_counter()
        X = np.nan_to_num(features, nan=-1, posinf=-1, neginf=-1)
        loss = (
            PrevalidatedRidge().fit(StandardScaler().fit_transform(X), y).best_loss_
            if X.shape[1] and len(np.unique(y)) > 1
            else np.inf
        )
        first = not np.isfinite(self.best)
        margin = 0.0 if first else max(self.tolerance * self.best, self.floor)
        if loss < self.best - margin:
            self.best, self.stale = loss, 0
        else:
            self.stale += 1
        self.trace.append([int(draws), int(X.shape[1] // 2), float(loss)])
        self.seconds += perf_counter() - start
        return self.stale >= self.patience

    def stats(self, drawn):
        """Results-file metadata."""
        return dict(
            stopping="loo",
            stop_patience=self.patience,
            stop_tolerance=self.tolerance,
            stop_floor=self.floor,
            stop_limit=int(self.limit),
            stop_trace=self.trace,
            stopped=bool(drawn < self.limit),
            draws_used=int(drawn),
            stop_check_s=self.seconds,
        )
