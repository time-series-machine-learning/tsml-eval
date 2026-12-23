"""STRIDE 0.4 with candidates from a pool of shapelets of other problems.

A side study of transfer learning (SHAPELET_POOL.md). Only the shapes of some
candidates change. A pool candidate keeps the class, channel, dilation, normalisation
flag, PPV reference and cutoff quantile of the draw it replaces, and is scored, selected
and used like any other, so the arms are paired draw by draw.
"""

import json
import os
from pathlib import Path

import numpy as np
from aeon.classification.base import BaseClassifier

from ._class_floor import BASE, ClassFloorTransform, _Reserve, add_representations

REPRESENTATIONS = ("raw", "diff", "hilbert")
POINTS = 11
# Two shapes of one representation are near duplicates above this correlation.
SIMILAR = 0.95

# Problems that share recordings or a source collection. A problem never sees shapelets
# of its own family. Any problem not listed is a family of its own.
FAMILIES = {
    "Aconity": ("AconityMINIPrinterLarge_eq", "AconityMINIPrinterSmall_eq"),
    "Asphalt": (
        "AsphaltObstaclesUni_eq",
        "AsphaltPavementTypeUni_eq",
        "AsphaltRegularityUni_eq",
    ),
    "Cricket": ("CricketX", "CricketY", "CricketZ"),
    "Dodger": ("DodgerLoopDay_nmv", "DodgerLoopGame_nmv", "DodgerLoopWeekend_nmv"),
    "EOG": ("EOGHorizontalSignal", "EOGVerticalSignal"),
    "Faces": ("FaceAll", "FaceFour", "FacesUCR"),
    "Flood": ("FloodModeling1_disc", "FloodModeling2_disc", "FloodModeling3_disc"),
    "Ford": ("FordA", "FordB"),
    "GestureMidAir": (
        "GestureMidAirD1_eq",
        "GestureMidAirD2_eq",
        "GestureMidAirD3_eq",
    ),
    "GesturePebble": ("GesturePebbleZ1_eq", "GesturePebbleZ2_eq"),
    "GunPoint": (
        "GunPoint",
        "GunPointAgeSpan",
        "GunPointMaleVersusFemale",
        "GunPointOldVersusYoung",
    ),
    "Hands": (
        "DistalPhalanxOutlineAgeGroup",
        "DistalPhalanxOutlineCorrect",
        "DistalPhalanxTW",
        "HandOutlines",
        "MiddlePhalanxOutlineAgeGroup",
        "MiddlePhalanxOutlineCorrect",
        "MiddlePhalanxTW",
        "PhalangesOutlinesCorrect",
        "ProximalPhalanxOutlineAgeGroup",
        "ProximalPhalanxOutlineCorrect",
        "ProximalPhalanxTW",
    ),
    "HouseholdDevices": (
        "Computers",
        "ElectricDevices",
        "LargeKitchenAppliances",
        "RefrigerationDevices",
        "ScreenType",
        "SmallKitchenAppliances",
    ),
    "InsectEPG": ("InsectEPGRegularTrain", "InsectEPGSmallTrain"),
    "Lightning": ("Lightning2", "Lightning7"),
    "MPEG7": ("BeetleFly", "BirdChicken", "ShapesAll"),
    "MelbournePedestrians": ("Chinatown", "MelbournePedestrian_nmv"),
    "MixedShapes": ("ArrowHead", "MixedShapesRegularTrain", "MixedShapesSmallTrain"),
    "NonInvasiveECG": ("NonInvasiveFetalECGThorax1", "NonInvasiveFetalECGThorax2"),
    "Pigs": ("PigAirwayPressure", "PigArtPressure", "PigCVP"),
    "REFIT": ("FreezerRegularTrain", "FreezerSmallTrain", "HouseTwenty"),
    "SemgHand": ("SemgHandGenderCh2", "SemgHandMovementCh2", "SemgHandSubjectCh2"),
    "SonyAIBO": ("SonyAIBORobotSurface1", "SonyAIBORobotSurface2"),
    "ToeSegmentation": ("ToeSegmentation1", "ToeSegmentation2"),
    "UWave": (
        "UWaveGestureLibraryAll",
        "UWaveGestureLibraryX",
        "UWaveGestureLibraryY",
        "UWaveGestureLibraryZ",
    ),
    "Wiimote": (
        "AllGestureWiimoteX_eq",
        "AllGestureWiimoteY_eq",
        "AllGestureWiimoteZ_eq",
        "PickupGestureWiimoteZ_eq",
        "ShakeGestureWiimoteZ_eq",
    ),
    "Words": ("FiftyWords", "WordSynonyms"),
    "Worms": ("Worms", "WormsTwoClass"),
}
_FAMILY = {name: family for family, names in FAMILIES.items() for name in names}


def family_of(problem):
    """The family of a problem: its own name unless FAMILIES lists it."""
    return _FAMILY.get(problem, problem)


def unit_shapes(shapes):
    """Z-normalise each row. Rows with no variation come out as zeros."""
    shapes = np.asarray(shapes, dtype=np.float64)
    centred = shapes - shapes.mean(axis=1, keepdims=True)
    std = centred.std(axis=1, keepdims=True)
    flat = std <= 1e-8 * np.maximum(1.0, np.abs(shapes).max(axis=1, keepdims=True))
    return np.where(flat, 0.0, centred / np.where(flat, 1.0, std))


def drop_similar(shapes, limit=SIMILAR):
    """Rows to keep, taking each in order unless it is close to one already kept."""
    alive = np.ones(len(shapes), dtype=bool)
    unit = shapes / np.sqrt(shapes.shape[1])
    for i in range(len(shapes)):
        if alive[i]:
            later = unit[i + 1 :] @ unit[i]
            alive[i + 1 :] &= later <= limit
    return alive


class ShapeletPool:
    """Z-normalised shapes with the representation and problem each came from.

    ``allowed(problem)`` gives the shapes a problem may use. Near duplicates are
    dropped after its family is taken out, so a shape is not lost because its closest
    match belongs to that family.
    """

    def __init__(self, shapes, representation, problem, families, keep, info=None):
        self.shapes = shapes
        self.representation = representation
        self.problem = problem
        self.families = families
        self.keep = keep
        self.info = info or {}

    @classmethod
    def build(cls, parts, random_state=0, info=None):
        """Join {problem: (shapes, representation)}, each part best shape first."""
        names = sorted(parts)
        order = np.random.default_rng(random_state).permutation(len(names))
        rows = [
            (rank, int(tie), p, rank)
            for p, tie in zip(range(len(names)), order)
            for rank in range(len(parts[names[p]][0]))
        ]
        # The best shape of every problem first, then the second, and so on.
        rows.sort()
        shapes = np.array([parts[names[p]][0][i] for _, _, p, i in rows])
        rep = np.array([parts[names[p]][1][i] for _, _, p, i in rows])
        problem = np.array([names[p] for _, _, p, _ in rows])
        family = np.array([family_of(n) for n in problem])
        # The last row, "", serves a problem whose family is not in the pool.
        families = [*sorted(set(family)), ""]
        keep = np.zeros((len(families), len(shapes)), dtype=bool)
        for f, name in enumerate(families):
            for r in range(len(REPRESENTATIONS)):
                ids = np.flatnonzero((rep == r) & (family != name))
                keep[f, ids] = drop_similar(shapes[ids])
        return cls(shapes, rep, problem, families, keep, info)

    def save(self, path):
        """Write one .npz file."""
        np.savez_compressed(
            path,
            shapes=self.shapes.astype(np.float32),
            representation=self.representation.astype(np.int8),
            problem=self.problem.astype(str),
            families=np.array(self.families, dtype=str),
            keep=self.keep,
            info=json.dumps(self.info),
        )

    @classmethod
    def load(cls, path):
        """Read a file written by save."""
        with np.load(path, allow_pickle=False) as f:
            return cls(
                unit_shapes(f["shapes"]),
                f["representation"].astype(np.int64),
                f["problem"],
                f["families"].tolist(),
                f["keep"],
                json.loads(str(f["info"])),
            )

    def allowed(self, problem):
        """Shape numbers per representation, none from the family of ``problem``."""
        family = family_of(problem)
        row = self.families.index(family if family in self.families else "")
        ids = np.flatnonzero(self.keep[row])
        if any(family_of(p) == family for p in np.unique(self.problem[ids])):
            raise ValueError(f"The pool for {problem} holds shapes of its own family")
        return [ids[self.representation[ids] == r] for r in range(len(REPRESENTATIONS))]


def random_shapes(n, seed=0, points=POINTS):
    """The control pool: ``n`` shapes per representation of random walks.

    Each is a dilated window of a new random walk, or of its first difference or Hilbert
    transform, made by STRIDE's own code. No problem is involved.
    """
    rng = np.random.default_rng([seed, 20])
    length = 200
    walks = np.cumsum(rng.normal(size=(n, 1, length)), axis=-1)
    X = add_representations(walks, diff=True, hilbert=True)
    limit = np.log2((length - 1) // (points - 1))
    shapes, rep = [], []
    for r in range(len(REPRESENTATIONS)):
        stride = (2.0 ** (rng.random(n) * limit)).astype(int)
        start = (rng.random(n) * (length - (points - 1) * stride)).astype(int)
        at = start[:, None] + stride[:, None] * np.arange(points)
        shapes.append(X[np.arange(n)[:, None], r, at])
        rep.append(np.full(n, r))
    return unit_shapes(np.concatenate(shapes)), np.concatenate(rep)


class _PoolBank(_Reserve):
    """Draws where a share of the shapes come from a pool.

    The kernels read a template as a position in the packed training series. Pool shapes
    are given to them as short extra series, seen only while a batch is scored.
    """

    def __init__(self, design, draws, seed, pool, allowed, share, points, block):
        super().__init__(design, draws, seed)
        rng = np.random.default_rng([seed, 11])
        self.foreign = np.zeros(draws, dtype=bool)
        self.foreign[rng.permutation(draws)[: int(round(share * draws))]] = True
        shapes = pool.shapes
        if shapes.shape[1] != points:
            # Series too short for 11 points: resample the shape.
            old, new = np.linspace(0, 1, shapes.shape[1]), np.linspace(0, 1, points)
            shapes = unit_shapes([np.interp(new, old, s) for s in shapes])
        self.shapes = shapes
        # Every allowed shape is used once before any is used again.
        self.queue = [rng.permutation(ids) for ids in allowed]
        self.used = [0] * len(allowed)
        self.block = block
        self.shape_ids = np.full(draws, -1, dtype=np.int64)

    def _choose(self, ids, channels):
        for j, channel in zip(ids, channels):
            r = channel // self.block
            queue = self.queue[r]
            if not len(queue):
                raise ValueError(f"The pool has no {REPRESENTATIONS[r]} shapes")
            self.shape_ids[j] = queue[self.used[r] % len(queue)]
            self.used[r] += 1

    def score(
        self,
        values,
        offsets,
        channels,
        candidates,
        channel_sets,
        set_sizes,
        slots,
        y,
        counts,
        klog,
        scores,
        cache,
        strides,
        flags,
    ):
        ids = self.ids[slots]
        mine = np.flatnonzero(self.foreign[ids])
        rest = (counts, klog, scores)
        if len(mine):
            own = candidates[slots].copy()
            self._choose(ids[mine], own[mine, 3])
            n_cases = len(y)
            k = self.shapes.shape[1]
            spans = (k - 1) * strides[slots[mine]] + 1
            ends = offsets[-1] + np.cumsum(spans * channels)
            extra = np.zeros(ends[-1] - offsets[-1])
            moved = candidates.copy()
            for i, (m, span) in enumerate(zip(mine, spans)):
                slot, channel = slots[m], own[m, 3]
                first = ends[i] - offsets[-1] - span * channels + channel * span
                shape = self.shapes[self.shape_ids[ids[m]]]
                extra[first : first + span : strides[slot]] = shape
                moved[slot] = (n_cases + i, k, 0, channel)
            values = np.concatenate((values, extra))
            offsets = np.concatenate((offsets, ends))
            # An added series has the class of the case that its draw was given.
            y = np.concatenate((y, y[own[mine, 0]]))
            candidates = moved
        rows = self.rows
        if rows is None:
            self.rows = np.arange(len(self.refs_y))
        # The features are computed again for the kept shapelets, so none are cached.
        super().score(
            values,
            offsets,
            channels,
            candidates,
            channel_sets,
            set_sizes,
            slots,
            y,
            *rest,
            np.empty((0, len(y))),
            strides,
            flags,
        )
        self.rows = rows
        if len(mine):
            self.candidates[ids] = own

    def allocate(self, capacity, cache_rows, y):
        super().allocate(capacity, cache_rows, y)
        self.refs_y = y

    def template(self, j, values, offsets, n_channels, dims):
        if self.shape_ids[j] < 0:
            return super().template(j, values, offsets, n_channels, dims)
        shape = self.shapes[self.shape_ids[j]]
        template = unit_shapes(shape[None])[0] if self.normalised[j] else shape.copy()
        return template, np.argsort(-np.abs(template), kind="stable").astype(np.int32)


class PoolTransform(ClassFloorTransform):
    """ClassFloorTransform with ``share`` of the candidates from ``pool``."""

    # aeon resets a transform from its named parameters, so each one is listed.
    def __init__(
        self,
        pool,
        problem,
        share=1.0,
        points=POINTS,
        n_shapelet_samples=10000,
        random_state=0,
        min_per_class=100,
        design=BASE,
        hilbert=True,
        diff=True,
        lean=True,
        score_cases=1000,
        max_shapelets=None,
        alpha=0.0,
    ):
        self.pool = pool
        self.problem = problem
        self.share = share
        # alpha=0 rejects nothing. It makes the fit select from the bank again, which is
        # where the pool shapes are.
        if alpha != 0:
            raise ValueError("alpha must be 0")
        super().__init__(
            points=points,
            n_shapelet_samples=n_shapelet_samples,
            random_state=random_state,
            min_per_class=min_per_class,
            design=design,
            hilbert=hilbert,
            diff=diff,
            alpha=alpha,
            lean=lean,
            score_cases=score_cases,
            max_shapelets=max_shapelets,
        )

    def _make_bank(self, design, draws, seed):
        if not (self.lean and self.diff and self.hilbert):
            raise ValueError("The pool holds raw, difference and Hilbert shapes")
        if not hasattr(self, "_allowed"):
            self._allowed = self.pool.allowed(self.problem)
        bank = _PoolBank(
            design,
            draws,
            seed,
            self.pool,
            self._allowed,
            self.share,
            self.points,
            self._channel_block,
        )
        self._banks.append(bank)
        return bank

    def _fit_shapelets(self, X, y, cache_distance_vectors):
        self._banks = []
        out = super()._fit_shapelets(X, y, cache_distance_vectors)
        drawn = np.concatenate([bank.shape_ids for bank in self._banks])
        # The banks and the pool are not needed to predict.
        del self._banks
        # The pool shape of every kept shapelet, -1 for the problem's own.
        self.pool_ids_ = drawn[self.draw_ids_]
        return out


SHARES = {"Own": 0.0, "Pool": 1.0, "Half": 0.5, "Random": 1.0, "HalfRandom": 0.5}
# Training cases per class: all of them, 10 or 5.
SIZES = {"": None, "-N10": 10, "-N5": 5}
ARMS = {
    f"STRIDE-{arm}{suffix}": (arm, size)
    for suffix, size in SIZES.items()
    for arm in SHARES
}


def make_stride_pool(name, problem=None, random_state=0):
    """The arm called ``name``. STRIDE_POOL_DIR holds the files of build_shapelet_pool."""
    arm, size = ARMS[name]
    pool = None
    if SHARES[arm]:
        file = "random.npz" if arm.endswith("Random") else "pool.npz"
        pool = str(Path(os.environ["STRIDE_POOL_DIR"]) / file)
    return PooledStride(pool, problem, SHARES[arm], size, random_state)


def few_cases(y, size, seed):
    """At most ``size`` cases of each class, the same ones for every arm."""
    rng = np.random.default_rng([seed, 12])
    return np.sort(
        np.concatenate(
            [rng.permutation(np.flatnonzero(y == c))[:size] for c in np.unique(y)]
        )
    )


class PooledStride(BaseClassifier):
    """STRIDE 0.4 (STC-C3-Lean-S1000-K2000) for the pool study."""

    _tags = {"capability:multivariate": True, "X_inner_type": "numpy3D"}

    def __init__(
        self, pool=None, problem=None, share=0.0, cases_per_class=None, random_state=0
    ):
        self.pool = pool
        self.problem = problem
        self.share = share
        self.cases_per_class = cases_per_class
        self.random_state = random_state
        super().__init__()

    def _fit(self, X, y):
        from .dilation import point_counts
        from .heads import make_head

        if self.cases_per_class is not None:
            rows = few_cases(y, self.cases_per_class, self.random_state)
            X, y = X[rows], y[rows]
        options = dict(
            points=int(point_counts(X.shape[2], False)[0]),
            n_shapelet_samples=10000,
            random_state=self.random_state,
            min_per_class=100,
            design=BASE,
            hilbert=True,
            diff=True,
            lean=True,
            score_cases=1000,
            max_shapelets=min(10 * len(y), 2000),
        )
        if self.share:
            if not self.problem:
                raise ValueError("The pool arms need the problem's name")
            pool = self.pool
            if isinstance(pool, str):
                pool = ShapeletPool.load(pool)
            self.transform_ = PoolTransform(pool, self.problem, self.share, **options)
        else:
            self.transform_ = ClassFloorTransform(**options)
        self.head_, _ = make_head("STC-C1-SimpleRotF-PreVal", self.random_state)
        self.head_.fit(self._clean(self.transform_.fit_transform(X, y)), y)
        return self

    @staticmethod
    def _clean(Z):
        return np.nan_to_num(Z, copy=False, nan=-1, posinf=-1, neginf=-1)

    def _predict_proba(self, X):
        return self.head_.predict_proba(self._clean(self.transform_.transform(X)))

    def _predict(self, X):
        return self.classes_[self._predict_proba(X).argmax(axis=1)]
