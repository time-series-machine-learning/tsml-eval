"""Build the pools of the shapelet transfer study (SHAPELET_POOL.md).

    python -m tsml_eval._wip.shapelet_transform.build_shapelet_pool part DATA OUT NAME...
    python -m tsml_eval._wip.shapelet_transform.build_shapelet_pool merge OUT LIST

``part`` fits the STRIDE 0.4 transform on the default training split of each problem and
writes its best shapelets to OUT/parts. ``merge`` joins the parts of every problem in
LIST into OUT/pool.npz and writes the control, OUT/random.npz. Test cases are not read.
"""

import sys
from pathlib import Path

import numpy as np

from tsml_eval._wip.shapelet_transform._class_floor import BASE, ClassFloorTransform
from tsml_eval._wip.shapelet_transform._shapelet_pool import (
    POINTS,
    ShapeletPool,
    drop_similar,
    random_shapes,
    unit_shapes,
)

# Shapes taken from each problem, and random ones for each representation.
PER_PROBLEM = 300
RANDOM = 10000


def best_shapes(X, y, size=PER_PROBLEM, **options):
    """The best distinct shapes of one training set, taking the classes in turn."""
    settings = dict(
        points=POINTS,
        n_shapelet_samples=10000,
        random_state=0,
        min_per_class=100,
        design=BASE,
        hilbert=True,
        diff=True,
        lean=True,
        score_cases=1000,
        max_shapelets=min(10 * len(y), 2000),
    )
    t = ClassFloorTransform(**{**settings, **options}).fit(X, y)
    shapes = unit_shapes([s[-1] for s in t.shapelets])
    rep = np.array([s[3] // t._channel_block for s in t.shapelets])
    scores = np.array([s[0] for s in t.shapelets])
    labels = np.array([s[5] for s in t.shapelets])
    order = np.argsort(-scores, kind="stable")
    turn = np.empty(len(order), dtype=np.int64)
    for label in np.unique(labels):
        mine = order[labels[order] == label]
        turn[mine] = np.arange(len(mine))
    # Best of each class first, by score within a turn. Flat shapes are no use.
    order = order[np.argsort(turn[order], kind="stable")]
    order = order[shapes[order].any(axis=1)]
    keep = np.zeros(len(order), dtype=bool)
    for r in np.unique(rep):
        ids = np.flatnonzero(rep[order] == r)
        keep[ids] = drop_similar(shapes[order[ids]])
    order = order[keep][:size]
    return shapes[order], rep[order]


def part(data, out, names):
    """Write one file of shapes per problem, skipping those already there."""
    from tsml_eval.utils.datasets import load_experiment_data

    folder = Path(out) / "parts"
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = folder / f"{name}.npz"
        if path.exists():
            continue
        X, y = load_experiment_data(data, name, 0, False)[:2]
        if X.shape[2] < 2 * POINTS:
            # 0.4 uses fewer points here, so these shapes would not match the others.
            shapes, rep = np.empty((0, POINTS)), np.empty(0, dtype=np.int64)
        else:
            shapes, rep = best_shapes(X, y)
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, shapes=shapes, representation=rep)
        temporary.replace(path)
        print(name, len(shapes), np.bincount(rep, minlength=3), flush=True)


def merge(out, listing):
    """Join the parts of every listed problem, and write the random control."""
    out = Path(out)
    names = [n.strip() for n in open(listing) if n.strip()]
    missing = [n for n in names if not (out / "parts" / f"{n}.npz").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} problems have no part: {missing}")
    parts = {}
    for name in names:
        with np.load(out / "parts" / f"{name}.npz") as f:
            parts[name] = f["shapes"], f["representation"]
    info = {"per_problem": PER_PROBLEM, "problems": len(names)}
    pools = {
        "pool": ShapeletPool.build(parts, info=info),
        "random": ShapeletPool.build(
            {"random-walk": random_shapes(RANDOM)}, info={"per_representation": RANDOM}
        ),
    }
    for name, pool in pools.items():
        pool.save(out / f"{name}.npz")
        sizes = pool.keep.sum(axis=1)
        print(f"{name}: {len(pool.shapes)} shapes, {sizes.min()} to {sizes.max()} usable")


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "part":
        part(args[0], args[1], args[2:])
    elif command == "merge":
        merge(*args)
    else:
        raise SystemExit(__doc__)
