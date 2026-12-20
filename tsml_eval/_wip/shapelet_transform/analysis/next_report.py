"""Analyse the next studies (NEXT_EXPERIMENTS.md): more draws and random channel counts.

Reads the Iridis 6 results after extraction to D:/Results/STC/C3Next-{UCR,Multiverse}-r0
and compares every arm with STC-C3 from the same run. Also checks the Iridis STC-C3
against Hali's split 0 of C3-STRIDE-0.1. Run from the shapelet_transform folder:

    python analysis/next_report.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[3])]
sys.argv = [sys.argv[0], "none"]
from analysis.ready_report import DS, S, frame, st, table  # noqa: E402

SHAPELETER = Path("D:/Results/Shapeleter/Iridis6-20261219-2140/UCR/ShapeletBased/Shapeleter")
ARMS = {
    "UCR": ["STC-C3", "STC-C3-D20K", "STC-C3-D40K"],
    "Multiverse": ["STC-C3", "STC-C3-D20K", "STC-C3-D40K", "STC-C3-MCR3", "STC-C3-MCR8"],
}


def rows(path):
    return path.read_text().splitlines()[3:]


def fit_seconds(path):
    lines = path.read_text().splitlines()
    try:
        return json.loads(lines[1]).get("fit_s", np.nan)
    except json.JSONDecodeError:
        return float(lines[2].split(",")[1]) / 1000


for coll, arms in ARMS.items():
    study = f"C3Next-{coll}-r0"
    if not (S / study).exists():
        print(f"\n{study}: not on the desktop yet")
        continue

    # 1. Reproducibility: Iridis STC-C3 against Hali's split 0, test and train files.
    iridis, hali = st(study, "STC-C3"), st(f"C3-{coll}-r0-29", "STC-C3")
    same = differ = missing = 0
    for ds in DS[coll]:
        for split in ("test", "train"):
            a = iridis / "Predictions" / ds / f"{split}Resample0.csv"
            b = hali / "Predictions" / ds / f"{split}Resample0.csv"
            if not (a.exists() and b.exists()):
                missing += 1
            elif rows(a) == rows(b):
                same += 1
            else:
                differ += 1
    print(f"\n### {coll}: Iridis STC-C3 vs Hali split 0 prediction rows: identical {same}, "
          f"different {differ}, missing {missing}")

    # 2. Every arm against the same-run baseline.
    roots = {a: st(study, a) for a in arms}
    pairs = [(a, "STC-C3") for a in arms[1:]]
    df = frame(roots, DS[coll], [0])
    table(df, f"{coll} split 0, next studies against STC-C3 (same run)", pairs)
    for suffix in ("-Class", "-PreVal"):
        alt = {a + suffix: st(study, a + suffix) for a in arms}
        table(frame(alt, DS[coll], [0]), f"{coll} split 0, {suffix[1:]} outputs",
              [(a + suffix, "STC-C3" + suffix) for a in arms[1:]])

    # 3. Cost: fit time relative to the baseline, per problem.
    fits = {a: [] for a in arms}
    for ds in sorted(set(df.ds)):
        for a in arms:
            fits[a].append(fit_seconds(roots[a] / "Predictions" / ds / "testResample0.csv"))
    base = np.array(fits["STC-C3"])
    for a in arms[1:]:
        r = np.array(fits[a]) / base
        print(f"  {a} / STC-C3 fit time: geometric mean {np.exp(np.nanmean(np.log(r))):.2f}, "
              f"total {np.nansum(fits[a]) / np.nansum(base):.2f}")

    # 4. UCR target set: problems where Shapeleter beats STRIDE by more than 2 points.
    if coll == "UCR" and SHAPELETER.exists():
        both = frame({"STRIDE": st("C3-UCR-r0-29", "STC-C3"), "Shapeleter": SHAPELETER},
                     DS["UCR"], range(30))
        m = both[both.arm != "Majority"].groupby(["ds", "arm"]).bal.mean().unstack()
        target = sorted(m.index[(m.Shapeleter - m.STRIDE) * 100 > 2])
        print(f"\n  target set ({len(target)}): {', '.join(target)}")
        table(df[df.ds.isin(target)], "UCR split 0 on the Shapeleter-win problems", pairs)
