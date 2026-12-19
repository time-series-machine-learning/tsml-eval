"""Fit time, predict time and fit memory of STRIDE, RDST and Shapeleter, all run on Hali single-threaded."""
import json
from pathlib import Path
import numpy as np, pandas as pd

REFS = pd.read_csv("refs168.csv")
S = Path("D:/Results/STC")


def cost(f):
    if not f.exists():
        return None
    lines = f.read_text().splitlines()
    h = lines[2].split(",")
    try:
        meta = json.loads(lines[1])
    except json.JSONDecodeError:
        meta = {}
    # compare.py: fit_s, predict_s, fit_memory_bytes (fit peak RSS minus baseline);
    # run_classification_experiment: line 3 fit ms, predict ms, memory bytes.
    fit = meta.get("fit_s", float(h[1]) / 1000)
    pred = meta.get("predict_s", float(h[2]) / 1000)
    mem = meta.get("fit_memory_bytes", float(h[4])) / 2**20
    return fit, pred, mem, meta.get("host", "")


SRC = {
    "UCR": {"STRIDE": (S / "C3-UCR-r0-29/ShapeletBased/STC-C3", 0),
            "RDST": (S / "Dilation-r1-29/ShapeletBased/RDST", 1),
            "Shapeleter": (Path("D:/Results/Shapeleter/UCR/ShapeletBased/Shapeleter"), 0)},
    "Multiverse": {"STRIDE": (S / "C3-Multiverse-r0-29/ShapeletBased/STC-C3", 0),
                   "RDST": (S / "Multiverse-r0/ShapeletBased/RDST", 0)},
}
for tag, arms in SRC.items():
    rows = []
    for ds in REFS[REFS.collection == tag].dataset:
        got = {a: cost(root / "Predictions" / ds / f"testResample{r}.csv") for a, (root, r) in arms.items()}
        if any(v is None for v in got.values()):
            continue
        for a, v in got.items():
            rows.append(dict(ds=ds, arm=a, fit=v[0], pred=v[1], mem=v[2]))
    df = pd.DataFrame(rows)
    n = df.ds.nunique()
    print(f"\n### {tag}: {n} problems with all arms")
    out = {}
    for a in arms:
        s = df[df.arm == a]
        out[a] = {"fit total h": s.fit.sum() / 3600, "fit median s": s.fit.median(), "fit max s": s.fit.max(),
                  "predict total min": s.pred.sum() / 60, "predict median s": s.pred.median(),
                  "fit mem median MB": s.mem.median(), "fit mem max MB": s.mem.max()}
    print(pd.DataFrame(out).round(2).to_string())
    w = df.pivot(index="ds", columns="arm", values="fit")
    for a in arms:
        if a != "STRIDE":
            r = w[a] / w["STRIDE"]
            print(f"  {a} / STRIDE fit time per problem: median {r.median():.2f}, faster than STRIDE on {(r < 1).sum()}/{len(r)}")
    wm = df.pivot(index="ds", columns="arm", values="mem")
    for a in arms:
        if a != "STRIDE":
            print(f"  {a} / STRIDE fit memory per problem: median {(wm[a] / wm['STRIDE'].clip(lower=1)).median():.2f}")
    top = w.sort_values("STRIDE").tail(5).round(0)
    print("  slowest for STRIDE (s):"); print(top.to_string())
