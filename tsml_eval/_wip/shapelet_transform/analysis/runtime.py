"""Fit and predict times on UCR: Shapeleter on Hali and Iridis 6, STRIDE (C3), C2 and RDST on Hali.

All runs are single-threaded (n_jobs 1, NUMBA_NUM_THREADS 1 in the Hali configs). Times are
wall clock from the results files, so for one thread they approximate CPU time. Run from
this folder: python analysis/runtime.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REFS = pd.read_csv(Path(__file__).parent / "refs168.csv")
UCR = REFS[REFS.collection == "UCR"].dataset.tolist()
S = Path("D:/Results/STC")
SH_HALI = Path("D:/Results/Shapeleter/UCR/ShapeletBased/Shapeleter")
SH_IRIDIS = Path("D:/Results/Shapeleter/Iridis6-20261219-2140/UCR/ShapeletBased/Shapeleter")


def cost(root, ds, r):
    f = root / "Predictions" / ds / f"testResample{r}.csv"
    if not f.exists():
        return None
    lines = f.read_text().splitlines()
    h = lines[2].split(",")
    try:
        meta = json.loads(lines[1])
    except json.JSONDecodeError:
        meta = {}
    # compare.py stores fit_s, predict_s and fit_memory_bytes in line 2; the standard
    # experiment writes fit ms, predict ms and memory bytes in line 3.
    fit = meta.get("fit_s", float(h[1]) / 1000)
    pred = meta.get("predict_s", float(h[2]) / 1000)
    mem = meta.get("fit_memory_bytes", float(h[4])) / 2**20
    return fit, pred, mem


def gmean(x):
    return float(np.exp(np.mean(np.log(x))))


# 1. Same Shapeleter task on both clusters.
rows = []
for ds in UCR:
    for r in range(30):
        a, b = cost(SH_HALI, ds, r), cost(SH_IRIDIS, ds, r)
        if a and b:
            rows.append(dict(ds=ds, r=r, fit_h=a[0], fit_i=b[0], pred_h=a[1], pred_i=b[1], mem_h=a[2], mem_i=b[2]))
sh = pd.DataFrame(rows)
fr = sh.fit_i / sh.fit_h
print(f"### Shapeleter, same task on both clusters: {len(sh)} (problem, resample) pairs, {sh.ds.nunique()} problems")
print(f"Iridis 6 / Hali fit time: geometric mean {gmean(fr):.2f}, median {fr.median():.2f}, "
      f"IQR {fr.quantile(0.25):.2f}-{fr.quantile(0.75):.2f}, totals {sh.fit_i.sum() / sh.fit_h.sum():.2f} "
      f"({sh.fit_h.sum() / 3600:.1f} h Hali, {sh.fit_i.sum() / 3600:.1f} h Iridis); Iridis faster on {(fr < 1).sum()}/{len(fr)}")
small = sh.fit_h < 30
print(f"  tasks under 30 s on Hali: ratio {gmean(fr[small]):.2f} (n={small.sum()}); 30 s and over: {gmean(fr[~small]):.2f} (n={(~small).sum()})")
pr = (sh.pred_i / sh.pred_h).replace([np.inf, 0], np.nan).dropna()
print(f"Iridis 6 / Hali predict time: geometric mean {gmean(pr):.2f}, totals {sh.pred_i.sum() / sh.pred_h.sum():.2f}")
print(f"fit memory MB, median: Hali {sh.mem_h.median():.0f}, Iridis {sh.mem_i.median():.0f}")
k = gmean(fr)

# 2. Hali, resample 0: STRIDE, C2, Shapeleter; RDST from the Hali dilation study (resample 1).
arms = {"STRIDE (C3)": (S / "C3-UCR-r0-29/ShapeletBased/STC-C3", 0),
        "C2": (S / "RotFHeads-UCR-r0-29/ShapeletBased/STC-C2", 0),
        "RDST": (S / "Dilation-r1-29/ShapeletBased/RDST", 1),
        "Shapeleter (Hali)": (SH_HALI, 0),
        "Shapeleter (Iridis 6)": (SH_IRIDIS, 0)}
rows = []
for ds in UCR:
    got = {a: cost(root, ds, r) for a, (root, r) in arms.items()}
    if any(v is None for v in got.values()):
        continue
    for a, v in got.items():
        rows.append(dict(ds=ds, arm=a, fit=v[0], pred=v[1], mem=v[2]))
df = pd.DataFrame(rows)
print(f"\n### One resample per problem, {df.ds.nunique()} problems with every arm")
out = {}
for a in arms:
    s = df[df.arm == a]
    out[a] = {"fit total h": s.fit.sum() / 3600, "fit median s": s.fit.median(), "fit max s": s.fit.max(),
              "predict total min": s.pred.sum() / 60, "fit mem median MB": s.mem.median(), "fit mem max MB": s.mem.max()}
print(pd.DataFrame(out).round(2).to_string())
w = df.pivot(index="ds", columns="arm", values="fit")
for a in ("C2", "RDST", "Shapeleter (Hali)", "Shapeleter (Iridis 6)"):
    q = w[a] / w["STRIDE (C3)"]
    print(f"  {a} / STRIDE fit, per problem: geometric mean {gmean(q):.2f}, totals {w[a].sum() / w['STRIDE (C3)'].sum():.2f}")

# 3. Whole runs: every resample available, Iridis times converted to Hali-equivalent with k.
print("\n### All resamples so far (fit hours; Shapeleter Iridis also shown as Hali-equivalent)")
for name, root in (("STRIDE (C3)", S / "C3-UCR-r0-29/ShapeletBased/STC-C3"),
                   ("C2", S / "RotFHeads-UCR-r0-29/ShapeletBased/STC-C2"),
                   ("Shapeleter (Iridis 6)", SH_IRIDIS)):
    v = [cost(root, ds, r) for ds in UCR for r in range(30)]
    v = [x for x in v if x]
    tot = sum(x[0] for x in v) / 3600
    extra = f", Hali-equivalent {tot / k:.1f} h" if "Iridis" in name else ""
    print(f"  {name}: {len(v)} tasks, {tot:.1f} h, {tot / len(v) * 60:.1f} min per task{extra}")
