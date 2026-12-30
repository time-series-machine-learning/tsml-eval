"""Section 5 of HYDRA_KNEEPAD.md, from the files beside this script."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).parent
FAMILY = ["RDST", "MR-Hydra", "STC", "HC2"]
p = pd.read_csv(HERE / "predictions.csv.gz")
fits = pd.read_csv(HERE / "fits.csv")
top = pd.read_csv(HERE / "shapelets.csv")
p["right"] = p[["p0", "p1", "p2"]].to_numpy().argmax(axis=1) == p["class"]
keys = ["exercise", "method", "repeat", "patient"]
people = p.groupby([*keys, "class"]).right.mean().groupby(keys).mean()
people = people.groupby(["exercise", "method", "patient"]).mean()


def compare(exercise, a, b):
    """Mean difference, patients better and worse, and the Wilcoxon p."""
    x, y = people[exercise, a], people[exercise, b]
    d = (x - y).round(9)
    return d.mean(), (d > 0).sum(), (d < 0).sum(), wilcoxon(d).pvalue


def show(name, r, extra=""):
    print(f"  {name:36s} {100 * r[0]:+6.2f}  {r[1]}/{r[2]}  p={r[3]:.4f}{extra}")


for e in ("Squat", "Extension"):
    print(f"\n{e}: balanced accuracy a patient, difference in points, better/worse")
    rows = [compare(e, "STRIDER", m) for m in FAMILY]
    order = np.argsort([r[3] for r in rows])
    holm, high = {}, 0.0
    for k, i in enumerate(order):
        high = max(high, min(1, (len(rows) - k) * rows[i][3]))
        holm[i] = high
    for i, m in enumerate(FAMILY):
        show(f"STRIDER v {m}", rows[i], f"  Holm {holm[i]:.4f}")
    show("STRIDER v STRIDER-OneChannel", compare(e, "STRIDER", "STRIDER-OneChannel"))
    show("HC2.1 v HC2", compare(e, "HC2.1", "HC2"))
    for leg in ("injured", "healthy"):
        show(f"STRIDER v no {leg} leg", compare(e, "STRIDER", f"STRIDER-no-{leg}"))

    t = top[top.exercise == e]
    print(f"  shapelets with channels on both legs: {100 * (t.legs == 2).mean():.1f}%")
    parts = t.assign(channel=t.channels.str.split(";")).explode("channel")
    # Each shapelet counts once, shared equally between its channels.
    parts["share"] = 1 / parts.groupby(level=0).channel.transform("size")
    parts["sensor"] = parts.channel.str.rsplit(n=2).str[0]
    parts["axis"] = parts.channel.str.split().str[-2:].str.join(" ")
    share = 100 * parts.groupby("sensor").share.sum() / len(t)
    loss = {s: 100 * compare(e, "STRIDER", f"STRIDER-no-{s.replace(' ', '-')}")[0]
            for s in share.index}
    table = pd.DataFrame({"share %": share, "loss when removed": loss})
    print(table.sort_values("share %", ascending=False).round(2).to_string())
    print("  rank correlation of share and loss:",
          round(spearmanr(table["share %"], table["loss when removed"])[0], 2))
    for c in range(3):
        mine = parts[parts["class"] == c]
        s = mine.groupby(["sensor", "axis"]).share.sum() / mine.share.sum() * 100
        text = ", ".join(f"{' '.join(k)} {v:.0f}%" for k, v in s.nlargest(4).items())
        print(f"  class {c}, {mine.share.sum() / len(t):.0%} of shapelets: {text}")

print("\nRepeat 0 only (8 fits at once): mean seconds and largest GB")
f = fits[(fits.repeat == 0) & ~fits.method.str.startswith("STRIDER-no")]
g = f.groupby(["exercise", "method"])
out = g[["fit_s", "predict_s"]].mean().round(1)
out["peak GB"] = (g[["fit_peak_bytes", "predict_peak_bytes"]].max().max(axis=1) / 1e9).round(1)
print(out.to_string())
