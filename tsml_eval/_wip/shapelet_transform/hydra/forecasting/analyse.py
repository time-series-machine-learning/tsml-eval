"""Metrics and report for the STRIDER LSSH-98 run (brief HYDRA_FORECASTING.md, "Expected output" 2 and 4).

Reads <out>/<method>/Predictions/<series>/testResample0.csv, writes <out>/metrics.csv and <out>/report.md.
Comparators: the 12 stored TSFR methods (IntervalBasedTSML results/TSFR/{mse,mae}_mean.csv @ d053f545),
per series. sMAPE is not stored for them, so sMAPE ranks are among the STRIDER methods and Naive only.

    python analyse.py --out /local/ajb2u23/Results/Forecasting/strider-lssh98-r0
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METHODS = ["STRIDER", "d-STRIDER", "STRIDER-RankSplit", "d-STRIDER-RankSplit"]
TARGETS = ["d-DrCIF", "d-QUANT", "Ridge", "SCUM", "Naive"]


def smape(a, p):
    d = np.abs(a) + np.abs(p)
    return float(np.mean(np.divide(200 * np.abs(a - p), d, out=np.zeros_like(d), where=d != 0)))


def read(f):
    lines = f.read_text().splitlines()
    fit, pred, mem = (int(float(x)) for x in np.array(lines[2].split(","))[[1, 2, 4]])
    ap = np.array([[float(v) for v in ln.split(",")[:2]] for ln in lines[3:] if ln.strip()])
    return ap[:, 0], ap[:, 1], fit, pred, mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    inp = out / "inputs"
    names = (inp / "lssh98.txt").read_text().split()
    length = {}
    for line in open(inp / "tsfr100_series_d053f545.csv"):
        p = line.split(",")
        length[p[0]] = len([x for x in p[1:] if x.strip()])

    rows, missing = [], []
    for m in METHODS:
        for s in names:
            f = out / m / "Predictions" / s / "testResample0.csv"
            if not f.exists():
                missing.append((m, s))
                continue
            act, pr, fit, pred, mem = read(f)
            rows.append(dict(method=m, series=s, length=length[s], n_origins=len(act),
                             mse=float(np.mean((act - pr) ** 2)), mae=float(np.mean(np.abs(act - pr))),
                             smape=smape(act, pr), fit_seconds=fit / 1000, predict_seconds=pred / 1000,
                             peak_memory_gb=mem / 1e9))
    # Naive on the same origins, for sMAPE and as a check against the stored Naive
    data = {}
    for line in open(inp / "tsfr100_series_d053f545.csv"):
        p = line.rstrip("\n").split(",")
        data[p[0]] = np.array([float(x) for x in p[1:] if x != ""])
    naive = {}
    for s in names:
        y = data[s]
        act, pr = y[-30:], y[-31:-1]
        naive[s] = dict(mse=float(np.mean((act - pr) ** 2)), mae=float(np.mean(np.abs(act - pr))), smape=smape(act, pr))
    met = pd.DataFrame(rows)
    met.to_csv(out / "metrics.csv", index=False)

    rep = [f"# STRIDER on LSSH-98: rolling one-step forecasts\n",
           f"Files expected {len(METHODS) * len(names)}, found {len(met)}, missing {len(missing)}."]
    bad = met[met.n_origins != 30]
    rep.append(f"Files without 30 origins: {len(bad)}.")
    for m, s in missing:
        rep.append(f"- missing: {m} {s}")
    for _, r in bad.iterrows():
        rep.append(f"- {r.method} {r.series}: {r.n_origins} origins")

    stored = {k: pd.read_csv(inp / f"tsfr_{k}_mean_d053f545.csv").rename(columns={"Estimators:": "series"})
              .set_index("series").loc[names] for k in ("mse", "mae")}
    chk = np.max(np.abs(stored["mse"]["Naive"].values / np.array([naive[s]["mse"] for s in names]) - 1))
    rep.append(f"\nNaive recomputed against stored Naive MSE: largest relative difference {chk:.1e}.")

    complete = [m for m in METHODS if (met.method == m).sum() == len(names)]
    rep.append(f"\n## Mean ranks with the 12 stored methods ({len(names)} series, methods complete on all: "
               f"{', '.join(complete) or 'none'})\n")
    tabs = {}
    for k in ("mse", "mae"):
        w = met[met.method.isin(complete)].pivot(index="series", columns="method", values=k)
        t = pd.concat([stored[k], w], axis=1).dropna()
        tabs[k] = t
        rk = t.rank(axis=1).mean().sort_values()
        rep.append(f"**{k.upper()}** ({len(t)} series)\n\n| Method | Mean rank |\n|---|---|")
        rep += [f"| {m} | {v:.2f} |" for m, v in rk.items()]
        rep.append("")
    w = met[met.method.isin(complete)].pivot(index="series", columns="method", values="smape")
    w["Naive"] = [naive[s]["smape"] for s in w.index]
    rk = w.dropna().rank(axis=1).mean().sort_values()
    rep.append("**sMAPE** (STRIDER methods and Naive only: sMAPE is not stored for the other methods)\n\n"
               "| Method | Mean rank |\n|---|---|")
    rep += [f"| {m} | {v:.2f} |" for m, v in rk.items()]

    # relative MAE against naive, geometric mean (as the WIND paper's LSSH-98 tables)
    t = tabs["mae"]
    rel = t.div(t["Naive"], axis=0)
    gm = np.exp(np.log(rel).mean()).sort_values()
    rep.append("\n## MAE relative to Naive, geometric mean over series\n\n| Method | Relative MAE |\n|---|---|")
    rep += [f"| {m} | {v:.3f} |" for m, v in gm.items()]

    def compare(x, y, k="mse"):
        t = tabs[k]
        a, b = t[x], t[y]
        wins, losses = int((a < b).sum()), int((a > b).sum())
        ok = (a > 0) & (b > 0)
        lr = np.log(a[ok] / b[ok])
        p = wilcoxon(lr).pvalue if len(lr) and np.any(lr != 0) else float("nan")
        gmr = float(np.exp(lr.mean()))
        return wins, losses, int((~ok).sum()), gmr, p

    rep.append("\n## Pairwise on MSE: wins/losses, geometric mean MSE ratio, Wilcoxon on log ratio (unadjusted)\n")
    rep.append("| Method | Against | Lower MSE on | Higher on | Left out (MSE 0) | MSE ratio | p |\n|---|---|---|---|---|---|---|")
    pairs = [(m, c) for m in ("d-STRIDER", "d-STRIDER-RankSplit") if m in complete for c in TARGETS]
    pairs += [(lv, d) for lv, d in (("STRIDER", "d-STRIDER"), ("STRIDER-RankSplit", "d-STRIDER-RankSplit"))
              if lv in complete and d in complete]
    pairs += [(x, y) for x, y in (("d-STRIDER-RankSplit", "d-STRIDER"), ("STRIDER-RankSplit", "STRIDER"))
              if x in complete and y in complete]
    for x, y in pairs:
        wn, ls, lo, g, p = compare(x, y)
        rep.append(f"| {x} | {y} | {wn} | {ls} | {lo} | {g:.3f} | {p:.3g} |")

    rep.append("\n## Series where a STRIDER method has higher MSE than Ridge or Naive\n")
    t = tabs["mse"]
    for m in complete:
        for c in ("Naive", "Ridge"):
            worse = t.index[t[m] > t[c]]
            rep.append(f"- {m} worse than {c} on {len(worse)}: " + ", ".join(
                f"{s} ({t.loc[s, m] / t.loc[s, c]:.2f}x)" for s in sorted(worse, key=lambda s: -t.loc[s, m] / t.loc[s, c])))

    rep.append("\n## Cost\n\n| Method | Total fit h | Total predict s | Largest peak GB | Longest task h |\n|---|---|---|---|---|")
    for m in METHODS:
        g = met[met.method == m]
        if len(g):
            rep.append(f"| {m} | {g.fit_seconds.sum() / 3600:.1f} | {g.predict_seconds.sum():.0f} | "
                       f"{g.peak_memory_gb.max():.2f} | {(g.fit_seconds + g.predict_seconds).max() / 3600:.2f} |")
    rep.append("\nPeak memory is the process maximum resident set size over the 30 refits, including the "
               "interpreter and imports.")
    (out / "report.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
