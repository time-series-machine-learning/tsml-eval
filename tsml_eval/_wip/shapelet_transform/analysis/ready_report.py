"""Analyse what is ready on 19 Dec: C3 Diff, STRIDE interim, RotF heads UCR, Shapeleter.

Reads the desktop result layout (D:/Results/STC pulled from Hali, references in
D:/Results/Universe/UCR and D:/Results/Multiverse). Usage: ready_report.py
diff|stride|rotf|shapeleter|four|full. Importing it with another argument runs nothing.
"""
import json
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")
S = Path("D:/Results/STC")
REFS = pd.read_csv(Path(__file__).parent / "refs168.csv")
DS = {t: REFS[REFS.collection == t].dataset.tolist() for t in ("UCR", "Multiverse")}
st = lambda study, est: S / study / "ShapeletBased" / est
MV = Path("D:/Results/Multiverse")
UNI = Path("D:/Results/Universe/UCR")
UCR112 = Path("D:/Results/UCR")


@lru_cache(maxsize=None)
def score(path):
    """Accuracy, balanced accuracy, log loss, k, majority accuracy and fit ms."""
    path = Path(path)
    if not path.exists():
        return None
    lines = path.read_text().splitlines()
    head = lines[2].split(",")
    k = int(head[5])
    rows = [ln.split(",") for ln in lines[3:] if ln]
    try:
        y = np.array([int(float(r[0])) for r in rows])
        p = np.array([[float(v) for v in r[3 : 3 + k]] for r in rows])
        assert y.min() >= 0 and y.max() < k
    except (ValueError, AssertionError):
        from tsml_eval.evaluation.storage import load_classifier_results

        r = load_classifier_results(str(path))
        r.calculate_statistics()
        return (r.accuracy, r.balanced_accuracy, r.log_loss, k, np.nan, np.nan)
    pred = p.argmax(1)
    q = p / p.sum(1, keepdims=True)
    bal = np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)])
    ll = -np.mean(np.log(np.clip(q[np.arange(len(y)), y], 1e-15, None)))
    maj = np.bincount(y, minlength=k).max() / len(y)
    return (np.mean(pred == y), bal, ll, k, maj, float(head[1]))


def frame(arms, datasets, resamples, need_all=True):
    """Long table of per-(dataset, resample) metrics on the common pairs."""
    rows = []
    first = next(iter(arms))
    for ds in datasets:
        for r in resamples:
            got = {a: score(root / "Predictions" / ds / f"testResample{r}.csv") for a, root in arms.items()}
            if need_all and any(v is None for v in got.values()):
                continue
            for a, v in got.items():
                if v is not None:
                    rows.append(dict(ds=ds, r=r, arm=a, acc=v[0], bal=v[1], ll=v[2], fit=v[5]))
            v = got[first]
            rows.append(dict(ds=ds, r=r, arm="Majority", acc=v[4], bal=1 / v[3], ll=np.log(v[3]), fit=np.nan))
    return pd.DataFrame(rows)


def table(df, title, pairs=()):
    m = df.groupby(["ds", "arm"])[["acc", "bal", "ll"]].mean().unstack("arm")
    n_res = df[df.arm != "Majority"].groupby("ds").r.nunique()
    print(f"\n### {title}: {m.shape[0]} problems, resamples per problem {n_res.min()}-{n_res.max()} (mean {n_res.mean():.1f})")
    arms = [a for a in df.arm.unique() if a != "Majority"]
    rank_b = m["bal"][arms].rank(axis=1, ascending=False).mean()
    rank_l = m["ll"][arms].rank(axis=1).mean()
    out = pd.DataFrame({
        "acc": m["acc"].mean() * 100, "balacc": m["bal"].mean() * 100,
        "logloss": m["ll"].mean(), "rank balacc": rank_b, "rank logloss": rank_l,
    }).loc[["Majority"] + arms]
    print(out.round(3).to_string())
    for a, b in pairs:
        parts = []
        for key, s, sign in (("bal", 100, 1), ("ll", 1, -1)):
            x, z = m[key][a], m[key][b]
            d = x - z
            w, l = (sign * d > 1e-12).sum(), (sign * d < -1e-12).sum()
            p = wilcoxon(x, z).pvalue if (d.abs() > 1e-12).any() else 1.0
            parts.append(f"{'balacc' if key == 'bal' else 'logloss'} {d.mean() * s:+.3f} better/worse {w}/{l} p={p:.3f}")
        print(f"  {a} vs {b}: " + " | ".join(parts))
    return m


section = sys.argv[1] if len(sys.argv) > 1 else "all"
R30 = range(30)

if section in ("all", "diff"):
    for t in ("Multiverse", "UCR"):
        ref = MV if t == "Multiverse" else UNI
        arms = {
            "STRIDE (C3)": st(f"C3-{t}-r0-29", "STC-C3"),
            "C3-Diff": st(f"C3Diff-{t}-r0", "STC-C3-Diff"),
            "C3-Diff-Hilbert": st(f"C3Diff-{t}-r0", "STC-C3-Diff-Hilbert"),
            "C3-Class": st(f"C3-{t}-r0-29", "STC-C3-Class"),
            "C3-Diff-Class": st(f"C3Diff-{t}-r0", "STC-C3-Diff-Class"),
            "C3-Diff-Hilbert-Class": st(f"C3Diff-{t}-r0", "STC-C3-Diff-Hilbert-Class"),
            "C3-PreVal": st(f"C3-{t}-r0-29", "STC-C3-PreVal"),
            "C3-Diff-PreVal": st(f"C3Diff-{t}-r0", "STC-C3-Diff-PreVal"),
            "C3-Diff-Hilbert-PreVal": st(f"C3Diff-{t}-r0", "STC-C3-Diff-Hilbert-PreVal"),
            "RDST": ref / "ShapeletBased/RDST",
            "MR-Hydra": ref / "ConvolutionBased/MRHydra",
            "HC2": ref / "Hybrid/HC2",
        }
        pairs = [("C3-Diff", "STRIDE (C3)"), ("C3-Diff-Hilbert", "STRIDE (C3)"),
                 ("C3-Diff-Hilbert", "C3-Diff"), ("C3-Diff-Class", "C3-Class"),
                 ("C3-Diff-Hilbert-Class", "C3-Class")]
        df = frame(arms, DS[t], [0])
        table(df, f"{t} split 0, C3 representations", pairs)
        if t == "UCR":
            core = {k: v for k, v in arms.items() if "Hilbert" not in k}
            df = frame(core, DS[t], [0])
            table(df, f"{t} split 0, C3 vs C3-Diff on every problem",
                  [("C3-Diff", "STRIDE (C3)"), ("C3-Diff-Class", "C3-Class"), ("C3-Diff-PreVal", "C3-PreVal")])

if section in ("all", "stride"):
    arms = {
        "STRIDE (C3)": st("C3-Multiverse-r0-29", "STC-C3"),
        "STRIDE-Class": st("C3-Multiverse-r0-29", "STC-C3-Class"),
        "C3-PreVal": st("C3-Multiverse-r0-29", "STC-C3-PreVal"),
        "C1+SimpleRotF": st("RotFHeads-Multiverse-r0-29", "STC-C1-SimpleRotF"),
        "C2": st("RotFHeads-Multiverse-r0-29", "STC-C2"),
        "RDST": MV / "ShapeletBased/RDST",
        "MR-Hydra": MV / "ConvolutionBased/MRHydra",
        "HC2": MV / "Hybrid/HC2",
        "aeon STC": MV / "ShapeletBased/STC",
    }
    df = frame(arms, DS["Multiverse"], R30)
    table(df, "Multiverse STRIDE interim, resamples completed so far",
          [("STRIDE (C3)", "C1+SimpleRotF"), ("STRIDE (C3)", "C2"), ("STRIDE-Class", "STRIDE (C3)"),
           ("STRIDE (C3)", "RDST"), ("STRIDE (C3)", "MR-Hydra"), ("STRIDE (C3)", "HC2")])
    arms = {
        "STRIDE (C3)": st("C3-UCR-r0-29", "STC-C3"),
        "STRIDE-Class": st("C3-UCR-r0-29", "STC-C3-Class"),
        "C3-PreVal": st("C3-UCR-r0-29", "STC-C3-PreVal"),
        "C1+SimpleRotF": st("RotFHeads-UCR-r0-29-partial", "STC-C1-SimpleRotF"),
        "C2": st("RotFHeads-UCR-r0-29-partial", "STC-C2"),
        "RDST": UNI / "ShapeletBased/RDST",
        "MR-Hydra": UNI / "ConvolutionBased/MRHydra",
        "HC2": UNI / "Hybrid/HC2",
        "aeon STC": UNI / "ShapeletBased/STC-aeon",
    }
    df = frame(arms, DS["UCR"], [0])
    table(df, "UCR STRIDE split 0",
          [("STRIDE (C3)", "C1+SimpleRotF"), ("STRIDE (C3)", "C2"), ("STRIDE-Class", "STRIDE (C3)"),
           ("STRIDE (C3)", "RDST"), ("STRIDE (C3)", "MR-Hydra"), ("STRIDE (C3)", "HC2")])

if section in ("all", "rotf"):
    # The complete pull (19 Dec, 16:30) replaces the partial one when it is there.
    rh = "RotFHeads-UCR-r0-29" if (S / "RotFHeads-UCR-r0-29").exists() else "RotFHeads-UCR-r0-29-partial"
    arms = {
        "C2 (RotF Gini sqrt)": st(rh, "STC-C2"),
        "C1+SimpleRotF": st(rh, "STC-C1-SimpleRotF"),
        "C1+SimpleRotF-Class": st(rh, "STC-C1-SimpleRotF-Class"),
    }
    heads = [("C1+SimpleRotF", "C2 (RotF Gini sqrt)"), ("C1+SimpleRotF-Class", "C2 (RotF Gini sqrt)"),
             ("C1+SimpleRotF-Class", "C1+SimpleRotF")]
    df = frame(arms, DS["UCR"], R30)
    m = table(df, f"UCR RotF heads ({rh}), all problems", heads)
    arms.update({"MR-Hydra": UCR112 / "ConvolutionBased/MrHydra", "HC2": UCR112 / "Hybrid/HC2",
                 "aeon STC": UCR112 / "ShapeletBased/STC"})
    df112 = frame(arms, DS["UCR"], R30)
    table(df112, "UCR RotF heads on the 112, with MR-Hydra, HC2 and aeon STC on the same resamples",
          heads + [("C1+SimpleRotF", "aeon STC"), ("C1+SimpleRotF", "MR-Hydra"), ("C1+SimpleRotF", "HC2")])
    out30 = sorted(set(m.index) - set(df112.ds))
    table(df[df.ds.isin(out30)], "UCR RotF heads on the 30 outside the 112", heads)
    # How stable the head ordering is across resamples: per-resample mean over problems.
    per_r = df[df.arm != "Majority"].groupby(["r", "arm"]).bal.mean().unstack("arm") * 100
    d = per_r["C1+SimpleRotF"] - per_r["C2 (RotF Gini sqrt)"]
    print(f"\nSimpleRotF minus C2 balacc by resample: SimpleRotF ahead on {(d > 0).sum()} of {len(d)}, "
          f"range {d.min():+.2f} to {d.max():+.2f}")
    fit = df[df.arm != "Majority"].groupby("arm").fit.sum() / 3.6e6
    print("total fit hours (file line 3, all problems and resamples):", fit.round(1).to_dict())

if section in ("all", "shapeleter"):
    sh = Path("D:/Results/Shapeleter/UCR/ShapeletBased/Shapeleter")
    arms = {
        "Shapeleter": sh,
        "STRIDE (C3)": st("C3-UCR-r0-29", "STC-C3"),
        "C1+SimpleRotF": st("RotFHeads-UCR-r0-29-partial", "STC-C1-SimpleRotF"),
        "RDST": UNI / "ShapeletBased/RDST",
        "MR-Hydra": UNI / "ConvolutionBased/MRHydra",
        "HC2": UNI / "Hybrid/HC2",
        "aeon STC": UNI / "ShapeletBased/STC-aeon",
    }
    done = sorted(p.name for p in (sh / "Predictions").iterdir())
    df = frame(arms, done, [0])
    table(df, "UCR Shapeleter split 0 (smallest problems first)",
          [("Shapeleter", "STRIDE (C3)"), ("Shapeleter", "RDST"), ("Shapeleter", "aeon STC"),
           ("Shapeleter", "MR-Hydra")])
    fit = df[df.arm.isin(["Shapeleter", "STRIDE (C3)", "RDST"])].pivot(index="ds", columns="arm", values="fit") / 1000
    print("\nfit seconds (file line 3; Shapeleter and STRIDE both on Hali, RDST from the Universe run):")
    print(fit.describe().loc[["mean", "50%", "max"]].round(1).to_string())
    ratio = fit["Shapeleter"] / fit["STRIDE (C3)"]
    print(f"Shapeleter / STRIDE fit time: median {ratio.median():.2f}, total {fit['Shapeleter'].sum() / fit['STRIDE (C3)'].sum():.2f}")
    print(f"not in the STRIDE comparison: {sorted(set(done) - set(df.ds))}")

if section in ("all", "four"):
    # RDST, C2, C3 (STRIDE) and Shapeleter on UCR. Shapeleter from the Iridis 6 rerun
    # (final snapshot, 142 x 30, 19 Dec 21:40); RDST from the Universe run, resamples 0-2.
    shi = Path("D:/Results/Shapeleter/Iridis6-20261219-2140/UCR/ShapeletBased/Shapeleter")
    rh = "RotFHeads-UCR-r0-29" if (S / "RotFHeads-UCR-r0-29").exists() else "RotFHeads-UCR-r0-29-partial"
    arms = {
        "RDST": UNI / "ShapeletBased/RDST",
        "C2": st(rh, "STC-C2"),
        "C3 (STRIDE)": st("C3-UCR-r0-29", "STC-C3"),
        "Shapeleter": shi,
    }
    pairs = [("C3 (STRIDE)", "RDST"), ("C3 (STRIDE)", "C2"), ("C3 (STRIDE)", "Shapeleter"),
             ("Shapeleter", "RDST"), ("Shapeleter", "C2"), ("C2", "RDST")]
    table(frame(arms, DS["UCR"], range(3)), "UCR resamples 0-2, all four", pairs)
    no_rdst = {k: v for k, v in arms.items() if k != "RDST"}
    table(frame(no_rdst, DS["UCR"], R30), "UCR every resample C3 has so far, without RDST",
          [("C3 (STRIDE)", "C2"), ("C3 (STRIDE)", "Shapeleter"), ("Shapeleter", "C2")])
    two = {k: arms[k] for k in ("C2", "Shapeleter")}
    table(frame(two, DS["UCR"], R30), "UCR C2 and Shapeleter on every common resample", [("Shapeleter", "C2")])

if section in ("all", "full"):
    # Final Shapeleter (Iridis 6, 142 problems x 30 resamples, 19 Dec 21:40) against STRIDE
    # and C2 on every common (problem, resample), then against references at resamples 0-2.
    shi = Path("D:/Results/Shapeleter/Iridis6-20261219-2140/UCR/ShapeletBased/Shapeleter")
    stride = st("C3-UCR-r0-29", "STC-C3")
    arms = {"STRIDE (C3)": stride, "Shapeleter": shi, "C2": st("RotFHeads-UCR-r0-29", "STC-C2")}
    pairs = [("STRIDE (C3)", "Shapeleter"), ("STRIDE (C3)", "C2"), ("Shapeleter", "C2")]
    df = frame(arms, DS["UCR"], R30)
    m = table(df, "UCR every common resample: STRIDE, Shapeleter, C2", pairs)
    n = df[df.arm == "STRIDE (C3)"].groupby("ds").r.nunique()
    k = int(n.min())
    print(f"\nSTRIDE resamples per problem so far: {n.min()}-{n.max()} (Hali runs resample by resample)")
    table(df[df.r < k], f"UCR balanced set, resamples 0-{k - 1} on every problem", pairs)
    flood = [d for d in m.index if d.startswith("FloodModeling")]
    table(df[~df.ds.isin(flood)], "UCR every common resample, without FloodModeling1-3", pairs[:1])

    # By problem size: train cases x series length, quartiles.
    def size(ds):
        f = stride / "Predictions" / ds
        meta = json.loads((f / "testResample0.csv").read_text().splitlines()[1])
        n_train = len((f / "trainResample0.csv").read_text().splitlines()) - 3
        return n_train * meta["series_length"], n_train, meta["series_length"]

    sz = pd.DataFrame({d: size(d) for d in m.index}, index=["size", "n_train", "length"]).T
    d = (m["bal"]["STRIDE (C3)"] - m["bal"]["Shapeleter"]) * 100
    sz["q"] = pd.qcut(sz["size"], 4, labels=["Q1 smallest", "Q2", "Q3", "Q4 largest"])
    print("\n### STRIDE minus Shapeleter balanced accuracy by problem size (train cases x length)")
    for q, g in sz.groupby("q", observed=True):
        x = d[g.index]
        p = wilcoxon(x).pvalue if (x.abs() > 1e-12).any() else 1.0
        print(f"  {q}: {len(x)} problems, size {g['size'].min():.0f}-{g['size'].max():.0f}, "
              f"mean {x.mean():+.2f}, median {x.median():+.2f}, STRIDE better/worse "
              f"{(x > 1e-9).sum()}/{(x < -1e-9).sum()}, p={p:.3f}")
    print(f"  Spearman(size, difference) = {d.corr(sz['size'], method='spearman'):+.2f}; "
          f"with train cases {d.corr(sz['n_train'], method='spearman'):+.2f}, "
          f"length {d.corr(sz['length'], method='spearman'):+.2f}")
    big = d.sort_values()
    print("  Shapeleter's largest wins: " + ", ".join(f"{k} {v:+.1f}" for k, v in big.head(10).items()))
    print("  STRIDE's largest wins: " + ", ".join(f"{k} {v:+.1f}" for k, v in big.tail(10)[::-1].items()))
    print(f"  Shapeleter ahead by more than 2 points on {(d < -2).sum()} problems, STRIDE on {(d > 2).sum()}")

    # All 142 UCR problems at resamples 0-2, Shapeleter against the Universe references.
    all142 = sorted(p.name for p in (shi / "Predictions").iterdir())
    refs = {"Shapeleter": shi, "RDST": UNI / "ShapeletBased/RDST",
            "MR-Hydra": UNI / "ConvolutionBased/MRHydra", "aeon STC": UNI / "ShapeletBased/STC-aeon"}
    table(frame(refs, all142, range(3)), "UCR all 142, resamples 0-2, Shapeleter vs Universe references",
          [("Shapeleter", "RDST"), ("Shapeleter", "MR-Hydra"), ("Shapeleter", "aeon STC")])
    print(f"  not in STRIDE's 126: {', '.join(sorted(set(all142) - set(DS['UCR'])))}")

if section in ("all", "final"):
    # C3-STRIDE-0.1 complete (20 Dec): 30 resamples on both collections. References use
    # every resample they share with STRIDE; the resample counts are in each title.
    shi = Path("D:/Results/Shapeleter/Iridis6-20261219-2140/UCR/ShapeletBased/Shapeleter")
    for t, ref in (("UCR", UNI), ("Multiverse", MV)):
        own = {
            "STRIDE": st(f"C3-{t}-r0-29", "STC-C3"),
            "STRIDE-Class": st(f"C3-{t}-r0-29", "STC-C3-Class"),
            "PreVal ridge alone": st(f"C3-{t}-r0-29", "STC-C3-PreVal"),
            "C1+SimpleRotF": st(f"RotFHeads-{t}-r0-29", "STC-C1-SimpleRotF"),
            "C2": st(f"RotFHeads-{t}-r0-29", "STC-C2"),
        }
        if t == "UCR":
            own["Shapeleter"] = shi
        table(frame(own, DS[t], R30), f"{t} final, STRIDE and its parts, 30 resamples",
              [("STRIDE", a) for a in list(own)[1:]] + [("STRIDE-Class", "STRIDE")])
        stc = "ShapeletBased/STC-aeon" if t == "UCR" else "ShapeletBased/STC"
        refs = {"STRIDE": own["STRIDE"], "RDST": ref / "ShapeletBased/RDST",
                "MR-Hydra": ref / "ConvolutionBased/MRHydra", "aeon STC": ref / stc,
                "Arsenal": ref / "ConvolutionBased/Arsenal", "DrCIF-500": ref / "IntervalBased/DrCIF-500",
                "TDE": ref / "DictionaryBased/TDE"}
        if t == "Multiverse":
            refs["HC2"] = ref / "Hybrid/HC2"
        # Each reference on its own common resamples with STRIDE.
        print(f"\n### {t} final, STRIDE against each reference on their common resamples")
        print(f"  {'reference':10} {'problems':>8} {'resamples':>9} {'STRIDE':>7} {'ref':>7} "
              f"{'diff':>6} {'better/worse':>12} {'p':>6} | {'logloss diff':>12} {'p':>6}")
        for name, root in list(refs.items())[1:]:
            df = frame({"STRIDE": refs["STRIDE"], name: root}, DS[t], R30)
            if df.empty:
                print(f"  {name:10} no common results")
                continue
            m = df.groupby(["ds", "arm"])[["bal", "ll"]].mean().unstack("arm")
            nres = df[df.arm == name].groupby("ds").r.nunique()
            d = (m["bal"]["STRIDE"] - m["bal"][name]) * 100
            dl = m["ll"]["STRIDE"] - m["ll"][name]
            p = wilcoxon(d).pvalue if (d.abs() > 1e-9).any() else 1.0
            pl = wilcoxon(dl).pvalue if (dl.abs() > 1e-9).any() else 1.0
            print(f"  {name:10} {len(d):8} {nres.min():>4}-{nres.max():<4} {m['bal']['STRIDE'].mean() * 100:7.2f} "
                  f"{m['bal'][name].mean() * 100:7.2f} {d.mean():+6.2f} {(d > 1e-9).sum():>5}/{(d < -1e-9).sum():<6} "
                  f"{p:6.3f} | {dl.mean():+12.3f} {pl:6.3f}")

if section in ("all", "hc21"):
    # HC2.1 = HC2 with STRIDE in place of STC, rebuilt from results files with prior
    # correction 0.5 (aeon 1.7 HIVECOTEV2); baseline HC2 rebuilt the same way with aeon STC.
    # UCR resamples 0-22 (where Arsenal, DrCIF-500 and TDE have train files); the
    # Multiverse components only have resample 0 train files (analysis/hc21.py).
    h = S / "HC2-UCR-r0-22"
    arms = {"HC2.1": h / "HC2.1", "HC2 (aeon STC)": h / "HC2-aeonSTC-PC50",
            "STRIDE": st("C3-UCR-r0-29", "STC-C3"),
            "Shapeleter": Path("D:/Results/Shapeleter/Iridis6-20261219-2140/UCR/ShapeletBased/Shapeleter")}
    table(frame(arms, DS["UCR"], range(23)), "UCR HC2.1, resamples 0-22",
          [("HC2.1", "HC2 (aeon STC)"), ("HC2.1", "STRIDE"), ("HC2.1", "Shapeleter"),
           ("STRIDE", "HC2 (aeon STC)")])
    refs = {"HC2.1": h / "HC2.1", "HC2 (aeon STC)": h / "HC2-aeonSTC-PC50",
            "MR-Hydra": UNI / "ConvolutionBased/MRHydra", "RDST": UNI / "ShapeletBased/RDST"}
    table(frame(refs, DS["UCR"], range(3)), "UCR HC2.1 against Universe references, resamples 0-2",
          [("HC2.1", "HC2 (aeon STC)"), ("HC2.1", "MR-Hydra"), ("HC2.1", "RDST")])
    m = S / "HC2-Multiverse-r0"
    mv = {"HC2.1": m / "HC2.1", "HC2 (aeon STC)": m / "HC2-aeonSTC-PC50", "HC2 stored": MV / "Hybrid/HC2",
          "STRIDE": st("C3-Multiverse-r0-29", "STC-C3"), "MR-Hydra": MV / "ConvolutionBased/MRHydra"}
    table(frame(mv, DS["Multiverse"], [0]), "Multiverse HC2.1, resample 0 only",
          [("HC2.1", "HC2 (aeon STC)"), ("HC2.1", "STRIDE"), ("HC2.1", "MR-Hydra")])
