"""Pair the dilation study by dataset and relate point counts to elapsed spans."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from tsml_eval._wip.shapelet_transform._quality_study import (
    DILATION_ARMS,
    DILATION_CONTROLS,
    DILATION_DESIGNS,
)
from tsml_eval._wip.shapelet_transform.analyse import read_triplet
from tsml_eval._wip.shapelet_transform.dilation import point_counts
from tsml_eval._wip.shapelet_transform.width_report import _read_rdst


def profile(row):
    """Expand the two joint frequency tables, auditing coverage and counts."""
    name = row["classifier"]
    allow, mixed = DILATION_DESIGNS.get(name, (True, False))
    features = list(DILATION_CONTROLS.get(name, (0, 1, 2)))
    length = row["series_length"]
    points = point_counts(length, mixed).tolist()
    if (
        row["point_counts"] != points
        or row["allow_dilation"] != allow
        or row["features"] != features
        or row["width"] != len(features) * row["retained"]
        or row["retained"] > row["template_budget"]
        or row["candidates"] > row["draws"]
        or row["ranking"] != ("Random" if name == "Random-Dilated" else "MinIG")
    ):
        raise ValueError(f"Unexpected settings for {name}")
    counts = {(k, d): n for k, d, n in row["candidate_histogram"]}
    kept = {(k, d): n for k, d, n in row["retained_histogram"]}
    if (
        not kept
        or not kept.keys() <= counts.keys()
        or sum(counts.values()) != row["candidates"]
        or sum(kept.values()) != row["retained"]
    ):
        raise ValueError(f"Inconsistent counts for {name}")
    rows = []
    for (k, d), n in counts.items():
        span = 1 + (k - 1) * d
        saved = kept.get((k, d), 0)
        if (
            k not in points
            or d < 1
            or (not allow and d != 1)
            or span > length
            or not 0 <= saved <= n
        ):
            raise ValueError(f"Invalid span or retention for {name}")
        rows.append(
            dict(
                dataset=row["dataset"],
                seed=row["seed"],
                classifier=name,
                points=k,
                dilation=d,
                span=span,
                span_fraction=span / length,
                candidates=n,
                retained=saved,
            )
        )
    return rows


def contrasts(frame, *, complete=False):
    """Use the dataset as the unit of comparison. Test only the full Hali panel."""
    scores = frame.groupby(["dataset", "classifier"]).accuracy.mean().unstack()
    if set(scores.columns) != set(DILATION_ARMS) or scores.isna().any().any():
        raise ValueError("All eight results are required on each dataset")
    if "rdst_accuracy" in frame:
        scores["RDST"] = frame.groupby("dataset").rdst_accuracy.first()
    single, adjacent, mixed, mixed_adjacent = DILATION_DESIGNS
    comparisons = [
        (single, adjacent),
        (mixed, mixed_adjacent),
        (mixed, single),
        (mixed_adjacent, adjacent),
        *[(single, n) for n in DILATION_CONTROLS],
    ]
    if "RDST" in scores:
        comparisons.append((single, "RDST"))
    if complete and (
        len(scores) != 142
        or len(frame) != 142 * len(DILATION_ARMS)
        or "RDST" not in scores
    ):
        raise ValueError("Expected all 142 Hali comparisons")
    rows = []
    for a, b in comparisons:
        delta = (scores[a] - scores[b]).round(12)
        r = dict(
            candidate=a,
            reference=b,
            n=len(delta),
            delta_pp=100 * delta.mean(),
            wins=(delta > 0).sum(),
            ties=(delta == 0).sum(),
            losses=(delta < 0).sum(),
        )
        if complete:
            r["p"] = wilcoxon(delta).pvalue if np.any(delta) else 1.0
        rows.append(r)
    results = pd.DataFrame(rows)
    if complete:
        ordered = results.p.sort_values()
        results["p_holm"] = (
            (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)
        )
    return results


def length_summary(hist, single=None):
    """Compare lengths on the same datasets, averaging splits within datasets."""
    mixed = hist[hist.classifier == "MinIG-Multi-Dilated"]
    counts = mixed.groupby(["dataset", "seed", "points"])[
        ["candidates", "retained"]
    ].sum()
    rates = (counts.retained / counts.candidates).unstack()
    rates = rates.reindex(columns=[5, 11, 23, 47]).dropna()
    table = (100 * rates.groupby(level=0).mean().mean()).to_frame("retention_pct")
    table["datasets"] = rates.index.get_level_values("dataset").nunique()
    if single is not None:
        single = single.assign(points=single.point_counts.map(lambda ns: ns[0]))
        columns = ["dataset", "seed", "points"]
        fixed = single.set_index(columns)
        if (
            not fixed.index.is_unique
            or set(fixed.index) != set(rates.stack().index)
            or not single.allow_dilation.all()
            or not single.draws.eq(2000).all()
            or not single.template_budget.eq(1000).all()
        ):
            raise ValueError("Incomplete or mismatched single-length screen")
        means = (
            fixed[["accuracy", "balanced", "retained", "candidates"]]
            .groupby(level=["dataset", "points"])
            .mean()
            .groupby(level="points")
            .mean()
        )
        table = table.join(means.add_prefix("single_"))
    return table


def _read_hali(root, lists, rdst):
    panels = {}
    for size, suffix in [(142, "Bakeoff2024"), (112, "UCR2018Clean")]:
        path = lists / f"UnivariateClassification{size}-{suffix}.txt"
        panels[size] = set(path.read_text(encoding="utf-8-sig").split())
        if len(panels[size]) != size:
            raise ValueError(f"Invalid dataset list in {path}")
    if not panels[112] < panels[142]:
        raise ValueError("Expected the standard 112 within the 142")
    folder = root / "ShapeletBased"
    rows = []
    for dataset in sorted(panels[142]):
        if not all(
            (folder / name / "Predictions" / dataset / "testResample0.csv").is_file()
            for name in DILATION_ARMS
        ):
            continue
        ref, labels = _read_rdst(rdst / dataset / "testResample0.csv", dataset, 0)
        for row in read_triplet(folder, dataset, DILATION_ARMS, expected_labels=labels):
            if (
                row["draws"] != 10000
                or row["template_budget"] != 1000
                or row["classifier_type"] != "RidgeClassifierCV"
            ):
                raise ValueError(f"Unexpected budget or classifier for {dataset}")
            row.update(
                rdst_accuracy=ref["accuracy"], standard112=dataset in panels[112]
            )
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    if (
        len(frame[["aeon", "tsml_eval", "sklearn", "numpy", "numba"]].drop_duplicates())
        != 1
    ):
        raise ValueError("Mixed versions")
    return frame


def main():
    """Read a Hali snapshot or the independent local training screen."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--lists", type=Path)
    parser.add_argument("--rdst", type=Path)
    args = parser.parse_args()
    if args.pilot:
        tag = "pilot"
        frame = pd.read_json(args.root / "pilot.jsonl", lines=True).rename(
            columns={"method": "classifier"}
        )
        if (
            frame.duplicated(["dataset", "classifier", "seed"]).any()
            or len(frame) != 16 * 3 * len(DILATION_ARMS)
            or set(frame.seed) != {0, 1, 2}
            or frame.dataset.nunique() != 16
            or set(frame.classifier) != set(DILATION_ARMS)
        ):
            parser.error("Incomplete training pilot")
        frame["total_s"] = frame.fit_s + frame.predict_s
    else:
        if not args.lists or not args.rdst:
            parser.error("Supply --lists and --rdst for the Hali results")
        tag = "dilation"
        frame = _read_hali(args.root, args.lists, args.rdst)
        if frame.empty:
            parser.exit(message="No complete comparisons yet.\n")
    hist = pd.DataFrame(
        [entry for row in frame.to_dict("records") for entry in profile(row)]
    )
    hist.to_csv(args.root / f"{tag}-spans.csv", index=False)
    frame.drop(columns=["candidate_histogram", "retained_histogram"]).to_csv(
        args.root / f"{tag}-by-split.csv", index=False
    )
    panels = (
        {"pilot": frame}
        if args.pilot
        else {"142": frame, "112": frame[frame.standard112]}
    )
    comparisons, summaries, lengths = [], [], []
    fixed = None
    if args.pilot and (args.root / "single.jsonl").exists():
        fixed = pd.read_json(args.root / "single.jsonl", lines=True)
    for panel, data in panels.items():
        if data.empty:
            continue
        selected = hist[hist.dataset.isin(data.dataset)]
        lengths.append(
            length_summary(selected, fixed).reset_index().assign(panel=panel)
        )
        summary = data.groupby("classifier").agg(
            datasets=("dataset", "nunique"),
            accuracy=("accuracy", "mean"),
            candidates=("candidates", "mean"),
            retained=("retained", "mean"),
            median_fit_s=("fit_s", "median"),
            median_predict_s=("predict_s", "median"),
            median_total_s=("total_s", "median"),
        )
        if "rdst_accuracy" in data:
            summary.loc["RDST", ["datasets", "accuracy"]] = [
                data.dataset.nunique(),
                data.groupby("dataset").rdst_accuracy.first().mean(),
            ]
        summaries.append(summary.reset_index().assign(panel=panel))
        comparisons.append(
            contrasts(
                data, complete=panel == "142" and data.dataset.nunique() == 142
            ).assign(panel=panel)
        )
    result = pd.concat(comparisons)
    pd.concat(summaries).to_csv(args.root / f"{tag}-summary.csv", index=False)
    pd.concat(lengths).to_csv(args.root / f"{tag}-lengths.csv", index=False)
    result.to_csv(args.root / f"{tag}-paired.csv", index=False)
    print(result.round(4).to_string(index=False))  # noqa: T201


if __name__ == "__main__":
    main()
