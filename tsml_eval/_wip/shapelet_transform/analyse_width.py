"""Summarise the resample 0 width intervention on matched datasets."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from tsml_eval._wip.shapelet_transform._quality_study import WIDTH_ARMS
from tsml_eval._wip.shapelet_transform.analyse import read_triplet
from tsml_eval._wip.shapelet_transform.width_report import _read_rdst


def paired_row(root, dataset, rdst):
    """Check source quotas, test labels and timing before comparing predictions."""
    ref, labels = _read_rdst(rdst / dataset / "testResample0.csv", dataset, 0)
    full, matched = read_triplet(root, dataset, WIDTH_ARMS, expected_labels=labels)
    target = np.array(full["fixed_counts"])
    available = np.array(full["batch_counts"])
    if target.shape != available.shape or np.any(target < 0) or np.any(available < 0):
        raise ValueError(f"Inconsistent source counts on {dataset}")
    expected = np.minimum(target, available)
    if (
        full["retained_counts"] != available.tolist()
        or matched["retained_counts"] != expected.tolist()
        or matched["shortfall"] != (target - expected).tolist()
        or full["width"] != available.sum()
        or matched["width"] != expected.sum()
        or full["draws"] != 10000
        or full["trees"] != 200
        or full["quality_measure"] != "information_gain"
        or full["selection_s"] != 0
        or matched["selection_s"] < 0
    ):
        raise ValueError(f"Inconsistent width comparison on {dataset}")
    row = dict(
        dataset=dataset,
        target=target.sum(),
        shortfall=(target - expected).sum(),
        rdst_accuracy=ref["accuracy"],
        calibration_s=full["calibration_s"],
        discovery_s=full["discovery_s"],
        selection_s=matched["selection_s"],
        aeon=full["aeon"],
        tsml_eval=full["tsml_eval"],
        sklearn=full["sklearn"],
    )
    for prefix, record in zip(("full", "matched"), (full, matched), strict=True):
        forest = record["total_s"] - record["transform_s"]
        if (
            not np.isclose(
                record["train_transform_s"],
                record["discovery_s"] + record["selection_s"],
            )
            or min(forest, record["test_transform_s"]) <= 0
        ):
            raise ValueError(f"Inconsistent timings on {dataset}")
        row[prefix + "_forest_s"] = forest
        for key in ("width", "accuracy", "test_transform_s", "total_s"):
            row[prefix + "_" + key] = record[key]
    return row


def summarise_pairs(data, size):
    """Give each dataset equal weight and test only the complete primary panel."""
    delta = (data.matched_accuracy - data.full_accuracy).round(12)
    summary = dict(
        panel=size,
        n=len(data),
        exact=(data.shortfall == 0).sum(),
        full_pct=100 * data.full_accuracy.mean(),
        matched_pct=100 * data.matched_accuracy.mean(),
        rdst_pct=100 * data.rdst_accuracy.mean(),
        delta_pp=100 * delta.mean(),
        wins=(delta > 0).sum(),
        ties=(delta == 0).sum(),
        losses=(delta < 0).sum(),
    )
    for key in ("width", "test_transform_s", "forest_s", "total_s"):
        summary["ratio_" + key] = (
            data["matched_" + key] / data["full_" + key]
        ).median()
    summary["ratio_with_calibration"] = (
        (data.matched_total_s + data.calibration_s) / data.full_total_s
    ).median()
    if size == len(data) == 142:
        summary["p_two_sided"] = wilcoxon(delta).pvalue if np.any(delta) else 1.0
    return summary


def main():
    """Report complete pairs, ignoring unfinished jobs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Width-r0 result directory")
    parser.add_argument(
        "lists", type=Path, help="Folder containing the UCR dataset lists"
    )
    parser.add_argument("rdst", type=Path, help="Universe RDST Predictions directory")
    args = parser.parse_args()
    names = {}
    for size, title in [(142, "Bakeoff2024"), (112, "UCR2018Clean")]:
        path = args.lists / f"UnivariateClassification{size}-{title}.txt"
        names[size] = set(path.read_text(encoding="utf-8-sig").split())
        if len(names[size]) != size:
            parser.error(f"Expected {size} unique datasets")
    if not names[112] < names[142]:
        parser.error("The standard 112 must be a subset of the 142")
    root = args.root / "ShapeletBased"
    rows = []
    for dataset in sorted(names[142]):
        if all(
            (root / name / "Predictions" / dataset / "testResample0.csv").is_file()
            for name in WIDTH_ARMS
        ):
            rows.append(paired_row(root, dataset, args.rdst))
    if not rows:
        parser.exit(message="No complete pairs yet.\n")
    data = pd.DataFrame(rows)
    if len(data[["aeon", "tsml_eval", "sklearn"]].drop_duplicates()) != 1:
        raise ValueError("Mixed experiment versions")
    data["standard112"] = data.dataset.isin(names[112])
    data.to_csv(args.root / "matched-by-dataset.csv", index=False)
    summary = pd.DataFrame(
        [
            summarise_pairs(data[data.dataset.isin(panel)], size)
            for size, panel in names.items()
            if set(data.dataset) & panel
        ]
    )
    summary.to_csv(args.root / "matched-summary.csv", index=False)
    print(summary.round(4).to_string(index=False))  # noqa: T201


if __name__ == "__main__":
    main()
