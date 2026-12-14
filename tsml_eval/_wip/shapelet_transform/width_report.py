"""Descriptive STC and RDST comparisons on matched, possibly incomplete panels."""

import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd

from tsml_eval._wip.shapelet_transform.analyse import NAMES, read_triplet
from tsml_eval.evaluation.storage.classifier_results import load_classifier_results

METRICS = (
    "width",
    "train_transform_s",
    "test_transform_s",
    "transform_s",
    "forest_fit_s",
    "forest_predict_s",
    "forest_s",
    "total_s",
)
METHODS = (*NAMES, "RDST")


def _read_rdst(path, dataset, seed):
    result = load_classifier_results(path, calculate_stats=False)
    params = ast.literal_eval(result.parameter_info)
    if (
        (
            result.dataset_name,
            result.classifier_name,
            result.split,
            result.resample_id,
            result.time_unit,
        )
        != (dataset, "RDST (RDSTClassifier)", "TEST", seed, "milliseconds")
        or params["random_state"] != seed
        or params["n_jobs"] != 1
        or params["max_shapelets"] != 10000
        or min(result.fit_time, result.predict_time) < 0
    ):
        raise ValueError(f"Unexpected RDST result in {path}")
    return {
        "dataset": dataset,
        "classifier": "RDST",
        "seed": seed,
        "accuracy": np.mean(result.class_labels == result.predictions),
        "fit_s": result.fit_time / 1000,
        "predict_s": result.predict_time / 1000,
        "total_s": (result.fit_time + result.predict_time) / 1000,
    }, result.class_labels


def read_snapshot(root, rdst, datasets, seeds=(0, 1, 2)):
    """Use published STC results only, matching the RDST test labels in order."""
    rows = []
    for seed in seeds:
        folder = root / ("UCR-r1-29" if seed else "UCR-r0") / "ShapeletBased"
        filename = f"testResample{seed}.csv"
        for dataset in sorted(datasets):
            row, labels = _read_rdst(rdst / dataset / filename, dataset, seed)
            rows.append(row)
            if (folder / "STC" / "Predictions" / dataset / filename).is_file():
                rows.extend(
                    read_triplet(folder, dataset, resample=seed, expected_labels=labels)
                )
    frame = pd.DataFrame(rows)
    frame["forest_fit_s"] = frame.fit_s - frame.train_transform_s
    frame["forest_predict_s"] = frame.predict_s - frame.test_transform_s
    frame["forest_s"] = frame.total_s - frame.transform_s
    stc = frame[frame.classifier != "RDST"]
    versions = ["aeon", "tsml_eval", "sklearn", "numpy", "numba"]
    if (
        stc[versions].isna().any().any()
        or not stc.aeon.str.startswith("276368489").all()
        or stc.groupby("seed")[versions].nunique().gt(1).any().any()
        or not (stc.draws == 10000).all()
        or not (stc.trees == 200).all()
        or not np.isfinite(stc[list(METRICS)]).all().all()
        or stc[list(METRICS)].le(0).any().any()
    ):
        raise ValueError("Unexpected STC settings, versions or timings")
    return frame


def matched_means(frame, seeds):
    """Give each dataset one vote after matching every method and requested seed."""
    subset = frame[frame.seed.isin(seeds)]
    complete = subset.pivot(
        index="dataset", columns=["seed", "classifier"], values="accuracy"
    )
    keys = pd.MultiIndex.from_product([seeds, METHODS])
    keep = complete.reindex(columns=keys).dropna().index
    if not len(keep):
        raise ValueError(f"No complete datasets for resamples {seeds}")
    return (
        subset[subset.dataset.isin(keep)]
        .groupby(["classifier", "dataset"])[["accuracy", *METRICS]]
        .mean()
    )


def describe(means):
    """Summarise paired ratios separately from sums over datasets."""
    stats, pairs = [], []
    for name in METHODS:
        data = means.loc[name]
        row = {
            "method": name,
            "n": len(data),
            "accuracy_pct": 100 * data.accuracy.mean(),
            "total_s": data.total_s.sum(),
            "median_total_s": data.total_s.median(),
        }
        if name != "RDST":
            row.update(
                median_width=data.width.median(),
                transform_s=data.transform_s.sum(),
                forest_s=data.forest_s.sum(),
            )
        stats.append(row)

    for candidate, reference in [
        ("STC-Fixed", "STC"),
        ("STC-Batch", "STC"),
        ("STC-Batch", "STC-Fixed"),
        *[(name, "RDST") for name in NAMES],
    ]:
        a, b = means.loc[candidate], means.loc[reference]
        diff = (a.accuracy - b.accuracy).round(12)
        row = dict(
            candidate=candidate,
            reference=reference,
            n=len(diff),
            delta_pp=100 * diff.mean(),
            wins=(diff > 0).sum(),
            ties=(diff == 0).sum(),
            losses=(diff < 0).sum(),
        )
        if reference != "RDST":
            ratios = a[list(METRICS)] / b[list(METRICS)]
            row.update(ratios.median().add_prefix("ratio_").to_dict())
            rho = np.nan
            if ratios.width.nunique() > 1 and ratios.forest_s.nunique() > 1:
                rho = ratios.width.corr(ratios.forest_s, method="spearman")
            row.update(
                wider=(ratios.width > 1).sum(),
                faster=(ratios.total_s < 1).sum(),
                rho=rho,
            )
        pairs.append(row)
    return pd.DataFrame(stats), pd.DataFrame(pairs)


def main():
    """Write per-split results, matched means and paired comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Snapshot with both UCR trees and dataset lists"
    )
    parser.add_argument("rdst", type=Path, help="Universe RDST Predictions folder")
    args = parser.parse_args()
    panels = {}
    for size, suffix in [(142, "Bakeoff2024"), (112, "UCR2018Clean")]:
        path = args.root / f"UnivariateClassification{size}-{suffix}.txt"
        names = path.read_text(encoding="utf-8-sig").split()
        if len(names) != size or len(set(names)) != size:
            parser.error(f"Expected {size} unique names in {path}")
        panels[size] = set(names)
    if not panels[112] < panels[142]:
        parser.error("The 112 panel must be a subset of the 142")
    frame = read_snapshot(args.root, args.rdst, panels[142])
    frame["standard112"] = frame.dataset.isin(panels[112])
    frame.to_csv(args.root / "width-by-split.csv", index=False)
    stats, pairs = [], []
    for size, datasets in panels.items():
        subset = frame[frame.dataset.isin(datasets)]
        for seeds in [(0,), (0, 1, 2)]:
            means = matched_means(subset, seeds)
            table, comparisons = describe(means)
            info = dict(panel=size, resamples="-".join(map(str, seeds)))
            stats.append(table.assign(**info))
            pairs.append(comparisons.assign(**info))
    pd.concat(stats).to_csv(args.root / "width-summary.csv", index=False)
    pd.concat(pairs).to_csv(args.root / "width-paired.csv", index=False)


if __name__ == "__main__":
    main()
