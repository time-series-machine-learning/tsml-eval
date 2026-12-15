"""Analyse the completed STC resample 0 experiment, pairing by UCR dataset."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from tsml_eval.evaluation.storage.classifier_results import load_classifier_results
from tsml_eval._wip.shapelet_transform._quality_study import (
    CONFIRM_ARMS,
    DILATION_ARMS,
    SELECTORS,
    STEP_ARMS,
    WIDTH_ARMS,
)

NAMES = ("STC", "STC-Fixed", "STC-Batch")


def read_triplet(root, dataset, names=NAMES, *, resample=0, expected_labels=None):
    """Check labels, provenance and timing units before pairing results."""
    rows = []
    labels = None
    identity = None
    for name in names:
        path = root / name / "Predictions" / dataset / f"testResample{resample}.csv"
        r = load_classifier_results(path, calculate_stats=False)
        meta = json.loads(r.parameter_info)
        if (
            name in SELECTORS
            and (meta["quality_measure"], meta["exclude_source"]) != SELECTORS[name]
        ):
            raise ValueError(f"Unexpected selector in {path}")
        if (r.dataset_name, r.classifier_name, r.split, r.resample_id, r.time_unit) != (
            dataset,
            name,
            "TEST",
            resample,
            "milliseconds",
        ) or meta["seed"] != resample:
            raise ValueError(f"Unexpected experiment in {path}")
        run = {
            k: meta[k]
            for k in (
                "host",
                "job",
                "classes",
                "order",
                "aeon",
                "tsml_eval",
                "sklearn",
                "numpy",
                "numba",
                "seed",
                "draws",
                "trees",
            )
        }
        if name in WIDTH_ARMS:
            for key in (
                "fixed_counts",
                "batch_counts",
                "shortfall",
                "calibration_s",
                "discovery_s",
                "quality_measure",
            ):
                run[key] = meta[key]
        if name in DILATION_ARMS or name in CONFIRM_ARMS:
            for key in ("series_length", "classifier_type"):
                run[key] = meta[key]
            if "RDST" not in names:
                run["template_budget"] = meta["template_budget"]
        if tuple(names) == STEP_ARMS:
            step = STEP_ARMS.index(name)
            k = min(11, max(2, meta["series_length"] // 2)) if step == 2 else None
            if (
                resample != 0
                or meta["step"] != step
                or meta["use_dilation"] != (step > 0)
                or meta.get("min_shapelet_length") != k
                or meta.get("max_shapelet_length") != k
                or not 0 <= meta["dilated_candidates"] <= meta["draws"]
                or not 0 <= meta["dilated_retained"] <= meta["width"]
                or (step == 0 and meta["dilated_candidates"] != 0)
                or meta["dilated_retained"] > meta["dilated_candidates"]
                or meta["peak_rss_bytes"] < meta["fit_peak_rss_bytes"]
                or r.memory_usage != meta["fit_memory_bytes"]
            ):
                raise ValueError(f"Inconsistent structured STC step in {path}")
            for key in ("series_length", "n_channels", "padded_test_cases"):
                run[key] = meta[key]
        if labels is None:
            labels, identity = r.class_labels, run
            if expected_labels is not None and not np.array_equal(
                labels, expected_labels
            ):
                raise ValueError(f"Unpaired test labels in {path}")
        if run != identity or not np.array_equal(r.class_labels, labels):
            raise ValueError(f"Unpaired results in {path}")
        if not np.array_equal(r.predictions, r.probabilities.argmax(axis=1)):
            raise ValueError(f"Predictions disagree with probabilities in {path}")
        rows.append(
            {
                "dataset": dataset,
                "classifier": name,
                "accuracy": np.mean(labels == r.predictions),
                "width": meta["width"],
                "transform_s": meta["fit_transform_s"] + meta["transform_s"],
                "total_s": meta["fit_s"] + meta["predict_s"],
                "train_transform_s": meta["fit_transform_s"],
                "test_transform_s": meta["transform_s"],
                "fit_s": meta["fit_s"],
                "predict_s": meta["predict_s"],
                **{k: v for k, v in run.items() if k not in ("classes", "order")},
            }
        )
        if name in WIDTH_ARMS:
            rows[-1].update(
                retained_counts=meta["retained_counts"], selection_s=meta["selection_s"]
            )
        if name in DILATION_ARMS or name in CONFIRM_ARMS:
            for key in (
                "ranking",
                "features",
                "point_counts",
                "allow_dilation",
                "candidates",
                "candidate_histogram",
                "retained",
                "retained_histogram",
                "sample_s",
                "bank_s",
                "selection_s",
            ):
                rows[-1][key] = meta[key]
        if tuple(names) == STEP_ARMS:
            for key in (
                "step",
                "dilated_candidates",
                "dilated_retained",
                "max_stride",
                "fit_memory_bytes",
                "peak_rss_bytes",
                "rss_scope",
            ):
                rows[-1][key] = meta[key]
        if name in CONFIRM_ARMS and "RDST" in names:
            if r.memory_usage != meta["fit_memory_bytes"]:
                raise ValueError(f"Inconsistent fit memory in {path}")
            for key in (
                "template_budget",
                "baseline_rss_bytes",
                "fit_peak_rss_bytes",
                "predict_peak_rss_bytes",
                "peak_rss_bytes",
                "fit_memory_bytes",
                "rss_scope",
            ):
                rows[-1][key] = meta[key]
            rows[-1]["padded_test_cases"] = meta.get("padded_test_cases", 0)
            rows[-1]["n_channels"] = meta.get("n_channels", 1)
    return rows


def summarise(frame, *, quality=False, stc_steps=False):
    """Positive deltas and speedups above one favour the candidate."""
    results = []
    accuracy = frame.pivot(index="dataset", columns="classifier", values="accuracy")
    names = STEP_ARMS if stc_steps else tuple(SELECTORS) if quality else NAMES
    if set(accuracy.columns) != set(names) or accuracy.isna().any().any():
        raise ValueError(
            "Every dataset needs all six results"
            if quality
            else "Every dataset needs three results"
        )
    # Resample whole dataset pairs for marginal intervals on the mean change.
    rng = np.random.default_rng(42)
    indices = rng.integers(len(accuracy), size=(10000, len(accuracy)))
    contrasts = (
        [("Batch-IG", name) for name in names if name != "Batch-IG"]
        if quality
        else combinations(names, 2)
    )
    if stc_steps:
        contrasts = [(names[0], names[1]), (names[1], names[2])]
    for reference, candidate in contrasts:
        delta = (accuracy[candidate] - accuracy[reference]).to_numpy()
        # Avoid spurious rank distinctions for equal differences in proportions.
        d = np.round(delta, 12)
        p = wilcoxon(d, alternative="two-sided").pvalue if np.any(d) else 1.0
        low, high = np.percentile(delta[indices].mean(axis=1), [2.5, 97.5])
        row = {
            "candidate": candidate,
            "reference": reference,
            "wins": np.sum(d > 0),
            "ties": np.sum(d == 0),
            "losses": np.sum(d < 0),
            "delta_pp": 100 * delta.mean(),
            "low_pp": 100 * low,
            "high_pp": 100 * high,
            "p": p,
        }
        for metric in ("transform_s", "total_s"):
            times = frame.pivot(index="dataset", columns="classifier", values=metric)
            if not np.isfinite(times).all().all() or (times <= 0).any().any():
                raise ValueError(f"Invalid {metric}")
            row[metric.removesuffix("_s") + "_speedup"] = (
                times[reference] / times[candidate]
            ).median()
        results.append(row)

    table = pd.DataFrame(results)
    # Holm adjustment within the prespecified family of accuracy tests.
    ordered = table.p.sort_values()
    adjusted = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)
    table["p_holm"] = adjusted
    return table


def main():
    """Report missing datasets without running tests on a partial benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Results/STC/UCR-r0")
    parser.add_argument("datasets", type=Path, help="Universe 142 dataset list")
    study = parser.add_mutually_exclusive_group()
    study.add_argument(
        "--quality", action="store_true", help="Compare the six Phase 2 selectors"
    )
    study.add_argument(
        "--stc-steps", action="store_true", help="Compare consecutive steps"
    )
    args = parser.parse_args()
    names = args.datasets.read_text(encoding="utf-8-sig").split()
    if args.stc_steps:
        import tomllib

        folder = Path(__file__).parent
        if len(names) == 142:
            cfg = tomllib.loads((folder / "hali_steps_ucr.toml").read_text())
            names = sorted(set(names) - set(cfg["experiment"]["exclude_datasets"]))
            if len(names) != 129:
                parser.error("Expected the 129 retained UCR datasets")
        elif sorted(names) != sorted(
            (folder / "multiverse_core48.txt").read_text().split()
        ):
            parser.error("Supply the original UCR 142 or selected Multiverse 48 list")
    elif len(names) != 142 or len(set(names)) != 142:
        parser.error("Expected the 142 unique UCR dataset names")
    arms = STEP_ARMS if args.stc_steps else SELECTORS if args.quality else NAMES
    rows, missing = [], []
    for dataset in names:
        try:
            rows.extend(
                read_triplet(
                    args.root / "ShapeletBased",
                    dataset,
                    arms,
                )
            )
        except FileNotFoundError:
            missing.append(dataset)
    if missing:
        print(  # noqa: T201
            f"{len(names) - len(missing)}/{len(names)} complete. "
            f"Missing {', '.join(missing)}"
        )
        return
    frame = pd.DataFrame(rows)
    versions = frame[["aeon", "tsml_eval", "sklearn", "numpy", "numba"]]
    if (
        versions.isna().any().any()
        or len(versions.drop_duplicates()) != 1
        or not frame.aeon.str.startswith("276368489").all()
        or not (frame.seed == 0).all()
        or not (frame.draws == 10000).all()
        or not (frame.trees == 200).all()
    ):
        raise ValueError("Unexpected run settings or mixed environments")
    table = summarise(frame, quality=args.quality, stc_steps=args.stc_steps)
    if args.stc_steps:
        frame["peak_mib"] = frame.peak_rss_bytes / 2**20
        frame["proposal_fraction"] = frame.dilated_candidates / frame.draws
        frame["retained_fraction"] = frame.dilated_retained / frame.width
        print(  # noqa: T201
            frame.groupby("classifier")
            .agg(
                median_fit_s=("fit_s", "median"),
                median_predict_s=("predict_s", "median"),
                median_peak_mib=("peak_mib", "median"),
                dilated_proposed=("proposal_fraction", "mean"),
                dilated_retained=("retained_fraction", "mean"),
            )
            .to_string()
        )
    print(  # noqa: T201
        frame.groupby("classifier").agg(
            accuracy=("accuracy", "mean"),
            median_width=("width", "median"),
            transform_hours=("transform_s", lambda x: x.sum() / 3600),
            total_hours=("total_s", lambda x: x.sum() / 3600),
        )
    )
    print(table.to_string(index=False))  # noqa: T201
    frame.to_csv(args.root / "stc-by-dataset.csv", index=False)
    table.to_csv(args.root / "stc-paired.csv", index=False)


if __name__ == "__main__":
    main()
