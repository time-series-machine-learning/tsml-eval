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
    ADAPTIVE_ARMS,
    CALIB_ARMS,
    CONFIRM_ARMS,
    DILATION_ARMS,
    MIXED_ARMS,
    OCCURRENCE_ARMS,
    POOL_ARMS,
    SELECTORS,
    STEP_ARMS,
    WIDTH_ARMS,
    check_adaptive_pairing,
    check_calib_pairing,
    check_pool_pairing,
)

NAMES = ("STC", "STC-Fixed", "STC-Batch")


def read_triplet(root, dataset, names=NAMES, *, resample=0, expected_labels=None):
    """Check labels, provenance and timing units before pairing results."""
    rows = []
    labels = None
    identity = None
    mixed = tuple(names) == MIXED_ARMS
    occurrence = tuple(names) == OCCURRENCE_ARMS
    adaptive = tuple(names) == ADAPTIVE_ARMS
    calibration = tuple(names) == CALIB_ARMS
    pooling = tuple(names) == POOL_ARMS or calibration
    pool_metadata = {}
    adaptive_metadata = {}
    fixed_length = mixed or occurrence or adaptive or pooling
    threshold_digest = None
    count_predictions = None
    matched_counts = None
    raw = None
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
        if fixed_length or tuple(names) == STEP_ARMS:
            step = 2 if fixed_length else STEP_ARMS.index(name)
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
        if pooling:
            for key in ("imputed_train", "imputed_test", "variable_length"):
                run[key] = meta[key]
            if calibration and meta["test_cases"] != len(r.class_labels):
                raise ValueError(f"Unexpected calibration case count in {path}")
            pool_metadata[name] = meta
        if adaptive:
            for key in (
                "imputed_train",
                "imputed_test",
                "dilated_candidates",
                "variable_length",
            ):
                run[key] = meta[key]
            best = name in ADAPTIVE_ARMS[1::2]
            count = name in ADAPTIVE_ARMS[2:]
            if (
                meta["proba_normalisation"] != ("best_ig" if best else 0.8)
                or meta["remove_self_similar"]
                or meta["occurrence"] != ("count" if count else "none")
                or meta["width"] != meta["templates"] * (2 if count else 1)
                or meta["scored_versions"] != meta["draws"] * (2 if best else 1)
                or not 0
                <= meta["raw_retained"]
                <= min(meta["templates"], meta["raw_candidates"])
                or not 0
                <= meta["normalisation_ties"]
                <= meta["draws"] - meta["raw_candidates"]
                or (not best and meta["normalisation_ties"])
            ):
                raise ValueError(f"Unexpected adaptive configuration in {path}")
            adaptive_metadata[name] = meta
        if occurrence:
            for key in (
                "imputed_train",
                "imputed_test",
                "dilated_candidates",
                "dilated_retained",
                "raw_candidates",
                "raw_retained",
                "templates",
                "dictionary_sha256",
                "variable_length",
            ):
                run[key] = meta[key]
            feature = ("none", "count", "ppv")[OCCURRENCE_ARMS.index(name)]
            if (
                meta["occurrence"] != feature
                or meta["proba_normalisation"] != 0.8
                or meta["remove_self_similar"]
                or meta["width"] != meta["templates"] * (1 if feature == "none" else 2)
                or not 0 <= meta["raw_retained"] <= meta["templates"]
            ):
                raise ValueError(f"Unexpected occurrence configuration in {path}")
            if feature == "count":
                threshold_digest = meta["thresholds_sha256"]
                count_predictions = r.predictions
            if feature == "ppv" and threshold_digest != meta["thresholds_sha256"]:
                raise ValueError(f"Unpaired occurrence thresholds in {path}")
        if mixed:
            for key in ("imputed_train", "imputed_test", "dilated_candidates"):
                run[key] = meta[key]
            control = name == MIXED_ARMS[0]
            if (
                meta["proba_normalisation"] != (1.0 if control else 0.8)
                or meta["remove_self_similar"] != (name != MIXED_ARMS[2])
                or not 0
                <= meta["raw_retained"]
                <= min(meta["raw_candidates"], meta["width"])
                or meta["raw_candidates"] > meta["draws"]
                or (control and meta["raw_candidates"])
            ):
                raise ValueError(
                    f"Unexpected normalisation or overlap settings in {path}"
                )
            if not control:
                counts = meta["matched_counts"]
                predictions = np.asarray(meta["matched_predictions"])
                if (
                    len(counts) != len(meta["classes"])
                    or min(counts) < 0
                    or not 0 < sum(counts) <= meta["width"]
                    or predictions.shape != r.class_labels.shape
                    or not np.isin(predictions, np.arange(len(counts))).all()
                    or (matched_counts is not None and counts != matched_counts)
                    or (raw is not None and raw != meta["raw_candidates"])
                ):
                    raise ValueError(f"Unpaired overlap control in {path}")
                matched_counts, raw = counts, meta["raw_candidates"]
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
        if mixed:
            for key in (
                "raw_candidates",
                "raw_retained",
                "proba_normalisation",
                "remove_self_similar",
            ):
                rows[-1][key] = meta[key]
            if not control:
                rows[-1]["matched_width"] = sum(counts)
                rows[-1]["matched_accuracy"] = np.mean(predictions == labels)
        if occurrence:
            rows[-1]["occurrence"] = feature
            if feature == "ppv":
                rows[-1]["count_ppv_disagreements"] = int(
                    np.count_nonzero(count_predictions != r.predictions)
                )
                rows[-1]["test_cases"] = len(labels)
        if pooling:
            for key in (
                "response",
                "occurrence",
                "ranking",
                "ppv_wins",
                "ppv_wins_retained",
                "raw_candidates",
                "raw_retained",
                "templates",
                "dictionary_sha256",
                "proposal_sha256",
                "calibration_sha256",
                "thresholds_sha256",
                "candidate_cutoffs_sha256",
            ):
                rows[-1][key] = meta[key]
        if calibration:
            rows[-1]["raw_ppv_rule"] = meta["raw_ppv_rule"]
            for split in ("train", "test"):
                for mode in ("raw", "norm"):
                    prefix = f"{split}_{mode}_"
                    n = meta[prefix + "cells"]
                    width = n // meta[split + "_cases"]
                    for key in ("cells", "zeros", "ones", "constant"):
                        rows[-1][prefix + key] = meta[prefix + key]
                    for key in ("zeros", "ones", "constant"):
                        denom = width if key == "constant" else n
                        rows[-1][prefix + key + "_fraction"] = (
                            meta[prefix + key] / denom if denom else np.nan
                        )
        if adaptive:
            for key in (
                "raw_candidates",
                "normalisation_ties",
                "raw_retained",
                "templates",
                "proba_normalisation",
                "occurrence",
                "scored_versions",
                "proposal_sha256",
                "dictionary_sha256",
            ):
                rows[-1][key] = meta[key]
        if fixed_length or tuple(names) == STEP_ARMS:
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
    if calibration:
        check_calib_pairing(pool_metadata)
    elif pooling:
        check_pool_pairing(pool_metadata)
    if adaptive:
        check_adaptive_pairing(adaptive_metadata)
    return rows


def summarise(
    frame,
    *,
    quality=False,
    stc_steps=False,
    stc_mixed=False,
    stc_occurrence=False,
    stc_adaptive=False,
    stc_pool=False,
    stc_calib=False,
):
    """Positive deltas and speedups above one favour the candidate."""
    results = []
    accuracy = frame.pivot(index="dataset", columns="classifier", values="accuracy")
    names = STEP_ARMS if stc_steps else tuple(SELECTORS) if quality else NAMES
    if stc_mixed:
        names = MIXED_ARMS
    if stc_occurrence:
        names = OCCURRENCE_ARMS
    if stc_adaptive:
        names = ADAPTIVE_ARMS
    if stc_pool:
        names = POOL_ARMS
    if stc_calib:
        names = CALIB_ARMS
    if set(accuracy.columns) != set(names) or accuracy.isna().any().any():
        if stc_pool:
            raise ValueError("Every dataset needs five results")
        raise ValueError(
            "Every dataset needs all six results"
            if quality or stc_calib
            else "Every dataset needs four results"
            if stc_adaptive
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
    if stc_steps or stc_mixed:
        contrasts = [(names[0], names[1]), (names[1], names[2])]
    if stc_adaptive:
        contrasts = [(names[0], names[1]), (names[2], names[3])]
    if stc_pool:
        # Adjacent interventions plus both dot-product designs vs ED + count.
        contrasts = list(zip(names[:-1], names[1:], strict=True))
        contrasts.extend([(names[0], names[3]), (names[0], names[4])])
    if stc_calib:
        contrasts = [(names[i], names[i + j]) for i in (0, 3) for j in (1, 2)]
    if stc_mixed:
        matched = frame.pivot(
            index="dataset", columns="classifier", values="matched_accuracy"
        )
        for name in names[1:]:
            if matched[name].isna().any():
                raise ValueError("Missing matched comparison")
            accuracy[name + "-Matched"] = matched[name]
        contrasts.append((names[1] + "-Matched", names[2] + "-Matched"))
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
        # The matched forests reuse features and have no standalone timings.
        for metric in (
            () if candidate.endswith("-Matched") else ("transform_s", "total_s")
        ):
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
    study.add_argument(
        "--stc-mixed", action="store_true", help="Compare normalisation and overlap"
    )
    study.add_argument(
        "--stc-occurrence", action="store_true", help="Compare distance, count and PPV"
    )
    study.add_argument(
        "--stc-adaptive",
        action="store_true",
        help="Compare mixed and IG-selected normalisation",
    )
    study.add_argument(
        "--stc-pool",
        action="store_true",
        help="Compare ED, max pooling and PPV selection",
    )
    study.add_argument(
        "--stc-calib", action="store_true", help="Compare raw PPV calibration rules"
    )
    args = parser.parse_args()
    names = args.datasets.read_text(encoding="utf-8-sig").split()
    structured = (
        args.stc_steps
        or args.stc_mixed
        or args.stc_occurrence
        or args.stc_adaptive
        or args.stc_pool
        or args.stc_calib
    )
    if structured:
        import tomllib

        folder = Path(__file__).parent
        if len(names) == 142:
            config = "hali_mixed_ucr.toml" if args.stc_mixed else "hali_steps_ucr.toml"
            if args.stc_occurrence:
                config = "hali_occurrence_ucr.toml"
            if args.stc_adaptive:
                config = "hali_adaptive_ucr.toml"
            if args.stc_pool:
                config = "hali_pool_ucr.toml"
            if args.stc_calib:
                config = "hali_calib_ucr.toml"
            cfg = tomllib.loads((folder / config).read_text())
            names = sorted(set(names) - set(cfg["experiment"]["exclude_datasets"]))
            if len(names) != 129:
                parser.error("Expected the 129 retained UCR datasets")
        elif sorted(names) != sorted(
            (folder / "multiverse_core48.txt").read_text().split()
        ):
            parser.error("Supply the original UCR 142 or selected Multiverse 48 list")
        elif args.stc_pool or args.stc_calib:
            config = "hali_pool_mv.toml" if args.stc_pool else "hali_calib_mv.toml"
            cfg = tomllib.loads((folder / config).read_text())
            names = sorted(set(names) - set(cfg["experiment"]["exclude_datasets"]))
            if len(names) != 42:
                parser.error("Expected the 42 retained Multiverse datasets")
    elif len(names) != 142 or len(set(names)) != 142:
        parser.error("Expected the 142 unique UCR dataset names")
    arms = STEP_ARMS if args.stc_steps else SELECTORS if args.quality else NAMES
    if args.stc_mixed:
        arms = MIXED_ARMS
    if args.stc_occurrence:
        arms = OCCURRENCE_ARMS
    if args.stc_adaptive:
        arms = ADAPTIVE_ARMS
    if args.stc_pool:
        arms = POOL_ARMS
    if args.stc_calib:
        arms = CALIB_ARMS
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
    table = summarise(
        frame,
        quality=args.quality,
        stc_steps=args.stc_steps,
        stc_mixed=args.stc_mixed,
        stc_occurrence=args.stc_occurrence,
        stc_adaptive=args.stc_adaptive,
        stc_pool=args.stc_pool,
        stc_calib=args.stc_calib,
    )
    if args.stc_occurrence:
        print(  # noqa: T201
            frame.groupby(["variable_length", "classifier"]).accuracy.agg(
                ["size", "mean"]
            )
        )
        print(  # noqa: T201
            frame[frame.occurrence == "ppv"]
            .groupby("variable_length")[["count_ppv_disagreements", "test_cases"]]
            .sum()
        )
    if args.stc_mixed:
        frame["raw_proposed_fraction"] = frame.raw_candidates / frame.draws
        frame["raw_retained_fraction"] = frame.raw_retained / frame.width
        print(  # noqa: T201
            frame.groupby("classifier")[
                ["raw_proposed_fraction", "raw_retained_fraction", "matched_accuracy"]
            ].mean()
        )
    if args.stc_adaptive:
        frame["raw_fraction"] = frame.raw_candidates / frame.draws
        frame["tie_fraction"] = frame.normalisation_ties / frame.draws
        frame["raw_retained_fraction"] = frame.raw_retained / frame.templates
        print(  # noqa: T201
            frame.groupby("classifier")[
                ["raw_fraction", "tie_fraction", "raw_retained_fraction"]
            ]
            .mean()
            .to_string()
        )
    if args.stc_calib:
        metrics = [
            c for c in frame if c.endswith("_fraction") and c.startswith("test_")
        ]
        print(frame.groupby("classifier")[metrics].agg(["mean", "count"]).to_string())  # noqa: T201
    if args.stc_pool or args.stc_calib:
        frame["ppv_win_fraction"] = frame.ppv_wins / frame.draws
        frame["ppv_retained_fraction"] = frame.ppv_wins_retained / frame.templates
        frame["raw_retained_fraction"] = frame.raw_retained / frame.templates
        print(  # noqa: T201
            frame.groupby("classifier")[
                ["raw_retained_fraction", "ppv_win_fraction", "ppv_retained_fraction"]
            ]
            .mean()
            .to_string()
        )
    if args.stc_pool:
        digests = frame.pivot(
            index="dataset", columns="classifier", values="dictionary_sha256"
        )
        print(  # noqa: T201
            "Identical ED and corrected dictionaries",
            int((digests[POOL_ARMS[1]] == digests[POOL_ARMS[2]]).sum()),
        )
    if structured:
        frame["peak_mib"] = frame.peak_rss_bytes / 2**20
        frame["proposal_fraction"] = frame.dilated_candidates / frame.draws
        frame["retained_fraction"] = frame.dilated_retained / (
            frame.templates
            if args.stc_occurrence
            or args.stc_adaptive
            or args.stc_pool
            or args.stc_calib
            else frame.width
        )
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
