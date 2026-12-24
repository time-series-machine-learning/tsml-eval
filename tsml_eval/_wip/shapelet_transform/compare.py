"""Run paired STCs on the same UCR split and CPU, keeping separate predictions."""

import argparse
import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path
from time import perf_counter

import aeon
import numba
import numpy as np
import sklearn
from aeon.base._base import _clone_estimator
from aeon.classification.sklearn import RotationForestClassifier
from aeon.transformations.collection.shapelet_based import RandomShapeletTransform
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

from tsml_eval._wip.shapelet_transform import (
    BatchShapeletTransform,
    FixedRandomShapeletTransform,
)
from tsml_eval._wip.shapelet_transform._quality_study import (
    CONFIRM_ARMS,
    DILATION_ARMS,
    DILATION_CONTROLS,
    DILATION_DESIGNS,
    ADAPTIVE_ARMS,
    CALIB_ARMS,
    CASE_ROTF,
    CLASS_FLOOR,
    RANDOM_FILL,
    CREDIT_FLOOR,
    CREDIT_RANK,
    HILBERT_FLOOR,
    ALPHA_ARMS,
    CHECKPOINT,
    CHECKPOINT_ARMS,
    CHECKPOINT_CONFIG,
    CHECKPOINT_THREE,
    CHECKPOINT_THREE_ARMS,
    CHECKPOINT_THREE_EXTRA,
    CHECKPOINT_THREE_HEAD,
    CHECKPOINT_THREE_RESAMPLED,
    CHECKPOINT_THREE_TREES,
    CHECKPOINT_THREE_TREES_HEAD,
    CHECKPOINT_TWO,
    CHECKPOINT_TWO_TREE,
    REPRESENTATION_ARMS,
    RIDGE_SUFFIX,
    EXTRA_TREES,
    EXTRA_TREES_COUNT,
    MATCHED_ROTF,
    ROTF_ARMS,
    SOURCE_ROTF,
    MIXED_ARMS,
    OCCURRENCE_ARMS,
    POOL_ARMS,
    RANKS,
    SAMPLING_ARMS,
    SELECTORS,
    SIMPLE_HEAD_ARMS,
    checkpoint_three_outputs,
    channel_draws,
    STEP_ARMS,
    UNIFORM_CASE,
    WIDTH_ARMS,
    check_adaptive_pairing,
    check_calib_pairing,
    check_pool_pairing,
)
from tsml_eval._wip.shapelet_transform.width_compare import evaluate_width
from tsml_eval.utils.datasets import load_experiment_data
from tsml_eval.utils.resampling import stratified_resample_data
from tsml_eval.utils.results_writing import write_classification_results

TRANSFORMS = {
    "STC": RandomShapeletTransform,
    "STC-Fixed": FixedRandomShapeletTransform,
    "STC-Batch": BatchShapeletTransform,
}


def _ppv_diagnostics(train, test, flags):
    """Measure saturation after timing, including constant feature counts."""
    stats = {}
    maxima = hashlib.sha256()
    normalised = hashlib.sha256()
    width = len(flags)
    for split, data in (("train", train), ("test", test)):
        stats[split + "_cases"] = len(data)
        for start in range(0, len(data), 256):
            block = data[start : start + 256]
            maxima.update(np.ascontiguousarray(block[:, :width]))
            normalised.update(np.ascontiguousarray(block[:, width:][:, flags]))
        ppv = data[:, width:]
        for mode, mask in (("raw", ~flags), ("norm", flags)):
            prefix = f"{split}_{mode}_"
            stats[prefix + "cells"] = int(len(data) * mask.sum())
            stats[prefix + "zeros"] = 0
            stats[prefix + "ones"] = 0
            stats[prefix + "constant"] = 0
            for j in np.flatnonzero(mask):
                col = ppv[:, j]
                stats[prefix + "zeros"] += int(np.count_nonzero(col == 0))
                stats[prefix + "ones"] += int(np.count_nonzero(col == 1))
                stats[prefix + "constant"] += int(np.ptp(col) == 0)
    stats.update(max_sha256=maxima.hexdigest(), norm_ppv_sha256=normalised.hexdigest())
    return stats


def evaluate(
    name,
    X_train,
    y_train,
    X_test,
    *,
    seed=0,
    draws=10000,
    trees=200,
    width=None,
    stc_steps=False,
    cache_dir=None,
    train_estimate=False,
    export=None,
    extra_heads=(),
):
    """Reproduce aeon STC's default non-contracted fit and probability prediction.

    STC constructs RST internally. Split its two stages here to time each without
    editing aeon. _clone_estimator reproduces STC's derived Rotation Forest seed.
    extra_heads names heads.py heads to fit, after the forest, on the same
    features; their outputs are returned under "extra_heads".
    """
    options = {}
    rank_name = name
    forest_type = RotationForestClassifier
    forest_args = {}
    rotf_arm = name if name in ROTF_ARMS else None
    floor_arm = name in (
        CLASS_FLOOR,
        RANDOM_FILL,
        CREDIT_FLOOR,
        HILBERT_FLOOR,
        *REPRESENTATION_ARMS,
        *ALPHA_ARMS,
        *CHECKPOINT_ARMS,
        CHECKPOINT_TWO,
        *CHECKPOINT_THREE_ARMS,
    )
    use_hilbert = name in (HILBERT_FLOOR, *ALPHA_ARMS) or (
        name in REPRESENTATION_ARMS and "-Hilbert" in name
    )
    alpha = ALPHA_ARMS.get(name)
    use_diff = name in REPRESENTATION_ARMS
    checkpoint = name in (*CHECKPOINT_ARMS, CHECKPOINT_TWO)
    if checkpoint:
        use_hilbert = CHECKPOINT_CONFIG["hilbert"]
        use_diff = CHECKPOINT_CONFIG["diff"]
        alpha = CHECKPOINT_CONFIG["alpha"]
        options.update(
            checkpoint=name.removesuffix(RIDGE_SUFFIX),
            **{f"checkpoint_{k}": v for k, v in CHECKPOINT_CONFIG.items()},
        )
    three = name in CHECKPOINT_THREE_ARMS
    channel_options = {}
    use_tangent_space = False
    image_order = None
    if three:
        config = CHECKPOINT_THREE_ARMS[name]
        use_hilbert, use_diff, alpha = config["hilbert"], config["diff"], config["alpha"]
        channel_options = {
            k: config[k]
            for k in (
                "shapelet_channels",
                "proba_multichannel",
                "channel_count",
                "stopping",
                "coupling",
                "coupling_max_pairs",
                "lean",
                "score_cases",
                "across_views",
            )
            if k in config
        }
        use_tangent_space = bool(config.get("tangent_space", False))
        image_order = config.get("image_order")
        # The draw arms change only the number of candidates. Study C's
        # rules scale them with the input channel count, before Hilbert.
        draws = config.get("draws", draws)
        if "draws_rule" in config:
            draws = channel_draws(draws, X_train[0].shape[0], config["draws_rule"])
        if "dictionary" in config:
            # The transform's own default is min(10 n, 1000).
            channel_options["max_shapelets"] = min(
                10 * len(y_train), config["dictionary"]
            )
        options.update(
            checkpoint=name, **{f"checkpoint_{k}": v for k, v in config.items()}
        )
    ridge_head = name.endswith(RIDGE_SUFFIX)
    if ridge_head:
        from tsml_eval._wip.shapelet_transform._ridge_head import RidgeHead

        options.update(classifier_type="RidgeClassifierCV")
    if name == CHECKPOINT_TWO:
        from sklearn.tree import DecisionTreeClassifier

        forest_args = {"base_estimator": DecisionTreeClassifier(**CHECKPOINT_TWO_TREE)}
        options.update(base_estimator="DecisionTreeClassifier", **CHECKPOINT_TWO_TREE)
    random_fill = name == RANDOM_FILL
    design = CREDIT_RANK if name == CREDIT_FLOOR else "STC-Rank-BinaryF"
    if three:
        design = config.get("design", design)
    if floor_arm:
        name = "STC-Rank-BinaryF"
    elif name == EXTRA_TREES:
        from sklearn.ensemble import ExtraTreesClassifier

        name = "STC-Rank-BinaryF"
        forest_type = ExtraTreesClassifier
        forest_args = {"criterion": "entropy", "max_features": "sqrt"}
        options.update(
            classifier_type=forest_type.__name__,
            training_cases=len(y_train),
            **forest_args,
        )
    elif rotf_arm:
        from tsml_eval._wip.shapelet_transform._case_rotation_forest import (
            CaseRotationForestClassifier,
            MatchedRotationForestClassifier,
            SourceRotationForestClassifier,
        )

        name = "STC-Rank-BinaryF"
        forest_type = {
            CASE_ROTF: CaseRotationForestClassifier,
            MATCHED_ROTF: MatchedRotationForestClassifier,
            SOURCE_ROTF: SourceRotationForestClassifier,
        }[rotf_arm]
        options.update(pca_sampling=forest_type.__name__, training_cases=len(y_train))
    adaptive = name in ADAPTIVE_ARMS[1::2]
    pooling = (
        name in POOL_ARMS
        or name in CALIB_ARMS
        or name in RANKS
        or name in SAMPLING_ARMS
    )
    overlap = name in OCCURRENCE_ARMS or adaptive or pooling
    occurrence = name in OCCURRENCE_ARMS[1:] or name == ADAPTIVE_ARMS[3]
    if stc_steps:
        import psutil

        from tsml_eval._wip.shapelet_transform.confirmation import (
            _peak_bytes,
            _reset_peak,
        )
        from tsml_eval._wip.shapelet_transform.dilation import point_counts

        step = 2 if name in MIXED_ARMS or overlap else STEP_ARMS.index(name)
        shortest = min(x.shape[1] for x in X_train)
        cls = BatchShapeletTransform
        options["use_dilation"] = step > 0
        if step == 2:
            k = int(point_counts(shortest, False)[0])
            options.update(min_shapelet_length=k, max_shapelet_length=k)
            options.update(
                proba_normalisation=1.0 if name == STEP_ARMS[2] else 0.8,
                remove_self_similar=not overlap,
            )
            if adaptive:
                options["proba_normalisation"] = "best_ig"
    elif name in SELECTORS:
        measure, exclude = SELECTORS[name]
        options = {"quality_measure": measure, "exclude_source": exclude}
        cls = BatchShapeletTransform
    else:
        cls = TRANSFORMS[name]
    if floor_arm:
        from tsml_eval._wip.shapelet_transform._class_floor import ClassFloorTransform

        transform = ClassFloorTransform(
            points=k,
            n_shapelet_samples=draws,
            random_state=seed,
            min_per_class=100,
            random_fill=random_fill,
            min_total=1000 if random_fill else 0,
            design=design,
            hilbert=use_hilbert,
            diff=use_diff,
            alpha=alpha,
            **channel_options,
        )
    elif pooling:
        from tsml_eval._wip.shapelet_transform.pooling import PoolingTransform

        transform = PoolingTransform(
            name,
            points=k,
            n_shapelet_samples=draws,
            max_shapelets=width,
            random_state=seed,
        )
    else:
        transform = cls(
            n_shapelet_samples=draws,
            batch_size=100,
            n_jobs=1,
            random_state=seed,
            max_shapelets=width,
            **options,
        )
    head_info = {}
    if ridge_head:
        forest = RidgeHead(random_state=seed)
    elif three:
        from tsml_eval._wip.shapelet_transform.heads import make_head

        forest, head_info = make_head(CHECKPOINT_THREE_HEAD, seed)
        options.update(head_info)
    else:
        forest = _clone_estimator(forest_type(n_estimators=trees, **forest_args), seed)
        forest.n_jobs = 1
    if overlap:
        from tsml_eval._wip.shapelet_transform.occurrence import (
            augment,
            dictionary_digest,
            thresholds,
        )

        ppv = name == OCCURRENCE_ARMS[2]

    if stc_steps:
        baseline = psutil.Process().memory_info().rss
        fit_reset = _reset_peak()
    start = perf_counter()
    train = transform.fit_transform(X_train, y_train)
    if occurrence:
        cutoffs = thresholds(transform, X_train, y_train, seed)
        train = augment(transform, X_train, train, cutoffs, ppv=ppv)
    shapelet_width = train.shape[1]
    ts_model = None
    if use_tangent_space:
        from tsml_eval._wip.shapelet_transform._coupling import TangentSpaceFeatures
        from tsml_eval._wip.shapelet_transform._probability_heads import (
            ColumnSliceHead,
            VoteHead,
        )

        ts_start = perf_counter()
        ts_model = TangentSpaceFeatures()
        train_ts = ts_model.fit_transform(X_train)
        ts_fit_transform = perf_counter() - ts_start
        train = np.hstack((train, train_ts))
        if isinstance(forest, VoteHead):
            forest.estimators = [
                ColumnSliceHead(forest.estimators[0], shapelet_width),
                *forest.estimators[1:],
            ]
        options.update(
            shapelet_width=int(shapelet_width),
            ts_features_dim=int(train_ts.shape[1]),
            ts_fit_transform_s=ts_fit_transform,
            ts_metric=ts_model.metric_used_,
        )
    if image_order is not None:
        from tsml_eval._wip.shapelet_transform._image_shapelets import ImageShapelets

        image_start = perf_counter()
        images = ImageShapelets(image_order, random_state=seed).fit(X_train, y_train)
        train = np.hstack((train, images.transform(X_train)))
        options.update(
            images.stats(),
            shapelet_width=int(shapelet_width),
            image_fit_transform_s=perf_counter() - image_start,
        )
    fit_transform = perf_counter() - start
    if train.ndim != 2 or not train.shape[1]:
        raise ValueError(f"{name} retained no features, cannot fit Rotation Forest")
    train = np.nan_to_num(train, copy=False, nan=-1, posinf=-1, neginf=-1)
    if rotf_arm == SOURCE_ROTF:
        # PoolingTransform emits all MAX columns followed by all PPV columns.
        labels = np.tile([s[5] for s in transform.shapelets], 2)
        forest.fit(train, y_train, feature_classes=labels)
    elif train_estimate:
        options["oob_probabilities"] = forest.fit_predict_proba(train, y_train)
        if three:
            options["train_estimate"] = (
                f"{type(forest).__name__}-{forest.train_estimate_kind}"
            )
    else:
        forest.fit(train, y_train)
    fit = perf_counter() - start
    if stc_steps:
        fit_peak = _peak_bytes()
        predict_reset = _reset_peak()

    start = perf_counter()
    test = transform.transform(X_test)
    if occurrence:
        test = augment(transform, X_test, test, cutoffs, ppv=ppv)
    if ts_model is not None:
        ts_pstart = perf_counter()
        test_ts = ts_model.transform(X_test)
        options.update(ts_transform_s=perf_counter() - ts_pstart)
        test = np.hstack((test, test_ts))
    if image_order is not None:
        image_start = perf_counter()
        test = np.hstack((test, images.transform(X_test)))
        options.update(image_transform_s=perf_counter() - image_start)
    transform_time = perf_counter() - start
    probabilities = forest.predict_proba(
        np.nan_to_num(test, copy=False, nan=-1, posinf=-1, neginf=-1)
    )
    predict = perf_counter() - start
    if stc_steps:
        predict_peak = _peak_bytes()
        options.update(
            step=step,
            series_length=shortest,
            n_channels=X_train[0].shape[0],
            dilated_candidates=int(transform.n_dilated_candidates_),
            dilated_retained=int(np.count_nonzero(transform.dilations_ > 1)),
            raw_candidates=transform.n_raw_candidates_,
            raw_retained=int(np.count_nonzero(~transform.normalise_)),
            max_stride=int(transform.dilations_.max()),
            baseline_rss_bytes=baseline,
            fit_peak_rss_bytes=fit_peak,
            predict_peak_rss_bytes=predict_peak if predict_reset else None,
            peak_rss_bytes=max(fit_peak, predict_peak),
            rss_scope="phase" if fit_reset and predict_reset else "worker",
            fit_memory_bytes=max(0, fit_peak - baseline),
        )
        if overlap:
            options.update(
                proposal_sha256=transform.proposal_sha256_,
                normalisation_ties=transform.n_normalisation_ties_,
                scored_versions=transform.n_shapelet_samples_ * (2 if adaptive else 1),
                occurrence=("ppv" if ppv else "count") if occurrence else "none",
                templates=len(transform.shapelets),
                dictionary_sha256=dictionary_digest(transform),
                variable_length=any(
                    case.shape[1] != shortest
                    for split in (X_train, X_test)
                    for case in split
                ),
            )
            if pooling:
                options.update(transform.pool_stats_)
                if name in CALIB_ARMS:
                    options.update(_ppv_diagnostics(train, test, transform.normalise_))
            if occurrence:
                options.update(
                    thresholds_sha256=hashlib.sha256(cutoffs.tobytes()).hexdigest(),
                    zero_thresholds=int(np.count_nonzero(cutoffs == 0)),
                )
        if cache_dir is not None and name in MIXED_ARMS[1:]:
            # Outside timing and RSS measurements. Keep the IG-ordered columns
            # so the overlap comparison can also hold each class count fixed.
            np.savez(
                Path(cache_dir) / name,
                train=train,
                test=test,
                source=[s[5] for s in transform.shapelets],
            )
    if extra_heads:
        from tsml_eval._wip.shapelet_transform.heads import make_head

        forest = None
        # Memory peaks and the forest settings belong to the first head only.
        own = {
            "base_estimator",
            "oob_probabilities",
            "baseline_rss_bytes",
            "fit_peak_rss_bytes",
            "predict_peak_rss_bytes",
            "peak_rss_bytes",
            "rss_scope",
            "fit_memory_bytes",
            "train_estimate",
            *CHECKPOINT_TWO_TREE,
            *head_info,
        }
        shared = {k: v for k, v in options.items() if k not in own}
        shared.update(
            checkpoint=rank_name if three else CHECKPOINT,
            transform=type(transform).__name__,
            draws=draws,
            width=train.shape[1],
            fit_transform_s=fit_transform,
            transform_s=transform_time,
        )
        test = np.nan_to_num(test, copy=False, nan=-1, posinf=-1, neginf=-1)
        extra_outputs = {}
        for head in extra_heads:
            model, info = make_head(head, seed)
            if use_tangent_space:
                from tsml_eval._wip.shapelet_transform._probability_heads import (
                    ColumnSliceHead,
                    VoteHead,
                )

                if isinstance(model, VoteHead):
                    model.estimators = [
                        ColumnSliceHead(model.estimators[0], shapelet_width),
                        *model.estimators[1:],
                    ]
            start = perf_counter()
            if train_estimate:
                oob = model.fit_predict_proba(train, y_train)
            else:
                model.fit(train, y_train)
            head_fit = perf_counter() - start
            start = perf_counter()
            head_probs = model.predict_proba(test)
            head_predict = perf_counter() - start
            stats = {
                **shared,
                **info,
                "trees": info.get("n_estimators"),
                "fit_s": fit_transform + head_fit,
                "predict_s": transform_time + head_predict,
                "head_fit_s": head_fit,
                "head_predict_s": head_predict,
            }
            if train_estimate:
                stats["oob_probabilities"] = oob
                if three:
                    kind = getattr(model, "train_estimate_kind", "OOB")
                    stats["train_estimate"] = f"{type(model).__name__}-{kind}"
            extra_outputs[head] = (head_probs, stats)
        options.update(
            head_fit_s=fit - fit_transform,
            head_predict_s=predict - transform_time,
            extra_heads=extra_outputs,
        )
    if export is not None:
        from tsml_eval._wip.shapelet_transform._transform_export import (
            save_transform,
        )

        header = (
            f"STC checkpoint {options.get('checkpoint')} features, "
            f"config {CHECKPOINT_CONFIG}, dataset {export['dataset']}, "
            f"resample {seed}. Each case is one series: MAX for the "
            f"{len(transform.shapelets)} shapelets in dictionary order, then PPV. "
            f"dictionary_sha256 {options.get('dictionary_sha256')} "
            f"proposal_sha256 {options.get('proposal_sha256')} "
            f"thresholds_sha256 {options.get('thresholds_sha256')} "
            f"tsml_eval {os.environ.get('STC_EVAL_COMMIT')} "
            f"aeon {os.environ.get('STC_AEON_COMMIT')}"
        )
        options.update(
            save_transform(
                export["directory"],
                export["dataset"],
                train,
                test,
                export["y_train"],
                export["y_test"],
                header,
            )
        )
    return probabilities, {
        **options,
        "transform": type(transform).__name__,
        "draws": draws,
        "trees": trees,
        "width": train.shape[1],
        "fit_transform_s": fit_transform,
        "transform_s": transform_time,
        "fit_s": fit,
        "predict_s": predict,
    }


def _match_overlap_counts(outputs, cache_dir, y):
    """Refit only the forests that lose columns under common class quotas."""
    classes = len(np.unique(y))
    sources = {}
    for name in MIXED_ARMS[1:]:
        with np.load(Path(cache_dir) / f"{name}.npz") as bank:
            sources[name] = bank["source"]
    counts = np.minimum.reduce(
        [np.bincount(s, minlength=classes) for s in sources.values()]
    )
    if not counts.sum():
        raise ValueError("Overlap variants have no common class budget")
    for name, source in sources.items():
        probs, stats = outputs[name]
        if len(source) > counts.sum():
            cols = np.sort(
                np.concatenate(
                    [np.flatnonzero(source == c)[:n] for c, n in enumerate(counts)]
                )
            )
            forest = _clone_estimator(
                RotationForestClassifier(n_estimators=stats["trees"]), 0
            )
            forest.n_jobs = 1
            with np.load(Path(cache_dir) / f"{name}.npz") as bank:
                forest.fit(bank["train"][:, cols], y)
                probs = forest.predict_proba(bank["test"][:, cols])
        stats.update(
            matched_counts=counts.tolist(), matched_predictions=probs.argmax(1).tolist()
        )


def _interpolate_missing(X):
    """Fill each affected channel within its own case, without using labels."""
    missing = 0
    for case in X:
        for series in case:
            mask = np.isnan(series)
            if mask.any():
                missing += int(mask.sum())
                valid = np.flatnonzero(~mask)
                series[mask] = (
                    np.interp(np.flatnonzero(mask), valid, series[valid])
                    if valid.size
                    else 0.0
                )
    return missing


def _write_prediction(root, name, dataset, y, probabilities, metadata, *, train=False):
    """Publish complete tsml files atomically for the Slurm completion check."""
    folder = root / name / "Predictions" / dataset
    folder.mkdir(parents=True, exist_ok=True)
    prediction = probabilities.argmax(axis=1)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        write_classification_results(
            prediction,
            probabilities,
            y,
            name,
            dataset,
            tmp,
            split="TRAIN" if train else "TEST",
            resample_id=metadata["seed"],
            time_unit="MILLISECONDS",
            parameter_info=json.dumps(metadata, sort_keys=True, allow_nan=False),
            accuracy=float(np.mean(y == prediction)),
            fit_time=-1 if train else round(1000 * metadata["fit_s"]),
            predict_time=-1 if train else round(1000 * metadata["predict_s"]),
            train_estimate_method="Custom" if train else "N/A",
            fit_and_estimate_time=round(1000 * metadata["fit_s"]) if train else -1,
            memory_usage=metadata.get("fit_memory_bytes", -1),
            n_classes=probabilities.shape[1],
        )
        filename = f"{'train' if train else 'test'}Resample{metadata['seed']}.csv"
        (Path(tmp) / filename).replace(folder / filename)


def _check_train_pair(path, dataset, y, test_probs, train_probs, stats):
    """Verify that HC2 will combine the same split, dictionary and fitted forest."""
    from tsml_eval.evaluation.storage.classifier_results import load_classifier_results

    ref = load_classifier_results(path, calculate_stats=False)
    previous = json.loads(ref.parameter_info)
    if (
        (ref.dataset_name, ref.classifier_name, ref.split, ref.resample_id)
        != (dataset, "STC-Rank-BinaryF", "TEST", 0)
        or not np.array_equal(ref.class_labels, y)
        or not np.allclose(ref.probabilities, test_probs, rtol=1e-8, atol=1e-10)
        or not np.isfinite(train_probs).all()
        or np.any(train_probs < 0)
        or not np.allclose(train_probs.sum(axis=1), 1)
        or train_probs.shape[1] != test_probs.shape[1]
        or any(
            previous[k] != stats[k]
            for k in (
                "classes",
                "seed",
                "draws",
                "trees",
                "quality_measure",
                "exclude_source",
                "proposal_sha256",
                "dictionary_sha256",
                "thresholds_sha256",
                "aeon",
            )
        )
    ):
        raise ValueError(f"Unpaired Binary F train estimates for {dataset}")


def compare(
    data,
    results,
    dataset,
    resample=0,
    *,
    quality=False,
    matched_width=False,
    dilation=False,
    confirm_dilation=False,
    rdst_only=False,
    multiverse=False,
    stc_steps=False,
    stc_mixed=False,
    stc_occurrence=False,
    stc_adaptive=False,
    stc_pool=False,
    stc_calib=False,
    rank=None,
    binaryf_train=False,
    train=False,
    export_transforms=True,
    simple_heads=False,
    c3_only=False,
    c3_trees=False,
):
    """Use the standard tsml-eval split and seed once for all variants.

    train writes out-of-bag train files and is required for, and only allowed
    with, STC-C2 and the STC-C3 arms. export_transforms=False stops split 0 of STC-C1 saving its
    features, for runs whose transforms would not fit the quota. simple_heads
    also fits the SIMPLE_HEAD_ARMS heads on C2's features in the same task.
    c3_trees fits STC-C3 and writes only STC-C3-T500, the vote with 500 trees in
    SimpleRotF on the same transform. STC-C3's own files exist already.
    """
    results = Path(results)
    if train != (rank in (CHECKPOINT_TWO, *CHECKPOINT_THREE_ARMS)):
        raise ValueError(
            f"{CHECKPOINT_TWO} and {CHECKPOINT_THREE} always write train files, "
            "other arms never"
        )
    if c3_only and rank not in (CHECKPOINT_THREE, *CHECKPOINT_THREE_RESAMPLED):
        raise ValueError("--c3-only runs only STC-C3 and its resampled arms")
    if c3_trees and (rank != CHECKPOINT_THREE or c3_only):
        raise ValueError("--c3-trees runs only STC-C3, without --c3-only")
    if simple_heads and rank != CHECKPOINT_TWO:
        raise ValueError(f"The simple heads run only with {CHECKPOINT_TWO}")
    if binaryf_train and (resample != 0 or rank != "STC-Rank-BinaryF"):
        raise ValueError("Binary F train estimates require split zero")
    variants = SELECTORS if quality else TRANSFORMS
    step_studies = (
        stc_steps,
        stc_mixed,
        stc_occurrence,
        stc_adaptive,
        stc_pool,
        stc_calib,
    )
    if any(step_studies):
        if (
            resample
            or sum(step_studies) != 1
            or quality
            or matched_width
            or dilation
            or confirm_dilation
            or multiverse
        ):
            raise ValueError("STC steps use resample 0 only")
        variants = MIXED_ARMS if stc_mixed else STEP_ARMS
        if stc_occurrence:
            variants = OCCURRENCE_ARMS
        if stc_adaptive:
            variants = ADAPTIVE_ARMS
        if stc_pool:
            variants = POOL_ARMS
        if stc_calib:
            variants = CALIB_ARMS
    if rank is not None:
        if (
            (
                rank not in RANKS
                and rank
                not in (
                    UNIFORM_CASE,
                    EXTRA_TREES,
                    CLASS_FLOOR,
                    RANDOM_FILL,
                    CREDIT_FLOOR,
                    HILBERT_FLOOR,
                    *REPRESENTATION_ARMS,
                    *ALPHA_ARMS,
                    *CHECKPOINT_ARMS,
                    CHECKPOINT_TWO,
                    *CHECKPOINT_THREE_ARMS,
                    *ROTF_ARMS,
                )
            )
            or resample not in range(30)
            or (
                resample != 0
                and rank
                not in (
                    "STC-Rank-BinaryF",
                    *CHECKPOINT_ARMS,
                    CHECKPOINT_TWO,
                    CHECKPOINT_THREE,
                    *(CHECKPOINT_THREE_RESAMPLED if c3_only else ()),
                )
            )
            or any(step_studies)
            or quality
            or matched_width
            or dilation
            or confirm_dilation
            or multiverse
        ):
            raise ValueError("Only STC-Rank-BinaryF supports resamples 1-29")
        variants = (rank, *SIMPLE_HEAD_ARMS) if simple_heads else (rank,)
        if rank in CHECKPOINT_THREE_ARMS and not c3_only:
            variants = checkpoint_three_outputs(rank)
        if c3_trees:
            variants = (CHECKPOINT_THREE_TREES,)
    if rdst_only:
        if (
            resample not in range(1, 30)
            or any(step_studies)
            or rank is not None
            or any((quality, matched_width, dilation, confirm_dilation, multiverse))
        ):
            raise ValueError("Standalone RDST uses resamples 1-29 only")
        variants = ("RDST",)
    if multiverse:
        if resample != 0 or quality or matched_width or dilation or confirm_dilation:
            raise ValueError("Multiverse uses resample 0 only")
        variants = CONFIRM_ARMS
    if confirm_dilation:
        if resample not in range(1, 30) or quality or matched_width or dilation:
            raise ValueError("Dilation confirmation uses resamples 1-29 only")
        variants = CONFIRM_ARMS
    if dilation:
        if resample != 0 or quality or matched_width:
            raise ValueError("The dilation comparison uses resample 0 only")
        variants = DILATION_ARMS
    if matched_width:
        if resample != 0 or quality:
            raise ValueError("The matched width comparison uses resample 0 only")
        variants = WIDTH_ARMS
    files = [
        results / name / "Predictions" / dataset / f"testResample{resample}.csv"
        for name in variants
    ]
    if binaryf_train:
        if not files[0].is_file():
            raise FileNotFoundError(files[0])
        if files[0].with_name("trainResample0.csv").is_file():
            return
    elif all(
        f.is_file() and f.stat().st_size
        for f in files
        + ([f.with_name(f"trainResample{resample}.csv") for f in files] if train else [])
    ):
        return
    X_train, y_train, X_test, y_test, shuffle = load_experiment_data(
        data, dataset, resample, False
    )
    if shuffle:
        X_train, y_train, X_test, y_test = stratified_resample_data(
            X_train, y_train, X_test, y_test, random_state=resample
        )
    encoder = LabelEncoder().fit(y_train)
    y_train = encoder.transform(y_train)
    y_test = encoder.transform(y_test)
    # Above this boundary the existing round-robin result already uses 1,000.
    # Publish the small-case control before the primary completion file.
    if rank == UNIFORM_CASE and len(y_train) < 100:
        variants = SAMPLING_ARMS
    # Retain the original order for split zero. Vary run order independently
    # of the RNGs used for resampling, candidate generation and the forest.
    key = dataset if resample == 0 else f"{dataset}:{resample}"
    order_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")
    pools = DILATION_DESIGNS if dilation else variants
    order = np.random.default_rng(order_seed).permutation(list(pools)).tolist()
    if simple_heads or rank in CHECKPOINT_THREE_ARMS:
        # One task fits the first head, then each extra head on its features.
        order = list(variants)
    if dilation:
        i = order.index("MinIG-Dilated") + 1
        order[i:i] = list(DILATION_CONTROLS)
    metadata = {
        "host": platform.node(),
        "job": os.environ.get("SLURM_JOB_ID"),
        "aeon": os.environ.get("STC_AEON_COMMIT"),
        "aeon_file": aeon.__file__,
        "tsml_eval": os.environ.get("STC_EVAL_COMMIT"),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "numba": numba.__version__,
        "order": order,
        "seed": resample,
        "classes": encoder.classes_.tolist(),
    }
    with threadpool_limits(limits=1):
        # Compile and load caches on disjoint data before measuring any variant.
        warm = np.random.default_rng(1).normal(size=(16, 1, 24))
        if any(step_studies) or rank is not None:
            from tsml_eval._wip.shapelet_transform.confirmation import run_step

            metadata["imputed_train"] = _interpolate_missing(X_train)
            metadata["imputed_test"] = _interpolate_missing(X_test)
            if binaryf_train:
                probs, stats = run_step(
                    rank, X_train, y_train, X_test, train_estimate=True
                )
                train_probs = stats.pop("oob_probabilities")
                stats.update(metadata, train_estimate="RotationForest-OOB")
                _check_train_pair(files[0], dataset, y_test, probs, train_probs, stats)
                _write_prediction(
                    results, rank, dataset, y_train, train_probs, stats, train=True
                )
                return
            if rank == EXTRA_TREES:
                outputs = {
                    rank: run_step(
                        rank,
                        X_train,
                        y_train,
                        X_test,
                        seed=resample,
                        trees=EXTRA_TREES_COUNT,
                    )
                }
            elif rank is not None:
                export = None
                if rank == CHECKPOINT and resample == 0 and export_transforms:
                    # Save the split-0 features once, from the RotF arm.
                    export = {
                        "directory": str(results / "Transforms"),
                        "dataset": dataset,
                        "y_train": encoder.classes_[y_train],
                        "y_test": encoder.classes_[y_test],
                    }
                extra = {} if export is None else {"export": export}
                if train:
                    extra["train_estimate"] = True
                if rank in CHECKPOINT_THREE_ARMS and not c3_only:
                    # Output name -> heads.py head fitted on the same features.
                    extra_names = (
                        {CHECKPOINT_THREE_TREES: CHECKPOINT_THREE_TREES_HEAD}
                        if c3_trees
                        else {
                            rank + suffix: head
                            for suffix, head in CHECKPOINT_THREE_EXTRA.items()
                        }
                    )
                    probs, stats = run_step(
                        rank,
                        X_train,
                        y_train,
                        X_test,
                        seed=resample,
                        extra_heads=tuple(extra_names.values()),
                        **extra,
                    )
                    extras = stats.pop("extra_heads")
                    outputs = {
                        rank: (probs, stats),
                        **{name: extras[head] for name, head in extra_names.items()},
                    }
                    if c3_trees:
                        # STC-C3 is on disk from C3-STRIDE-0.1 and its fills,
                        # and the transform reproduces exactly: compare the
                        # dictionary digests rather than write it again. Keep
                        # its head times for a same-machine cost comparison.
                        outputs[CHECKPOINT_THREE_TREES][1].update(
                            c3_head_fit_s=stats["head_fit_s"],
                            c3_head_predict_s=stats["head_predict_s"],
                        )
                        del outputs[rank]
                elif simple_heads:
                    probs, stats = run_step(
                        rank,
                        X_train,
                        y_train,
                        X_test,
                        seed=resample,
                        extra_heads=SIMPLE_HEAD_ARMS,
                        **extra,
                    )
                    outputs = {rank: (probs, stats), **stats.pop("extra_heads")}
                else:
                    outputs = {
                        name: run_step(
                            name, X_train, y_train, X_test, seed=resample, **extra
                        )
                        for name in order
                    }
            elif stc_mixed:
                with tempfile.TemporaryDirectory() as cache:
                    outputs = {
                        name: run_step(name, X_train, y_train, X_test, cache_dir=cache)
                        for name in order
                    }
                    _match_overlap_counts(outputs, cache, y_train)
                # The earlier STC steps failed on the four datasets with NaNs.
                # Recover their missing controls on the identical filled arrays.
                if metadata["imputed_train"] or metadata["imputed_test"]:
                    variants = (*variants, *STEP_ARMS[:2])
                    order.extend(STEP_ARMS[:2])
                    for name in STEP_ARMS[:2]:
                        outputs[name] = run_step(name, X_train, y_train, X_test)
            else:
                outputs = {
                    name: run_step(name, X_train, y_train, X_test) for name in order
                }
                if stc_calib:
                    check_calib_pairing({name: outputs[name][1] for name in variants})
                if stc_pool:
                    check_pool_pairing({name: outputs[name][1] for name in variants})
                if stc_adaptive:
                    check_adaptive_pairing(
                        {name: outputs[name][1] for name in variants}
                    )
                if stc_occurrence:
                    baseline, count, ppv = (outputs[name][1] for name in variants)
                    if (
                        len({m["dictionary_sha256"] for m in (baseline, count, ppv)})
                        != 1
                        or count["thresholds_sha256"] != ppv["thresholds_sha256"]
                    ):
                        raise ValueError(
                            "Unpaired occurrence dictionaries or thresholds"
                        )
        elif confirm_dilation or multiverse or rdst_only:
            from tsml_eval._wip.shapelet_transform.confirmation import run_isolated

            outputs = {
                name: run_isolated(name, X_train, y_train, X_test, resample)
                for name in order
            }
        elif dilation:
            from tsml_eval._wip.shapelet_transform.dilation import evaluate_dilation

            evaluate_dilation(
                order, warm, np.arange(16) % 2, warm[:4], draws=30, width=10
            )
            outputs = evaluate_dilation(order, X_train, y_train, X_test)
        elif matched_width:
            evaluate_width(order, warm, np.arange(16) % 2, warm[:4], draws=30, trees=2)
            outputs = evaluate_width(order, X_train, y_train, X_test)
        else:
            for name in order:
                start = perf_counter()
                evaluate(name, warm, np.arange(16) % 2, warm[:4], draws=30, trees=2)
                print(
                    f"{name} warm-up {perf_counter() - start:.3f}s", flush=True
                )  # noqa: T201
            outputs = {
                name: evaluate(name, X_train, y_train, X_test, seed=resample)
                for name in order
            }
        train_outputs = {
            name: stats.pop("oob_probabilities")
            for name, (_, stats) in outputs.items()
            if "oob_probabilities" in stats
        }
        if train and set(train_outputs) != set(variants):
            raise ValueError("Missing out-of-bag train estimates")
        for name, (probs, stats) in outputs.items():
            print(  # noqa: T201
                dataset,
                name,
                {
                    k: v
                    for k, v in stats.items()
                    if not k.endswith(("_histogram", "_predictions"))
                },
                "accuracy",
                np.mean(probs.argmax(1) == y_test),
                flush=True,
            )
            stats.update(metadata)

    # Publish the reference last so a failed task is never marked complete.
    # A train file goes before its test file for the same reason.
    for name in reversed(variants):
        if name in train_outputs:
            probs, stats = outputs[name]
            if train_outputs[name].shape != (len(y_train), probs.shape[1]) or not (
                np.isfinite(train_outputs[name]).all()
            ):
                raise ValueError("Train estimate has the wrong shape or is not finite")
            _write_prediction(
                results,
                name,
                dataset,
                y_train,
                train_outputs[name],
                {"train_estimate": "RotationForest-OOB", **stats},
                train=True,
            )
        _write_prediction(results, name, dataset, y_test, *outputs[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("results")
    parser.add_argument(
        "estimator",
        choices=[
            "STC",
            "RDST",
            *RANKS,
            UNIFORM_CASE,
            EXTRA_TREES,
            CLASS_FLOOR,
            RANDOM_FILL,
            CREDIT_FLOOR,
            HILBERT_FLOOR,
            *REPRESENTATION_ARMS,
            *ALPHA_ARMS,
            *CHECKPOINT_ARMS,
            CHECKPOINT_TWO,
            *CHECKPOINT_THREE_ARMS,
            *ROTF_ARMS,
        ],
    )
    parser.add_argument("dataset")
    parser.add_argument("resample", type=int, choices=range(30))
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--quality", action="store_true")
    study.add_argument("--matched-width", action="store_true")
    study.add_argument("--dilation", action="store_true")
    study.add_argument("--confirm-dilation", action="store_true")
    study.add_argument("--multiverse", action="store_true")
    study.add_argument("--stc-steps", action="store_true")
    study.add_argument("--stc-mixed", action="store_true")
    study.add_argument("--stc-occurrence", action="store_true")
    study.add_argument("--stc-adaptive", action="store_true")
    study.add_argument("--stc-pool", action="store_true")
    study.add_argument("--stc-calib", action="store_true")
    study.add_argument("--binaryf-train", action="store_true")
    # The Slurm runner passes -tr when the experiment sets train_files.
    parser.add_argument("-tr", "--train", action="store_true")
    parser.add_argument("--no-transforms", action="store_true")
    parser.add_argument("--simple-heads", action="store_true")
    parser.add_argument("--c3-only", action="store_true", help="Fit only the C3 vote")
    parser.add_argument(
        "--c3-trees", action="store_true", help="Write only STC-C3-T500 (500 trees)"
    )
    args = parser.parse_args()
    compare(
        args.data,
        args.results,
        args.dataset,
        args.resample,
        quality=args.quality,
        matched_width=args.matched_width,
        dilation=args.dilation,
        confirm_dilation=args.confirm_dilation,
        multiverse=args.multiverse,
        stc_steps=args.stc_steps,
        stc_mixed=args.stc_mixed,
        stc_occurrence=args.stc_occurrence,
        stc_adaptive=args.stc_adaptive,
        stc_pool=args.stc_pool,
        stc_calib=args.stc_calib,
        rdst_only=args.estimator == "RDST",
        rank=args.estimator if args.estimator not in ("STC", "RDST") else None,
        binaryf_train=args.binaryf_train,
        train=args.train,
        export_transforms=not args.no_transforms,
        simple_heads=args.simple_heads,
        c3_only=args.c3_only,
        c3_trees=args.c3_trees,
    )
