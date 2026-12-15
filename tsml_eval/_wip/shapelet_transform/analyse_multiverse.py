"""Match completed Multiverse jobs to STC and RDST supplied split archives."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tsml_eval._wip.shapelet_transform._quality_study import CONFIRM_ARMS
from tsml_eval._wip.shapelet_transform.analyse import read_triplet
from tsml_eval.evaluation.storage.classifier_results import load_classifier_results


def paired_results(root, archive, datasets):
    """Require all four new predictions and identical test labels in all six files."""
    rows = []
    for dataset in datasets:
        path = Path("Predictions") / dataset / "testResample0.csv"
        if not all((root / name / path).is_file() for name in CONFIRM_ARMS):
            continue
        labels = None
        reference = {}
        for name in ("STC", "RDST"):
            ref = load_classifier_results(archive / name / path, calculate_stats=False)
            if (ref.dataset_name, ref.split, ref.resample_id) != (dataset, "TEST", 0):
                raise ValueError(
                    f"Wrong archived dataset or split for {name} on {dataset}"
                )
            if labels is not None and not np.array_equal(labels, ref.class_labels):
                raise ValueError(f"Unpaired archive labels on {dataset}")
            labels = ref.class_labels
            reference[f"archive_{name}"] = np.mean(ref.predictions == labels)
        records = read_triplet(root, dataset, CONFIRM_ARMS, expected_labels=labels)
        if len({r["padded_test_cases"] for r in records}) != 1:
            raise ValueError(f"Inconsistent test preparation on {dataset}")
        for r in records:
            rows.append({**r, **reference, "peak_mib": r["peak_rss_bytes"] / 2**20})
    return pd.DataFrame(rows)


def main():
    """Report dataset-weighted means on the available paired panel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Copied Multiverse-r0 directory")
    parser.add_argument(
        "archive", type=Path, help="D:/Results/Multiverse/ShapeletBased"
    )
    args = parser.parse_args()
    datasets = Path(__file__).with_name("multiverse_core48.txt").read_text().split()
    data = paired_results(args.results / "ShapeletBased", args.archive, datasets)
    if data.empty:
        raise SystemExit("No complete Multiverse comparisons yet")
    data.to_csv(args.results / "multiverse-metrics.csv", index=False)
    score = data.pivot(index="dataset", columns="classifier", values="accuracy")
    score = score.join(data.groupby("dataset")[["archive_STC", "archive_RDST"]].first())
    score.to_csv(args.results / "multiverse-accuracy.csv")
    print(f"Paired {len(score)}/{len(datasets)}")  # noqa: T201
    print(score.mean().mul(100).round(3).to_string())  # noqa: T201


if __name__ == "__main__":
    main()
