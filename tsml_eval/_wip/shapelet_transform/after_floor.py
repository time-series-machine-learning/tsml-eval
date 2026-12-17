"""Validate both split-zero ranked collections before releasing random fill."""

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = Path.home() / "Results" / "STC"
FLOOR_REV = "a5a5d71d04e2350110a8a293f6f84307aac8ec05"


def read_result(path, dataset, name):
    """Check the stored accuracy against the complete prediction rows."""
    with path.open() as f:
        if next(f).split(",")[:4] != [dataset, name, "TEST", "0"]:
            raise ValueError(f"Wrong result header in {path}")
        meta = json.loads(next(f))
        acc = float(next(f).split(",")[0])
        pairs = [tuple(map(float, line.split(",")[:2])) for line in f if line.strip()]
    if not pairs or not math.isclose(acc, sum(x == y for x, y in pairs) / len(pairs)):
        raise ValueError(f"Incorrect accuracy in {path}")
    return meta, acc, [x for x, _ in pairs]


def check_pair(root, collection, dataset):
    """Return None only while the ranked prediction file is absent."""
    folder = Path("Predictions") / dataset / "testResample0.csv"
    ranked = "STC-BinaryF-Min100"
    base = "STC-Rank-BinaryF"
    path = root / f"Floor100-{collection}-r0" / "ShapeletBased" / ranked / folder
    if not path.is_file():
        return None
    baseline = root / f"BinaryF-{collection}-r0-29" / "ShapeletBased" / base / folder
    b, ref, labels = read_result(baseline, dataset, base)
    m, acc, observed = read_result(path, dataset, ranked)
    common = ("proposal_sha256", "classes", "seed", "trees", "draws", "aeon")
    counts = m["retained_per_class"]
    if (
        labels != observed
        or m["tsml_eval"] != FLOOR_REV
        or any(m[k] != b[k] for k in common)
        or m["original_dictionary_sha256"] != b["dictionary_sha256"]
        or m["original_thresholds_sha256"] != b["thresholds_sha256"]
        or sum(m["original_counts"]) != b["templates"]
        or m["min_per_class"] != 100
        or len(counts) != len(m["classes"])
        or sum(counts) != m["templates"]
        or m["shortfall_per_class"] != [max(0, 100 - k) for k in counts]
    ):
        raise ValueError(f"Unpaired ranked result for {collection}/{dataset}")
    return dict(
        collection=collection,
        dataset=dataset,
        classes=len(counts),
        base_pct=100 * ref,
        ranked_pct=100 * acc,
        delta_pp=100 * (acc - ref),
        original=b["templates"],
        retained=sum(counts),
        extra_draws=m["total_draws"] - m["draws"],
        shortfall=sum(m["shortfall_per_class"]),
        fit_s=m["fit_s"],
        predict_s=m["predict_s"],
        peak_rss=m["peak_rss_bytes"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", metavar="PINNED_COMMIT")
    args = parser.parse_args()
    rows = []
    missing = []
    for code, collection in (("mv", "Multiverse"), ("ucr", "UCR")):
        for dataset in (HERE / f"floor_{code}.txt").read_text().splitlines():
            row = check_pair(RESULTS, collection, dataset)
            if row is None:
                missing.append(dataset)
            else:
                rows.append(row)
    print(f"Verified {len(rows)} ranked results, {len(missing)} missing", flush=True)  # noqa: T201
    if missing:
        print("Waiting for", ", ".join(missing))  # noqa: T201
        return 75
    if len(rows) != 61:
        raise ValueError("Unexpected ranked dataset count")
    if not args.launch:
        return 0
    if (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
        ).strip()
        != args.launch
    ):
        raise ValueError("Unexpected random-fill revision")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "."], cwd=HERE, check=True)
    with (RESULTS / "Floor100-r0-paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for code in ("mv", "ucr"):
        if (Path.home() / f"tsml-slurm/stc-fill-{code}-r0/STOP").exists():
            raise RuntimeError("Random fill has been stopped")
        subprocess.run(
            [sys.executable, "hali.py", "start", f"hali_fill_{code}.toml"],
            cwd=HERE,
            check=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
