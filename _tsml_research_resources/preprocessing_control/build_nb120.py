"""Build the preprocessing-control copy of one EEG problem (Section 5, filtering).

The deep learners' input, written out so any classifier can be run on it: NeuralBench's
preprocessing as applied by NeuralBenchDeepClassifier (aeon-neuro NeuralBenchPreprocessor with its
defaults): remove each channel's mean in each case, zero-phase IIR notches at 50 and 60 Hz and
harmonics below the Nyquist frequency, resample to 120 Hz, scale each channel by the median and
interquartile range of the TRAINING cases (applied unchanged to the test cases), clamp to +-20.
Fitted on TRAIN, applied to TEST. Labels, case order, subject IDs and case tables are copied.

Usage: python build_nb120.py SRC_ROOT DST_ROOT PROBLEM SFREQ [--digits 6]
"""

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
from aeon.datasets import load_from_ts_file

from aeon_neuro.classification.experimental._neuralbench import NeuralBenchPreprocessor


def write_ts(path, X, y, name, digits):
    labels = sorted(set(y), key=str)
    spec = f"{{:.{digits}g}}".format
    with open(path, "w") as f:
        f.write(f"# {name}: NeuralBench preprocessing (demean, 50/60 Hz notches, 120 Hz, "
                "train robust scaling, clamp 20), for the Section 5 preprocessing control\n")
        f.write(f"@problemName {name}\n@timeStamps false\n@missing false\n@univariate "
                f"{'true' if X.shape[1] == 1 else 'false'}\n@dimensions {X.shape[1]}\n"
                f"@equalLength true\n@seriesLength {X.shape[2]}\n"
                f"@classLabel true {' '.join(map(str, labels))}\n@data\n")
        for case, label in zip(X, y):
            f.write(":".join(",".join(map(spec, ch.tolist())) for ch in case) + f":{label}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("problem")
    p.add_argument("sfreq", type=float)
    p.add_argument("--digits", type=int, default=6)
    a = p.parse_args()
    t0 = time.time()
    src, out = a.src / a.problem, a.dst / a.problem
    out.mkdir(parents=True, exist_ok=True)
    Xtr, ytr = load_from_ts_file(str(src / f"{a.problem}_TRAIN.ts"))
    Xte, yte = load_from_ts_file(str(src / f"{a.problem}_TEST.ts"))
    pre = NeuralBenchPreprocessor(sfreq=a.sfreq)
    Ztr = pre.fit_transform(np.asarray(Xtr, dtype=np.float64))
    Zte = pre.transform(np.asarray(Xte, dtype=np.float64))
    for split, Z, y in (("TRAIN", Ztr, ytr), ("TEST", Zte, yte)):
        tmp = out / f"{a.problem}_{split}.ts.part"
        write_ts(tmp, Z, y, a.problem, a.digits)
        tmp.rename(out / f"{a.problem}_{split}.ts")
    for f in src.iterdir():
        if f.name.endswith(("_id_TRAIN.txt", "_id_TEST.txt")) or f.name in ("cases_train.tsv", "cases_test.tsv"):
            shutil.copy(f, out / f.name)
    print(f"{a.problem}: {Xtr.shape} -> {Ztr.shape}, test {Xte.shape} -> {Zte.shape}, "
          f"sfreq {a.sfreq} -> {pre.output_sfreq}; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
