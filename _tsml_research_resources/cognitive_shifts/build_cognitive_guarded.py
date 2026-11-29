"""Latency-guarded shift variants with fixed-position controls, and the phase surrogates,
for event-locked Cognitive EEG problems (Cognitive case study, revised 29 Nov 2026).

The first design (build_cognitive_shifts.py) cut the middle half of each epoch and shifted
it by up to +-25%, which can move the evoked response out of the window, so lost signal and
misalignment were confounded. Here every window is the epoch minus 0.2 s and is shifted by
at most +-0.1 s, so it never leaves the epoch, and:

- ShiftG: per-trial random offset, uniform on +-0.1 s around the centre (train and test).
- Fix0, FixM50, FixM100, FixP50, FixP100: the same window at a fixed offset of 0, -50,
  -100, +50 and +100 ms from the centre, the same for every trial. Their mean accuracy is
  what the signal inside the windows alone gives; ShiftG minus that mean is the cost of
  misalignment (position-matched control).
- Surr, SurrIndep: phase-randomised surrogates of the whole epoch (shared or independent
  phases across channels), drawn from the same random stream as build_cognitive_shifts.py,
  so they reproduce its Surr and SurrIndep exactly (up to --digits).

Guard: with epochs from -0.2 to 0.8 s (ERP CORE: WordRelatedness, N400, and FaceStimuli,
N170), every ShiftG and Fix window covers 0 to 0.6 s after the stimulus. For epochs that
start at the stimulus (SemanticTargets 0 to 1.0 s, StylisedFaceEmotion 0 to 0.9 s) every
window covers 0.2 s to (end - 0.2 s).

Usage: python build_cognitive_guarded.py SRC_DIR NAME OUT_ROOT --sfreq F [--seed 0]
                                         [--digits 4] [--shift 0.1]
"""

import argparse
import csv
import json
import time
import zlib
from pathlib import Path

import numpy as np

FIXED = {"FixM100": -2, "FixM50": -1, "Fix0": 0, "FixP50": 1, "FixP100": 2}  # quarters of 2*shift


def read_ts(path):
    with open(path) as f:
        header = []
        for line in f:
            header.append(line)
            if line.lower().startswith("@data"):
                break
        yield header, None
        for line in f:
            line = line.strip()
            if line:
                parts = line.split(":")
                yield np.array([np.array(p.split(","), dtype=float) for p in parts[:-1]]), parts[-1]


def surrogate(x, rng, shared):
    n = x.shape[1]
    f = np.fft.rfft(x, axis=1)
    phases = rng.uniform(0, 2 * np.pi, size=(1 if shared else x.shape[0], f.shape[1]))
    phases[:, 0] = 0.0
    if n % 2 == 0:
        phases[:, -1] = 0.0
    return np.fft.irfft(f * np.exp(1j * phases), n=n, axis=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("name")
    p.add_argument("out_root", type=Path)
    p.add_argument("--sfreq", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--digits", type=int, default=4)
    p.add_argument("--shift", type=float, default=0.1, help="maximum shift in seconds")
    a = p.parse_args()
    t0 = time.time()
    spec = f"{{:.{a.digits}g}}".format
    s = int(round(a.shift * a.sfreq))  # max shift in samples
    variants = ["ShiftG", *FIXED, "Surr", "SurrIndep"]
    summary = {"source": a.name, "seed": a.seed, "digits": a.digits, "sfreq": a.sfreq,
               "max_shift_samples": s, "fixed_offsets_ms": {k: v * 50 for k, v in FIXED.items()}}
    for split in ("train", "test"):
        gen = read_ts(a.src / f"{a.name}_{split.upper()}.ts")
        header, _ = next(gen)
        T = int(next(l for l in header if l.lower().startswith("@serieslength")).split()[1])
        L = T - 2 * s
        half, small = T // 2, T // 20
        # the stream of build_cognitive_shifts.py (Shift50S, Shift50L, Surr, SurrIndep draws)
        rng = np.random.default_rng([a.seed, zlib.crc32(a.name.encode()), split == "test"])
        # a separate stream for ShiftG, so the old stream is consumed exactly as before
        rng_g = np.random.default_rng([a.seed, zlib.crc32(a.name.encode()), split == "test", 1])
        outs, cases = {}, {}
        for v in variants:
            name = f"{a.name}-{v}"
            d = a.out_root / name
            d.mkdir(parents=True, exist_ok=True)
            outs[v] = open(d / f"{name}_{split.upper()}.ts.part", "w")
            cases[v] = []
            for line in header:
                low = line.lower()
                if low.startswith("@problemname"):
                    line = f"@problemName {name}\n"
                elif low.startswith("@serieslength"):
                    line = f"@seriesLength {T if v.startswith('Surr') else L}\n"
                elif line.startswith("#"):
                    line = line.rstrip("\n") + f" Cognitive guarded-shift variant {v}.\n"
                outs[v].write(line)
        n = 0
        for x, label in gen:
            # keep the old stream in step: its two shift draws come before its surrogate draws
            rng.integers(-small, small + 1)
            rng.integers(0, T - half + 1)
            offsets = {"ShiftG": int(rng_g.integers(0, 2 * s + 1))}
            offsets.update({v: s + k * s // 2 for v, k in FIXED.items()})
            for v, o in offsets.items():
                seg = x[:, o:o + L]
                outs[v].write(":".join(",".join(map(spec, ch.tolist())) for ch in seg) + f":{label}\n")
                cases[v].append({"case": n, "label": label, "offset": o, "length": L})
            for v, shared in (("Surr", True), ("SurrIndep", False)):
                sur = surrogate(x, rng, shared)
                outs[v].write(":".join(",".join(map(spec, ch.tolist())) for ch in sur) + f":{label}\n")
                cases[v].append({"case": n, "label": label, "offset": 0, "length": T})
            n += 1
        for v in variants:
            outs[v].close()
            name = f"{a.name}-{v}"
            d = a.out_root / name
            (d / f"{name}_{split.upper()}.ts.part").rename(d / f"{name}_{split.upper()}.ts")
            with open(d / f"cases_{split}.tsv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(cases[v][0]), delimiter="\t")
                w.writeheader()
                w.writerows(cases[v])
            ids = a.src / f"{a.name}_id_{split.upper()}.txt"
            if ids.exists():
                (d / f"{name}_id_{split.upper()}.txt").write_text(ids.read_text())
        summary[split] = {"cases": n, "series_length": T, "window_length": L}
        print(f"{a.name} {split}: {n} cases, T={T}, window {L}, shift +-{s}; {time.time() - t0:.0f} s",
              flush=True)
    for v in variants:
        (a.out_root / f"{a.name}-{v}" / "build_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
