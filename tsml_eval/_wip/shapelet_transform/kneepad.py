"""KneE-PAD case study: which exercises were done wrongly, and which sensors show it.

``prepare`` turns the published archive into one file with fixed splits by patient.
``export`` writes the trials at their own lengths as .ts files with patient ids.
``run`` makes the fits, each in its own process on one physical core. Finished fits are
skipped. ``score`` collects the results. See ``HYDRA_KNEEPAD.md``.

Data: KneE-PAD, doi 10.5281/zenodo.12112951, CC BY 4.0.
"""

import argparse
import csv
import gzip
import io
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tsml_eval._wip.shapelet_transform.timing import (
    THREADS,
    _measured,
    measure,
    physical_cores,
)

LENGTH = 500
SHORTEST = 100
REPEATS, FOLDS = 5, 5
# Walking (classes 6 to 8) has 97 trials in all, one or two a patient: too few to use.
EXERCISES = {
    "Squat": ("correct", "weight on healthy leg", "injured leg in front"),
    "Extension": ("correct", "not full range", "limb lifted"),
}
FIRST_CLASS = {"Squat": 0, "Extension": 3}
PUBLISHED = {"Squat": (530, 279, 266), "Extension": (294, 285, 335)}
# metadata.txt of the archive. The injured leg of the other 20 patients is the right.
LEFT_INJURED = {1, 2, 3, 6, 16, 17, 18, 20, 24, 27, 30}
LEGS = ("injured", "healthy")
MUSCLES = ("rectus femoris", "hamstrings", "tibialis anterior", "gastrocnemius")
AXES = ("acc x", "acc y", "acc z", "gyro x", "gyro y", "gyro z")
CHANNELS = [f"{leg} {m} {a}" for leg in LEGS for m in MUSCLES for a in AXES]
# X points sideways, so seen in a mirror it changes sign, and so do turns about Y and Z.
MIRROR = np.array([-1.0, 1.0, 1.0, 1.0, -1.0, -1.0])
VIEWS = ("raw", "difference", "Hilbert")

ONE_CHANNEL = "STRIDER-OneChannel"
SENSORS = [f"{leg} {m}" for leg in LEGS for m in MUSCLES]
REMOVED = {f"STRIDER-no-{s.replace(' ', '-')}": s for s in (*SENSORS, *LEGS)}
GROUPS = {
    "main": ("STRIDER", "RDST", "MR-Hydra", ONE_CHANNEL),
    "sensors": tuple(REMOVED),
    "slow": ("STC", "HC2"),
}
TOP = 200


def orient(trial, left_injured):
    """The injured leg first, as if it were the right one.

    ``trial`` has 48 rows as published: sensors 1 to 4 on the right leg, then 5 to 8 on
    the left, each with three acceleration and three rotation axes.
    """
    legs = np.asarray(trial, dtype=np.float64).reshape(2, 4, 6, -1)
    if left_injured:
        # Adding zero turns -0.0 into 0.0.
        legs = legs[::-1] * MIRROR[:, None] + 0.0
    return legs.reshape(48, -1)


def align(trial, left_injured, length=LENGTH):
    """``orient``, then linear interpolation to ``length`` points."""
    rows = orient(trial, left_injured)
    old, new = np.linspace(0, 1, rows.shape[1]), np.linspace(0, 1, length)
    return np.stack([np.interp(new, old, x) for x in rows])


def read_trials(archive):
    """Yield (patient, class, trial, values) for every motion file of the archive."""
    name = re.compile(r"Subject_(\d+)/(\d)/Trial_(\d+)/imu\.npy$")
    with zipfile.ZipFile(archive) as z:
        found = [(name.search(i), i) for i in z.namelist()]
        found = [(tuple(map(int, m.groups())), i) for m, i in found if m]
        for (patient, label, trial), i in sorted(found):
            values = np.load(io.BytesIO(z.read(i)), allow_pickle=False)
            yield patient, label, trial, values


def usable(archive, dropped):
    """Yield (exercise, patient, class, trial, values); add unusable ones to a list."""
    for patient, label, trial, values in read_trials(archive):
        exercise = {0: "Squat", 1: "Extension"}.get(label // 3)
        if exercise is None:
            continue
        size = values.shape[-1]
        if (
            values.shape != (48, size)
            or size < SHORTEST
            or not np.isfinite(values).all()
        ):
            dropped.append((patient, label, trial, values.shape))
        else:
            yield exercise, patient, label % 3, trial, values


def fold_ids(y, patients, repeats=REPEATS, folds=FOLDS):
    """The test fold of each case in each repeat. A patient is never in two folds."""
    from sklearn.model_selection import StratifiedGroupKFold

    out = np.full((repeats, len(y)), -1)
    for r in range(repeats):
        split = StratifiedGroupKFold(folds, shuffle=True, random_state=r)
        for f, (_, test) in enumerate(split.split(np.zeros(len(y)), y, patients)):
            out[r, test] = f
    return out


def prepare(archive, output):
    """Write the aligned trials and the splits, and print what was found."""
    kept = {e: [] for e in EXERCISES}
    dropped, legs = [], []
    for exercise, patient, label, trial, values in usable(archive, dropped):
        size = values.shape[1]
        if (exercise, label) == ("Squat", 0):
            both = values.reshape(2, 24, -1)
            with np.errstate(invalid="ignore", divide="ignore"):
                legs.append([np.corrcoef(a, b)[0, 1] for a, b in zip(*both)])
        case = align(values, patient in LEFT_INJURED).astype(np.float32)
        flat = int((np.ptp(values, axis=1) < 1e-9).sum())
        kept[exercise].append((patient, label, trial, size, flat, case))
    data = {}
    print("left out (patient, class, trial, shape):", dropped or "none")
    for exercise, rows in kept.items():
        columns = list(zip(*rows))
        patient, y, trial, size, flat = (np.array(c) for c in columns[:5])
        folds = fold_ids(y, patient)
        data |= {
            f"{exercise}_X": np.stack(columns[5]),
            f"{exercise}_y": y,
            f"{exercise}_patient": patient,
            f"{exercise}_trial": trial,
            f"{exercise}_points": size,
            f"{exercise}_fold": folds,
        }
        counts = np.bincount(y, minlength=3)
        print(f"\n{exercise}: {len(y)} trials, {len(set(patient))} patients")
        for c, text in enumerate(EXERCISES[exercise]):
            mine = y == c
            print(
                f"  {text}: {counts[c]} trials (index says {PUBLISHED[exercise][c]}),"
                f" {len(set(patient[mine]))} patients,"
                f" median {np.median(size[mine]):.0f} points"
            )
        print(f"  trials with a flat channel: {(flat > 0).sum()}")
        for r in range(REPEATS):
            parts = [np.bincount(y[folds[r] == f], minlength=3) for f in range(FOLDS)]
            parts = [p.tolist() for p in parts]
            print(f"  repeat {r}, class counts of the test folds:", *parts)
    if legs:
        middle = np.nanmedian(legs, axis=0).reshape(4, 6)
        print("\nCorrect squats, median correlation of the right and left leg.")
        print("Expected: acc x, gyro y and gyro z negative, the others positive.")
        for muscle, row in zip(MUSCLES, middle):
            print(f"  {muscle:18s}", *(f"{a} {v:+.2f} " for a, v in zip(AXES, row)))
        wrong = (np.sign(middle) != MIRROR).sum()
        print(f"  {wrong} of 24 signs differ from that")
    np.savez_compressed(output, **data)
    print("\nwrote", output)


def write_ts(path, name, X, y):
    """Write cases of any length in the .ts format, exact to 32-bit precision."""
    lengths = {x.shape[1] for x in X}
    head = [
        "# KneE-PAD, doi 10.5281/zenodo.12112951, CC BY 4.0, changed: see the README.",
        f"@problemName {name}",
        "@timestamps false",
        "@missing false",
        "@univariate false",
        f"@dimensions {len(X[0])}",
        f"@equalLength {str(len(lengths) == 1).lower()}",
        *([f"@seriesLength {min(lengths)}"] if len(lengths) == 1 else []),
        "@classLabel true 0 1 2",
        "@data",
    ]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(head) + "\n")
        for x, label in zip(X, y):
            text = x.astype(np.float32).astype(str)
            f.write(":".join(map(",".join, text)) + f":{label}\n")


README = """# {name}

{exercise} exercises of patients with a knee injury, from KneE-PAD (Scientific Data
2025, 12:610; doi 10.5281/zenodo.12112951; CC BY 4.0). Classes: {classes}.

- 48 channels at 148.148 Hz: {channels}
  In that order for each of: {sensors}.
- **Unequal length**, as recorded: not filtered, scaled or resampled. 32-bit values.
- Changed from the source: the injured leg comes first. For patients whose left leg is
  injured the legs are swapped, and acceleration x and rotation y and z are negated, so
  every case reads as a right leg injury. cases_train.tsv and cases_test.tsv give the
  injured leg and the source file of each case. Walking is not included.
- TRAIN and TEST share no patient. {name}_id_TRAIN.txt and {name}_id_TEST.txt hold the
  patient of each case, in the order of the .ts files. Read them as strings.
- **Resample by patient**: subject_resample (-sr) for random splits, or cv_folds, in the
  Slurm runner. An ordinary resample ignores the ids: every patient is on both sides.

Made by `kneepad.py export` (tsml-eval, tsml_eval/_wip/shapelet_transform).
"""


def export(archive, output):
    """Write each problem as a folder of .ts, patient id and description files."""
    cases, dropped = {e: [] for e in EXERCISES}, []
    for exercise, patient, label, trial, values in usable(archive, dropped):
        x = orient(values, patient in LEFT_INJURED)
        cases[exercise].append((patient, label, trial, x))
    print("left out (patient, class, trial, shape):", dropped or "none")
    for exercise, rows in cases.items():
        name = f"KneePAD{exercise}"
        folder = Path(output) / name
        folder.mkdir(parents=True, exist_ok=True)
        patient, y = (np.array([r[k] for r in rows]) for k in (0, 1))
        # A third of the patients for testing.
        test = fold_ids(y, patient, repeats=1, folds=3)[0] == 0
        for split, mine in (("TRAIN", ~test), ("TEST", test)):
            part = [rows[i] for i in np.flatnonzero(mine)]
            write_ts(
                folder / f"{name}_{split}.ts",
                name,
                [r[3] for r in part],
                [r[1] for r in part],
            )
            ids = "".join(f"{r[0]:02d}\n" for r in part)
            path = folder / f"{name}_id_{split}.txt"
            path.write_text(ids, encoding="utf-8", newline="\n")
            path = folder / f"cases_{split.lower()}.tsv"
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f, delimiter="\t", lineterminator="\n")
                names = ("participant_id", "class", "class_name", "injured_leg")
                writer.writerow((*names, "points", "source"))
                for p, label, trial, x in part:
                    leg = "left" if p in LEFT_INJURED else "right"
                    source = FIRST_CLASS[exercise] + label
                    source = f"dataset/Subject_{p}/{source}/Trial_{trial}/imu.npy"
                    text = EXERCISES[exercise][label]
                    writer.writerow((f"{p:02d}", label, text, leg, x.shape[1], source))
            counts = np.bincount(y[mine], minlength=3)
            print(name, split, len(part), "cases, classes", *counts, end=", ")
            print("patients", *sorted(set(patient[mine])), flush=True)
        text = README.format(
            name=name,
            exercise=exercise,
            classes=", ".join(f"{c} {t}" for c, t in enumerate(EXERCISES[exercise])),
            channels="acceleration x, y, z (g), then rotation x, y, z (degrees/s).",
            sensors=", ".join(SENSORS),
        )
        path = folder / f"README_{name}.md"
        path.write_text(text, encoding="utf-8", newline="\n")


def load(data, exercise):
    """The arrays of one exercise, by short name."""
    with np.load(data, allow_pickle=False) as z:
        names = ("X", "y", "patient", "trial", "points", "fold")
        return {n: z[f"{exercise}_{n}"] for n in names}


def keep_channels(method):
    """The channels a method is given: all, or all but those of a sensor or leg."""
    gone = REMOVED.get(method)
    return [i for i, c in enumerate(CHANNELS) if gone is None or not c.startswith(gone)]


def one_channel():
    """While active, STRIDER's shapelets have one channel. Nothing else changes."""
    from tsml_eval._wip.shapelet_transform import _strider_classifier as strider

    whole = strider.ClassFloorTransform
    changes = {
        "shapelet_channels": 1,
        "proba_multichannel": 0.0,
        "channel_count": "fixed",
    }
    return patch.object(
        strider, "ClassFloorTransform", lambda **k: whole(**{**k, **changes})
    )


def shapelet_rows(transform, y, patient, trial):
    """One row for each kept shapelet, best Binary F first."""
    d = len(CHANNELS)
    order = np.argsort([-s[0] for s in transform.shapelets], kind="stable")
    rows = []
    for rank, i in enumerate(order):
        score, length, start, _, case, label = transform.shapelets[i][:6]
        channels = transform.shapelet_channels_[i]
        rows.append(
            {
                "rank": rank,
                "binary_f": float(score),
                "class": int(transform.classes_[label]),
                "view": VIEWS[channels[0] // d],
                "channels": ";".join(CHANNELS[c % d] for c in channels),
                "legs": len({(c % d) // 24 for c in channels}),
                "points": int(length),
                "gap": int(transform.dilations_[i]),
                "start": int(start),
                "normalised": bool(transform.normalise_[i]),
                "patient": int(patient[case]),
                "trial": int(trial[case]),
                "index": int(i),
            }
        )
    return rows


def best_matches(transform, index, X):
    """Where a shapelet matches each case best, and that response (its MAX feature)."""
    from tsml_eval._wip.shapelet_transform._class_floor import add_representations
    from tsml_eval._wip.shapelet_transform.pooling import _set_responses

    X = add_representations(np.asarray(X, dtype=np.float64), diff=True, hilbert=True)
    channels = np.asarray(transform.shapelet_channels_[index], dtype=np.int64)
    values = np.asarray(transform.shapelets[index][7], dtype=np.float64)
    gap, norm = int(transform.dilations_[index]), bool(transform.normalise_[index])
    size, out = X.shape[2], np.empty(X.shape[2])
    starts, best = [], []
    for case in X:
        n = _set_responses(
            case.ravel(), 0, size, channels, values, gap, norm, False, out
        )
        starts.append(int(out[:n].argmax()))
        best.append(out[:n].max())
    return np.array(starts), np.array(best), X[:, channels].astype(np.float32)


def save_examples(path, transform, rows, X, y, patient, trial, per_class=5):
    """The best shapelets of each class with their matches in unseen patients."""
    out = {"y": y, "patient": patient, "trial": trial}
    chosen = []
    for c in np.unique(y):
        chosen += [r for r in rows if r["class"] == c][:per_class]
    for k, row in enumerate(chosen):
        start, best, series = best_matches(transform, row["index"], X)
        out |= {f"{k}_start": start, f"{k}_response": best, f"{k}_series": series}
        out[f"{k}_values"] = np.asarray(transform.shapelets[row["index"]][7])
    np.savez_compressed(path, shapelets=json.dumps(chosen), **out)


def fit_folder(results, exercise, method, repeat, fold):
    """Where the files of one fit are kept."""
    return Path(results) / exercise / method / f"repeat{repeat}_fold{fold}"


def one(data, results, exercise, method, repeat, fold, measured=_measured):
    """Make one fit and write its files. ``result.json`` is written last."""
    d = load(data, exercise)
    test = d["fold"][repeat] == fold
    X = d["X"][:, keep_channels(method)].astype(np.float64)
    fitted = []

    def keep(call):
        out = measured(call)
        fitted.append(out[0])
        return out

    name = "STRIDER" if method in REMOVED or method == ONE_CHANNEL else method
    with one_channel() if method == ONE_CHANNEL else nullcontext():
        probs, info = measure(name, X[~test], d["y"][~test], X[test], keep)
    y = d["y"][test]
    folder = fit_folder(results, exercise, method, repeat, fold)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "test.npz", probs=probs, case=np.flatnonzero(test))
    if method == "STRIDER":
        transform = fitted[0].transform_
        train = {k: d[k][~test] for k in ("y", "patient", "trial")}
        rows = shapelet_rows(transform, **train)
        with open(folder / "shapelets.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, rows[0])
            writer.writeheader()
            writer.writerows(rows)
        if repeat == 0 and fold == 0:
            held = {k: d[k][test] for k in ("y", "patient", "trial")}
            save_examples(folder / "examples.npz", transform, rows, X[test], **held)
    row = {
        "exercise": exercise,
        "method": method,
        "repeat": repeat,
        "fold": fold,
        "accuracy": float((probs.argmax(axis=1) == y).mean()),
        **info,
        "train_cases": int((~test).sum()),
        "test_cases": int(test.sum()),
        "channels": X.shape[1],
    }
    part = folder / "result.part"
    part.write_text(json.dumps(row), encoding="utf-8")
    part.replace(folder / "result.json")
    return row


def _split(task, cores):
    data, results, exercise, methods, repeat, fold = task
    core, failed = cores.get(), 0
    try:
        for k in range(len(methods)):
            method = methods[(5 * repeat + fold + k) % len(methods)]
            folder = fit_folder(results, exercise, method, repeat, fold)
            if (folder / "result.json").exists():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            fit = [exercise, method, str(repeat), str(fold)]
            command = [shutil.which("taskset"), "-c", str(core), sys.executable, "-m"]
            command += ["tsml_eval._wip.shapelet_transform.kneepad", "one"]
            command += [str(data), str(results), "--fit", *fit]
            env = {**os.environ, **{f"{t}_NUM_THREADS": "1" for t in THREADS}}
            env["CUDA_VISIBLE_DEVICES"] = ""
            with open(folder / "log.txt", "w", encoding="utf-8") as out:
                code = subprocess.run(command, stdout=out, stderr=out, env=env)
            ok = code.returncode == 0 and (folder / "result.json").exists()
            failed += not ok
            word = "done" if ok else f"FAILED ({folder / 'log.txt'})"
            print(word, *fit, flush=True)
    finally:
        cores.put(core)
    return failed


def run(data, results, methods, jobs=8, first=False):
    """Make the missing fits: all 25 splits of both exercises, or only the first."""
    splits = [(r, f) for r in range(REPEATS) for f in range(FOLDS)]
    tasks = [
        (data, results, e, methods, r, f)
        for r, f in (splits[:1] if first else splits)
        for e in EXERCISES
    ]
    names = physical_cores()[-jobs:]
    cores = queue.Queue()
    for core in names:
        cores.put(core)
    print(len(tasks), "splits,", len(methods), "methods, cores", *names, flush=True)
    with ThreadPoolExecutor(len(names)) as pool:
        failed = sum(pool.map(lambda t: _split(t, cores), tasks))
    print("finished,", failed, "failed", flush=True)
    return failed


def majority(d, repeat):
    """Class proportions of the training trials, for every case."""
    probs = np.empty((len(d["y"]), 3))
    for f in range(FOLDS):
        test = d["fold"][repeat] == f
        probs[test] = np.bincount(d["y"][~test], minlength=3) / (~test).sum()
    return probs


def summarise(y, patient, probs):
    """Balanced accuracy a patient, over all trials, and log loss, for one repeat.

    A patient's balanced accuracy is the mean over the classes they have.
    """
    right = probs.argmax(axis=1) == y
    people = [
        np.mean([right[(patient == p) & (y == c)].mean() for c in set(y[patient == p])])
        for p in np.unique(patient)
    ]
    pooled = np.mean([right[y == c].mean() for c in np.unique(y)])
    p = np.clip(probs[np.arange(len(y)), y], 1e-15, 1)
    return float(np.mean(people)), float(pooled), float(-np.log(p).mean())


def score(data, results, output):
    """Write fits.csv, predictions.csv.gz and shapelets.csv, and print a summary."""
    results, output = Path(results), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fits, predictions, shapelets, missing = [], [], [], 0
    print("Means over finished repeats. Do not compare methods with missing fits.")
    for exercise in EXERCISES:
        d = load(data, exercise)
        base = [summarise(d["y"], d["patient"], majority(d, r)) for r in range(REPEATS)]
        print(f"\n{exercise:43s} bal/patient  balanced  log loss  fit s  fits")
        print(f"  {'Majority':41s}", *(f"{v:9.3f}" for v in np.mean(base, axis=0)))
        for method in (m for g in GROUPS.values() for m in g):
            seconds, scores = [], []
            for r in range(REPEATS):
                probs = np.full((len(d["y"]), 3), np.nan)
                for f in range(FOLDS):
                    folder = fit_folder(results, exercise, method, r, f)
                    if not (folder / "result.json").exists():
                        missing += 1
                        continue
                    text = (folder / "result.json").read_text(encoding="utf-8")
                    fits.append(json.loads(text))
                    seconds.append(fits[-1]["fit_s"])
                    with np.load(folder / "test.npz", allow_pickle=False) as z:
                        case, p = z["case"], z["probs"]
                    probs[case] = p
                    for i, q in zip(case, p):
                        info = (d["patient"][i], d["trial"][i], d["y"][i])
                        predictions.append(
                            (exercise, method, r, f, *info, *(f"{v:.6g}" for v in q))
                        )
                    if method == "STRIDER":
                        path = folder / "shapelets.csv"
                        with open(path, newline="", encoding="utf-8") as g:
                            top = [x for _, x in zip(range(TOP), csv.DictReader(g))]
                        key = {"exercise": exercise, "repeat": r, "fold": f}
                        shapelets += [{**key, **x} for x in top]
                if np.isfinite(probs).all():
                    scores.append(summarise(d["y"], d["patient"], probs))
            if scores:
                means = (f"{v:9.3f}" for v in np.mean(scores, axis=0))
                took = f"{np.mean(seconds):6.0f}"
                print(f"  {method:41s}", *means, took, len(seconds))
    for name, rows in (("fits.csv", fits), ("shapelets.csv", shapelets)):
        if rows:
            with open(output / name, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, rows[0])
                writer.writeheader()
                writer.writerows(rows)
    names = ("exercise", "method", "repeat", "fold", "patient", "trial", "class")
    path = output / "predictions.csv.gz"
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow((*names, "p0", "p1", "p2"))
        writer.writerows(predictions)
    print(f"\n{len(fits)} fits scored, {missing} missing; files in {output}")
    return fits


def main():
    """Prepare the data, run the fits or score them."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["prepare", "export", "run", "score", "one"])
    parser.add_argument("source", help="dataset.zip, or the prepared file")
    parser.add_argument("target", help="the file to write, else the results folder")
    parser.add_argument("--group", choices=list(GROUPS), default="main")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--first", action="store_true", help="one split only, as a try")
    parser.add_argument("--output", default="hydra/kneepad", help="folder for score")
    parser.add_argument("--fit", nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    source, target = Path(args.source).resolve(), Path(args.target).resolve()
    if args.step == "prepare":
        prepare(source, target)
    elif args.step == "export":
        export(source, target)
    elif args.step == "score":
        score(source, target, args.output)
    elif args.step == "one":
        exercise, method, repeat, fold = args.fit
        one(source, target, exercise, method, int(repeat), int(fold))
    else:
        methods = GROUPS[args.group]
        sys.exit(bool(run(source, target, methods, args.jobs, args.first)))


if __name__ == "__main__":
    main()
