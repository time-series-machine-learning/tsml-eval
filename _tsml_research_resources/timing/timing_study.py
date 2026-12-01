"""Single-core timing of one classifier on simulated EEG (EEG bake-off timing study).

Every classifier, including the deep learners and foundation models, runs on one CPU core: pin
the process with taskset; all thread pools are set to one thread here, before numpy, numba or
torch are imported. The data are simulated so that cost can be measured as a function of the
number of channels, the series length and the number of training cases, one factor at a time.

Simulated problem: two classes; every channel is 1/f (pink) noise of about 10 uV; class 1 has
30% more 10 Hz (alpha) power on the first quarter of the channels and a small time-locked
deflection 300 ms after the start of the trial. Subjects: training cases are split into
subjects of 20 cases (train_groups for the deep learners and foundation models). Channel names
are standard 10-10 electrodes, so the spatial foundation models can run.

Measures (main-run settings of each classifier, device cpu): fit time on the training set
(first fit, so it includes any just-in-time compilation); batch predict time per case on the
test set; single-trial latency, predict_proba on one case at a time for up to --trials cases
after one warm-up call (reported separately), median and 95th percentile; peak resident memory.
Appends one JSON line to --out.

Usage: python timing_study.py CLASSIFIER --channels 32 --seconds 4 --n-train 200 --out t.jsonl
       python timing_study.py CLASSIFIER --problem DATA_DIR/NAME --out t.jsonl   (a real problem)
       [--sfreq 250] [--n-test 200] [--trials 200] [--weights ~/hf_models] [--repeat 0]
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "TF_NUM_INTEROP_THREADS", "TF_NUM_INTRAOP_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import resource  # noqa: E402
import socket  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("classifier")
p.add_argument("--channels", type=int, default=32)
p.add_argument("--seconds", type=float, default=4.0)
p.add_argument("--n-train", type=int, default=200)
p.add_argument("--n-test", type=int, default=200)
p.add_argument("--sfreq", type=float, default=250.0)
p.add_argument("--trials", type=int, default=200)
p.add_argument("--weights", default=os.path.expanduser("~/hf_models"))
p.add_argument("--repeat", type=int, default=0)
p.add_argument("--out", required=True)
p.add_argument("--problem", default=None, help="real problem directory DATA_DIR/NAME instead of simulated data")
p.add_argument("--info", default=os.path.expanduser("~/Code/tsml-eval/_tsml_research_resources/dataset_lists"))
a = p.parse_args()

import torch  # noqa: E402

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from tsml_eval.experiments import get_classifier_by_name  # noqa: E402

# 64 standard 10-10 electrodes, ordered so that any prefix spreads over the scalp
NAMES = ["Fz", "Cz", "Pz", "Oz", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8",
         "P7", "P8", "Fp1", "Fp2", "FC1", "FC2", "CP1", "CP2", "FC5", "FC6", "CP5", "CP6", "AF3", "AF4", "PO3", "PO4",
         "F1", "F2", "C1", "C2", "P1", "P2", "FCz", "CPz", "POz", "AFz", "F5", "F6", "C5", "C6", "P5", "P6",
         "FT7", "FT8", "TP7", "TP8", "PO7", "PO8", "AF7", "AF8", "FC3", "FC4", "CP3", "CP4", "F9", "F10", "Iz", "Fpz"]
assert a.channels <= len(NAMES)


def simulate(n, rng):
    T = int(round(a.seconds * a.sfreq))
    white = rng.standard_normal((n, a.channels, T))
    f = np.fft.rfftfreq(T, 1 / a.sfreq)
    shape = 1 / np.sqrt(np.maximum(f, 1.0))
    X = np.fft.irfft(np.fft.rfft(white, axis=-1) * shape, n=T, axis=-1)
    X *= 10 / X.std()
    y = rng.integers(0, 2, n)
    t = np.arange(T) / a.sfreq
    k = max(1, a.channels // 4)
    alpha = np.sin(2 * np.pi * 10 * t[None, :] + rng.uniform(0, 2 * np.pi, (n, 1)))
    X[y == 1, :k, :] += 0.3 * 10 * alpha[y == 1][:, None, :]
    bump = 3 * np.exp(-((t - 0.3) ** 2) / (2 * 0.05 ** 2))
    X[y == 1, :k, :] += bump
    return X.astype(np.float64), y.astype(str)


gfile = tempfile.NamedTemporaryFile("w", suffix="_id_TRAIN.txt", delete=False)
if a.problem:
    # real problem: DATA_DIR/NAME/NAME_{TRAIN,TEST}.ts with subject IDs; sfreq and channel names
    # from the info CSVs (eeg_fm_info.csv, else eeg_ctnet_info.csv, else eeg_sampling_rates.csv)
    import csv
    from aeon.datasets import load_from_ts_file
    d = os.path.basename(a.problem.rstrip("/\\"))
    X, y = load_from_ts_file(os.path.join(a.problem, f"{d}_TRAIN.ts"))
    Xt, yt = load_from_ts_file(os.path.join(a.problem, f"{d}_TEST.ts"))
    X, Xt = np.asarray(X), np.asarray(Xt)
    tables = [{r["dataset"]: r for r in csv.DictReader(open(os.path.join(a.info, f)))}
              for f in ("eeg_fm_info.csv", "eeg_ctnet_info.csv", "eeg_sampling_rates.csv")
              if os.path.exists(os.path.join(a.info, f))]
    row = next(t[d] for t in tables if d in t)
    a.sfreq = float(row["sfreq"])
    a.channels, a.seconds = X.shape[1], X.shape[2] / a.sfreq
    a.n_train, a.n_test = len(y), len(yt)
    gfile.write(open(os.path.join(a.problem, f"{d}_id_TRAIN.txt"), encoding="utf-8-sig").read())
    ch = row.get("ch_names_any_length") or row.get("ch_names") or ""
    if not ch:
        print("no channel names for", d, "- spatial foundation models will fail")
else:
    d = "simulated"
    rng = np.random.default_rng(a.repeat)
    X, y = simulate(a.n_train, rng)
    Xt, yt = simulate(a.n_test, rng)
    groups = np.repeat(np.arange(int(np.ceil(a.n_train / 20))), 20)[: a.n_train].astype(str)
    gfile.write("\n".join(groups) + "\n")
    ch = ",".join(NAMES[: a.channels])
gfile.close()

c, W = a.classifier, a.weights
kw = {}  # main-run settings (configs in _tsml_research_resources/slurm/experiments), device cpu
if c in ("TSLR-NB", "XdawnTSLR-NB", "CoSpectraLR-NB", "DE-LR"):
    kw = dict(sfreq=a.sfreq)
elif c in ("EEGNeX-NB", "TMSANet-NB", "TCFormer-NB", "GCNsNet-NB"):
    kw = dict(sfreq=a.sfreq, train_groups=gfile.name, device="cpu")
elif c in ("LaBraM-FT", "CBraMod-FT", "REVE-FT", "LUNA-FT"):
    kw = dict(sfreq=a.sfreq, input_units="uV", train_groups=gfile.name, device="cpu")
    if c == "LaBraM-FT":
        kw.update(ch_names=ch.upper(), weights_path=f"{W}/braindecode--labram-pretrained")
    elif c == "CBraMod-FT":
        kw.update(weights_path=f"{W}/braindecode--cbramod-pretrained")
    elif c == "REVE-FT":
        kw.update(ch_names=ch, batch_size=8, weights_path=f"{W}/brain-bzh--reve-base/pytorch_model.bin",
                  positions_path=f"{W}/brain-bzh--reve-base/reve_positions.json")
    elif c == "LUNA-FT":
        kw.update(ch_names=ch, batch_size=64, variant="base", weights_path=f"{W}/PulpBio--LUNA/LUNA_base.bin")

rec = dict(problem=d, classifier=c, channels=a.channels, seconds=a.seconds, sfreq=a.sfreq, n_train=a.n_train,
           n_test=a.n_test, repeat=a.repeat, host=socket.gethostname(), cpu=platform.processor())
clf = get_classifier_by_name(c, random_state=a.repeat, n_jobs=1, **kw)
t0 = time.perf_counter(); clf.fit(X, y); rec["fit_s"] = time.perf_counter() - t0
t0 = time.perf_counter(); P = clf.predict_proba(Xt)
rec["batch_predict_ms_per_case"] = 1000 * (time.perf_counter() - t0) / len(yt)
rec["accuracy"] = float(np.mean(clf.classes_[P.argmax(1)] == yt))
t0 = time.perf_counter(); clf.predict_proba(Xt[:1]); rec["warmup_ms"] = 1000 * (time.perf_counter() - t0)
lat = []
for i in range(min(a.trials, len(yt))):
    t0 = time.perf_counter(); clf.predict_proba(Xt[i:i + 1]); lat.append(1000 * (time.perf_counter() - t0))
rec["latency_ms_median"], rec["latency_ms_p95"] = float(np.median(lat)), float(np.percentile(lat, 95))
rec["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
os.unlink(gfile.name)
with open(a.out, "a") as f:
    f.write(json.dumps(rec) + "\n")
print(json.dumps(rec))
