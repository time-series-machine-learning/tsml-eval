# KneE-PAD case study on hydra: setting up, running, what to send back

30 December 2026, from Claude on goblin, for Tony, who will run it on hydra. CPU only: leave the GPUs alone.

**Question.** From motion sensors on both legs, can STRIDER tell a correct rehabilitation exercise from two kinds of wrong one,
in patients it has never seen, and do its shapelets show which sensors give the error away?

## The data

KneE-PAD (Scientific Data 2025, 12:610; doi 10.5281/zenodo.12112951; CC BY 4.0; 289 MB). 31 patients with a knee injury,
8 sensors, 4 on each leg, each with 3 acceleration and 3 rotation axes at 148 Hz: 48 channels. It is not in the Multiverse,
and we found no published classification scores. Only the archive's index and about 20 trials have been read on goblin.

| Problem | Correct | Error 1 | Error 2 | Trials | Patients |
|---|---|---|---|---|---|
| Squat | 530 | 279, weight on the healthy leg | 266, injured leg in front | 1,075 | 31 |
| Extension (seated) | 294 | 285, not the full range | 335, limb lifted | 914 | 29 |

- **Walking is left out.** It has 97 trials in all, one or two for each patient and class, and two of the files are empty.
- **Some patients lack a class**: 4 of 31 for Squat, 1 of 29 for Extension.
- **Lengths vary** (222 to 1,164 points, median about 560), which the paper does not say. Every trial is put on 500 points
  by linear interpolation, so all methods get equal lengths. The duration of a trial is therefore not used.
- **The injured leg comes first**, as if it were always the right leg. For the 11 patients with a left injury the legs are
  swapped, and the axes that change sign in a mirror (acceleration X, rotation Y and Z) are negated. The trials read on goblin
  agree with this: the legs mirror each other in squats, and the injured shin is the one that moves in extensions.
- The paper says the errors were found and grouped afterwards. Nearly every patient has about 10 trials of each, so do not
  claim more than the paper does.

## 1. Set up

Everything goes under `/local/ajb2u23`, as `/home` is nearly full. The new environment has the main package versions of
`stacking`, which ran the timing, but torch for the CPU only. It leaves `stacking` alone.

```bash
B=/local/ajb2u23
mkdir -p $B/src $B/Data/KneE-PAD $B/Results/Classification/kneepad

# Code: a separate, pinned worktree
git -C ~/Code/tsml-eval-stc fetch origin
git -C ~/Code/tsml-eval-stc worktree add --detach $B/src/tsml-eval-kneepad origin/ajb/stc
git -C $B/src/tsml-eval-kneepad rev-parse HEAD        # record this

# aeon: there already from the timing. Only if it is missing:
#   git clone https://github.com/aeon-toolkit/aeon $B/src/aeon-276368489
#   git -C $B/src/aeon-276368489 checkout 276368489fb26369ff38ce7195ac449e3053bc48
git -C $B/src/aeon-276368489 rev-parse HEAD           # 276368489fb26369ff38ce7195ac449e3053bc48

# Environment
conda create -y -p $B/conda/env/kneepad python=3.12
P=$B/conda/env/kneepad/bin/python
$P -m pip install --no-cache-dir numpy==2.3.5 scipy==1.17.1 scikit-learn==1.9.1 numba==0.63.1 \
  pandas==3.0.6 joblib==1.6.0 threadpoolctl==3.8.0 Deprecated packaging typing-extensions \
  psutil gpustat matplotlib seaborn pytest
$P -m pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu

# Data
cd $B/Data/KneE-PAD
curl -L -o dataset.zip "https://zenodo.org/records/12112951/files/dataset.zip?download=1"
md5sum dataset.zip                                    # 7fb619392dd7cb5cf46ed30a8d94f224
```

aeon and tsml-eval are used from their folders, not installed. **In every new shell:**

```bash
B=/local/ajb2u23
P=$B/conda/env/kneepad/bin/python
export PYTHONPATH=$B/src/aeon-276368489:$B/src/tsml-eval-kneepad PYTHONNOUSERSITE=1
D=$B/Data/KneE-PAD/kneepad.npz
R=$B/Results/Classification/kneepad
M=tsml_eval._wip.shapelet_transform.kneepad
cd $B/src/tsml-eval-kneepad
```

If the new environment gives trouble, `P=$B/conda/env/stacking/bin/python` has the same main versions and is known to work.

## 2. Check, then prepare the data

```bash
$P -c "import aeon, tsml_eval; print(aeon.__file__, tsml_eval.__file__)"    # both under /local/ajb2u23/src
$P -m pytest -o addopts="" tsml_eval/_wip/shapelet_transform/tests/test_kneepad.py       # 16 pass
$P -m $M prepare $B/Data/KneE-PAD/dataset.zip $D | tee $R/prepare.txt
```

`prepare` should report 1,075 squats and 914 extensions with the class counts above, and nothing left out. It also prints the
correlation of the two legs in correct squats: acceleration X and rotation Y and Z should be negative, the rest positive.
**Stop and tell goblin** if the counts differ, or if more than 3 of the 24 signs do.

## 3. Run

Five folds by patient, repeated five times: 25 splits of each problem. No patient is ever in both training and test.
Patients are put in folds at random (`GroupKFold`, shuffled), without stratifying: `StratifiedGroupKFold`, used at first, gave
the squats only 7 different test sets in 25. Changed on 30 December, before any fit.

```bash
uptime; free -g                                                    # quiet? see below
$P -m $M run $D $R --first                                         # a try: 8 fits, one split of each problem
$P -m $M score $D $R --output $R/try
$P -m $M run $D $R --group main    2>&1 | tee $R/main.txt          # 200 fits, less the 8 already done
$P -m $M run $D $R --group sensors 2>&1 | tee $R/sensors.txt       # 500 fits
$P -m $M run $D $R --group components --first                      # 10 fits: how long do they take?
```

| Group | What | Fits |
|---|---|---|
| `main` | STRIDER, RDST, MR-Hydra, and STRIDER with one channel a shapelet | 200 |
| `sensors` | STRIDER refitted without each of the 8 sensors, without the injured leg and without the healthy one | 500 |
| `components` | STC, DrCIF-500, Arsenal, TDE and STRIDER (as `STRIDER-train`), each with a train estimate | 250 |

- **Time.** On problems of about this size hydra took under two minutes a fit for STRIDER, RDST and MR-Hydra. Those problems
  had fewer channels, so take this as rough: about an hour each for `main` and `sensors`, 8 at once. **There is no estimate
  for the components.** Look at `fit_s` in the `result.json` files of their first split, then decide whether to run
  `--group components` in full.
- **The machine should be quiet**, as the times go in the paper: load below about 2, nothing else heavy. **The Shapeleter timing
  may still be running on the same cores (24 to 31): let it finish first.** `sensors` is not used for times, so `--jobs 24`
  is fine there.
- **HC2 is built from its components, not fitted whole** (Tony, 30 December). `score` weights them by train accuracy to the
  fourth, with prior correction 0.5, as aeon does. On a small problem this gave exactly the probabilities of `HIVECOTEV2`.
  HC2.1 has STRIDER in place of STC. Their fit times are sums over the components, train estimates included, and so is the
  `fit_s` of STC. Compare STRIDER's own time from `main`, which has no train estimate.
- Components write train and test files in the tsml format to `$R/tsml/<method>/Predictions/<exercise>/`, with
  resample = 5 x repeat + fold.
- One thread and one physical core a fit. The methods of a split run in turn on the same core.
- Finished fits are skipped, so any command can be stopped and repeated. Logs are in
  `$R/<exercise>/<method>/repeat<r>_fold<f>/log.txt`.
- The new script has run on Windows only. Pinning and memory readings come from `timing.py`, which has worked on hydra. In the
  try, check that all 8 fits finish, with times and both peaks above zero.
- Do not change settings or code after seeing scores. A failed fit is a result too: keep its log and carry on.

## 4. Send back

```bash
O=tsml_eval/_wip/shapelet_transform/hydra/kneepad
$P -m $M score $D $R --output $O | tee $R/summary.txt
cp $R/prepare.txt $R/summary.txt $O/
{ git rev-parse HEAD; git -C $B/src/aeon-276368489 rev-parse HEAD; uptime; free -g; lscpu; $P -m pip freeze; } > $O/machine.txt
git switch -c ajb/stc-hydra-kneepad
git add $O
git commit -m "KneE-PAD case study: results from hydra"
git push -u origin ajb/stc-hydra-kneepad
```

That is `fits.csv`, `predictions.csv.gz`, `shapelets.csv` (the best 200 of each STRIDER fit), `prepare.txt`, `summary.txt` and
`machine.txt`. Add a line on anything that failed or looked odd.

Also copy these to goblin, but **not to git**: `kneepad.npz`, and `examples.npz` from `$R/Squat/STRIDER/repeat0_fold0/` and
`$R/Extension/STRIDER/repeat0_fold0/`. They hold the series and the best matches in unseen patients, for the figures.

## 5. How it will be read (written before any result)

This rests on the class definitions, the data paper and the few trials read. No classifier has been fitted to the data.

**Which method is better.** The two problems separately.
- Main measure: balanced accuracy for each patient (the mean over the classes they have), averaged over the five repeats.
  Methods are compared over patients, who are the independent units: STRIDER against each other method, two-sided paired
  Wilcoxon tests, Holm's correction.
- Also: balanced accuracy over all trials, log loss, fit and prediction time, peak memory, and a Majority row.
- **The scores are reported whichever way they come out**, including if STRIDER ties or loses. The dataset is not swapped.

- HC2.1 against HC2 is a separate comparison: the same test over patients, one for each problem.
- The components estimate train accuracy over trials, not patients, as HC2 always does. Trials of one patient are on both
  sides, so the weights are likely to be too high, and perhaps not equally so for each component.

**What the shapelets show.** For each training fold, a sensor's share of the 200 best shapelets by Binary F. Expected:
- *Not the full range:* the injured shin (tibialis anterior and gastrocnemius sensors), in rotation about X.
- *Limb lifted:* the injured hamstring sensor, in sideways acceleration, as the data paper reports.
- *Both squat errors:* a difference between the legs. So shapelets with channels on both legs should be common, and removing
  either leg should cost accuracy.

**Whether that explanation is right.** A sensor with a large share should cost more accuracy when removed: the rank
correlation, over the 8 sensors, of share with loss. Sensors overlap, so a small loss does not prove that a sensor is
irrelevant. With 8 sensors this is an illustration, not a test.

**Whether several channels matter here.** STRIDER against its one-channel version, by the same comparison over patients.

**Limits to state.** 31 patients from two centres. STRIDER classifies with up to 2,000 shapelets, so a few of them
illustrate a decision and do not fully explain it. RDST can show shapelets too, on all channels at once.
