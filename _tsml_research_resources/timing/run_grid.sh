#!/bin/bash
# Single-core timing grid for the 16 paper classifiers on simulated EEG (timing_study.py).
# One factor varied at a time from the base setting (32 channels, 4 s at 250 Hz, 200 training
# cases, 200 test cases):
#   channels 8 16 32 64; seconds 1 2 4 8 16; training cases 100 200 400 800  (11 settings)
# Each run is pinned to one core with taskset; runs are spread over NCORES queues that execute
# in parallel, each queue on its own core. A run longer than LIMIT is stopped and recorded as
# censored. Optionally REAL="DIR/ProblemA DIR/ProblemB" adds real problems.
#
#   NCORES=16 LIMIT=3d OUT=~/timing/results.jsonl bash run_grid.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
NCORES=${NCORES:-16}
FIRST_CORE=${FIRST_CORE:-0}
LIMIT=${LIMIT:-3d}
OUT=${OUT:-$HOME/timing/results.jsonl}
LOGS=$(dirname "$OUT")/logs
REAL=${REAL:-}
PY_CPU=${PY_CPU:-$HOME/.conda/envs/tsml-eval/bin/python}      # main-run env of the CPU classifiers
PY_TORCH=${PY_TORCH:-$HOME/.conda/envs/tsml-eval-torch/bin/python}  # main-run env of the deep and foundation models
PP_CPU=${PP_CPU:-$HOME/Code/tsml-eval:$HOME/Code/aeon-neuro-fm-20261119}
PP_TORCH=${PP_TORCH:-$HOME/Code/tsml-eval-gpu:$HOME/Code/aeon-neuro-fm-20261119}
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$LOGS"

CLASSIFIERS="HC2-noTDE-500-pc MRHydra STC-aeon Arsenal TSLR-NB XdawnTSLR-NB CoSpectraLR-NB DE-LR \
EEGNeX-NB TMSANet-NB TCFormer-NB GCNsNet-NB LaBraM-FT CBraMod-FT REVE-FT LUNA-FT"

jobs=()
for c in $CLASSIFIERS; do
  for ch in 8 16 32 64; do jobs+=("$c --channels $ch --seconds 4 --n-train 200"); done
  for s in 1 2 8 16; do jobs+=("$c --channels 32 --seconds $s --n-train 200"); done
  for n in 100 400 800; do jobs+=("$c --channels 32 --seconds 4 --n-train $n"); done
  for p in $REAL; do jobs+=("$c --problem $p"); done
done
echo "${#jobs[@]} runs on $NCORES cores"

run_queue() {  # $1 = queue index; runs every NCORES-th job on core FIRST_CORE+$1
  local q=$1 core=$((FIRST_CORE + $1)) i
  for ((i = q; i < ${#jobs[@]}; i += NCORES)); do
    local args=${jobs[$i]} tag
    tag=$(echo "$args" | tr ' /' '__')
    local py=$PY_CPU pp=$PP_CPU
    case "$args" in *-NB*|*-FT*) case "$args" in TSLR-NB*|XdawnTSLR-NB*|CoSpectraLR-NB*) ;; *) py=$PY_TORCH; pp=$PP_TORCH ;; esac ;; esac
    if ! PYTHONPATH=$pp taskset -c "$core" timeout "$LIMIT" "$py" -u "$HERE/timing_study.py" $args --out "$OUT" \
        > "$LOGS/$tag.log" 2>&1; then
      echo "{\"censored\": true, \"args\": \"$args\", \"limit\": \"$LIMIT\"}" >> "$OUT"
    fi
  done
}

for ((q = 0; q < NCORES; q++)); do run_queue "$q" & done
wait
echo "done: $OUT"
