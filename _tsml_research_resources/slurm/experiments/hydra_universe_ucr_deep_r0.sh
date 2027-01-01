#!/bin/bash
# Run hydra_universe_ucr_deep_r0.toml on hydra, on the GPUs given (default 2,3):
#
#   setsid nohup bash hydra_universe_ucr_deep_r0.sh 2,3 > <log> 2>&1 < /dev/null &
#   bash hydra_universe_ucr_deep_r0.sh --dry-run      # or --status
#
# run_local.py starts tasks with only the repository on PYTHONPATH and does not read a
# config's setup lines. The python it is given here puts TensorFlow's CUDA libraries on the
# library path and the aeon 1.7.0 release first, and lets TensorFlow take GPU memory as it needs it.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="/local/$USER/universe-ucr"
mkdir -p "$WORK"
cat > "$WORK/python" <<'PY'
#!/bin/bash
WORK="/local/$USER/universe-ucr"
E="/local/$USER/conda/env/tsml-eval-gpu"
export LD_LIBRARY_PATH="$(ls -d "$E"/lib/python3.13/site-packages/nvidia/*/lib | paste -sd:):$LD_LIBRARY_PATH"
export PYTHONPATH="$WORK/aeon-1.7.0:$PYTHONPATH"
export PYTHONNOUSERSITE=1 TF_FORCE_GPU_ALLOW_GROWTH=true
exec "$E/bin/python" "$@"
PY
chmod +x "$WORK/python"
ARGS=(--gpus "${1:-2,3}")
case "$1" in --*) ARGS=("$1" --gpus 2,3) ;; esac
cd "$HERE/.."
exec taskset -c 0-15 "$WORK/python" -u -c '
import sys
from pathlib import Path
import run_local
run_local.env_python = lambda name: Path(sys.argv[1])
run_local.main(sys.argv[2:])
' "$WORK/python" experiments/hydra_universe_ucr_deep_r0.toml --cpus 16 --memory-gb 96 "${ARGS[@]}"
