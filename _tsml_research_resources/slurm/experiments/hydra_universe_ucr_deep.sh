#!/bin/bash
# Run hydra_universe_ucr_cnn.toml, then hydra_universe_ucr_deep_r0b.toml, on hydra's GPUs 2 and 3
# with six fits at once on each:
#
#   setsid nohup bash hydra_universe_ucr_deep.sh > <log> 2>&1 < /dev/null &
#   bash hydra_universe_ucr_deep.sh --dry-run      # or --status
#
# Stays on cores 0 to 15, as others use the machine. The python written by
# hydra_universe_ucr_deep_r0.sh puts the CUDA libraries and the aeon 1.7.0 release on the paths.
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="/local/$USER/universe-ucr/python"
cd "$HERE/.." || exit 1
for config in hydra_universe_ucr_cnn hydra_universe_ucr_deep_r0b; do
    taskset -c 0-15 "$PY" -u -c '
import sys
from pathlib import Path
import run_local
run_local.env_python = lambda name: Path(sys.argv[1])
run_local.main(sys.argv[2:])
' "$PY" "experiments/$config.toml" --cpus 12 --memory-gb 80 --gpus 2,3,2,3,2,3,2,3,2,3,2,3 "$@" || exit 1
done
