#!/bin/bash
#SBATCH --job-name=tsml-stc-after-floor
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --mem=4G
#SBATCH --output=after-floor-%j.log

# Submit once with afterany dependencies on the remaining ranked arrays.
# Their supervisors may retry a split. Only missing files trigger a recheck.
set -eu
cd "$HOME/Code/tsml-eval-stc-fill-r0/tsml_eval/_wip/shapelet_transform"
unset PYTHONPATH
export PYTHONNOUSERSITE=1
pin=${1:?expected random-fill revision}
attempt=${2:-0}
test "$(git rev-parse HEAD)" = "$pin"
test "$(git -C "$HOME/Code/aeon-head" rev-parse HEAD)" = 276368489fb26369ff38ce7195ac449e3053bc48
git -C "$HOME/Code/aeon-head" diff --quiet HEAD -- aeon
for name in stc-{floor,fill}-{mv,ucr}-r0; do
    if test -e "$HOME/tsml-slurm/$name/STOP"; then
        echo "Stopped by $name"
        exit 0
    fi
done
rc=0
"$HOME/.conda/envs/tsml-eval/bin/python" after_floor.py --launch "$pin" || rc=$?
if test "$rc" = 75 && test "$attempt" -lt 96; then
    sbatch --begin=now+15minutes after_floor.sh "$pin" "$((attempt+1))"
else
    exit "$rc"
fi
