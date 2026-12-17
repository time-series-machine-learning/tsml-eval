#!/bin/bash
# Start the stage-1 head controllers once STC checkpoint 1 has saved every
# split-0 transform. Each run checks once; if any transform is missing it
# resubmits itself to run again in 30 minutes, so nothing holds a core while
# waiting. Gives up after five days. Cancel with: scancel -n stc-heads-waiter
#SBATCH --job-name=stc-heads-waiter
#SBATCH --partition=compute
#SBATCH --account=cmp
#SBATCH --qos=uea-core-default
#SBATCH --time=00:10:00
#SBATCH --mem=2G
#SBATCH --cpus-per-task=1
#SBATCH --output=/dev/null
source /etc/profile > /dev/null 2>&1 || true
set -euo pipefail
pkg="$HOME/Code/tsml-eval-stc-heads/tsml_eval/_wip/shapelet_transform"
log="$HOME/Results/STC/heads-waiter.log"
first="$HOME/Results/STC/.heads-waiter-started"
[ -f "$first" ] || date +%s > "$first"
missing=0
for pair in UCR:hilbert_ucr.txt Multiverse:hilbert_mv.txt; do
    root="$HOME/Results/STC/C1-${pair%%:*}-r0-29/ShapeletBased/Transforms"
    while read -r d; do
        [ -z "$d" ] && continue
        [ -s "$root/$d/${d}_TEST.ts" ] || missing=$((missing + 1))
    done < "$pkg/${pair#*:}"
done
if [ "$missing" -gt 0 ]; then
    if [ $(( $(date +%s) - $(cat "$first") )) -gt $((5 * 86400)) ]; then
        echo "$(date -Is) $missing transforms still missing after five days, giving up" >> "$log"
        exit 0
    fi
    echo "$(date -Is) $missing transforms missing, checking again in 30 minutes" >> "$log"
    sbatch --begin=now+30minutes "$pkg/heads_waiter.sh" > /dev/null
    exit 0
fi
echo "$(date -Is) all transforms present, starting the head controllers" >> "$log"
cd "$pkg"
for c in hali_heads_mv.toml hali_heads_ucr.toml; do
    "$HOME/.conda/envs/tsml-eval/bin/python" hali.py start "$c" >> "$log" 2>&1
done
rm -f "$first"
