#!/bin/bash
# Single-core timing study on one exclusive Iridis 6 batch node (192 cores). The grid's runs are
# spread over 48 queues, one taskset-pinned core each, leaving most of the node idle so runs do
# not compete for memory bandwidth. A run longer than 20 h is stopped and recorded as censored.
#SBATCH --job-name=eeg-timing
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=600G
#SBATCH --time=60:00:00
#SBATCH --output=/iridisfs/home/ajb2u23/timing/slurm-%j.out
module load conda/python3 2>/dev/null
cd ~/timing
lscpu | grep -E "Model name|^CPU\(s\)|Socket|NUMA node\(s\)"
NCORES=48 FIRST_CORE=0 LIMIT=20h OUT=$HOME/timing/results.jsonl bash ~/timing/run_grid.sh
