#!/bin/bash
#SBATCH -J nb120-build
#SBATCH -p compute
#SBATCH -c 2
#SBATCH -t 12:00:00
#SBATCH -o /gpfs/home/ajb/tsml-configs/nb120/logs/build-%A_%a.out
# Build the preprocessing-control copies (build_nb120.py), one problem per array task.
# Submit twice with the two memory groups of nb120_problems.txt, e.g.
#   sbatch --mem=32G --array=1-81 --export=ALL,LIST=list32.txt build_nb120_hali.sbatch
set -euo pipefail
C=/gpfs/home/ajb/tsml-configs/nb120
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
read -r NAME SFREQ _ < <(sed -n "${SLURM_ARRAY_TASK_ID}p" $C/$LIST)
if [ -f /gpfs/scratch/ajb/DataNB120/$NAME/${NAME}_TEST.ts ]; then echo "$NAME already built"; exit 0; fi
~/.conda/envs/tsml-eval/bin/python -u $C/build_nb120.py /gpfs/home/ajb/Data/EEG /gpfs/scratch/ajb/DataNB120 $NAME $SFREQ
