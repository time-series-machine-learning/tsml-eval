#!/bin/bash
# Build the revised Cognitive variants on Iridis X: crops on scratch (symlinked into
# ~/DataCogShift), surrogates on home.
#SBATCH --job-name=coggs-build
#SBATCH --partition=amd
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=/home/ajb2u23/tsml-configs/cogguard/build-%j.log
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
C=/home/ajb2u23/tsml-configs/cogguard
P=/home/ajb2u23/.conda/envs/tsml-eval/bin/python
OUT=/home/ajb2u23/DataCogShift
SCR=/scratch/ajb2u23/DataCogShift
mkdir -p $OUT $SCR
for n in $(grep -v '^#' $C/cogguard_datasets_crop.txt); do mkdir -p $SCR/$n; [ -e $OUT/$n ] || ln -s $SCR/$n $OUT/$n; done
while read -r name sfreq; do
  [ -z "$name" ] && continue
  $P -u $C/build_cognitive_guarded.py /home/ajb2u23/Data/EEG/$name $name $OUT --sfreq $sfreq > $C/build-$name.log 2>&1 &
done < $C/cogguard_sources.txt
wait
echo "all builds finished $(date)"
