#!/bin/bash
# Wait for the build job, then start the four loops only if every variant has both files.
C=/home/ajb2u23/tsml-configs/cogguard
D=/home/ajb2u23/DataCogShift
echo "$(date) waiting for job $1"
while squeue -h -j "$1" 2>/dev/null | grep -q .; do sleep 300; done
missing=0
for n in $(grep -v '^#' $C/cogguard_datasets_all.txt); do
  for s in TRAIN TEST; do [ -s $D/$n/${n}_$s.ts ] || { echo "missing $n $s"; missing=1; }; done
done
if [ $missing = 1 ]; then echo "$(date) variants missing: NOT starting"; exit 1; fi
start() {  # env, repo, config, experiment name
  mkdir -p /home/ajb2u23/tsml-slurm/$4/supervisor
  setsid nohup /home/ajb2u23/.conda/envs/$1/bin/python -u /home/ajb2u23/Code/$2/_tsml_research_resources/slurm/tsml_slurm.py loop $C/$3.toml \
      >> /home/ajb2u23/tsml-slurm/$4/supervisor/loop.log 2>&1 < /dev/null &
  echo "$(date) started $3 loop $!"
}
start tsml-eval tsml-eval iridisx_coggs_hc2 eeg-coggs-hc2-x
start tsml-eval tsml-eval iridisx_coggs_other eeg-coggs-other-x
start tsml-eval-gpu tsml-eval-gpu iridisx_coggs_reve eeg-coggs-reve-x
