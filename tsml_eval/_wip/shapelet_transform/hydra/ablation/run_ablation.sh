#!/bin/bash
# STRIDER 1.0 ablation on hydra, per HYDRA_ABLATION.md.
set -u
R=/local/ajb2u23/Results/Classification/strider-ablation
W=/home/ajb2u23/Code/tsml-eval-stc
P=/local/ajb2u23/conda/env/stacking/bin/python
export PYTHONPATH=/local/ajb2u23/src/aeon-276368489:$W
export NUMBA_NUM_THREADS=1
cd $W
{
  echo "tsml-eval commit: $(git -C $W rev-parse HEAD) (ajb/stc)"
  echo "aeon: 276368489fb26369ff38ce7195ac449e3053bc48 at /local/ajb2u23/src/aeon-276368489"
  echo "python: $P"
  echo "data: UCR /local/ajb2u23/Data/UCR142 (from UCR142.zip), Multiverse /local/ajb2u23/Data/Multiverse"
  echo "jobs: 32"
  echo "start: $(date -Iseconds)"
} > $R/run_meta.txt
$P -m tsml_eval._wip.shapelet_transform.ablation run $R \
  --ucr /local/ajb2u23/Data/UCR142 --multiverse /local/ajb2u23/Data/Multiverse --jobs 32
echo "exit: $?" >> $R/run_meta.txt
echo "end: $(date -Iseconds)" >> $R/run_meta.txt
