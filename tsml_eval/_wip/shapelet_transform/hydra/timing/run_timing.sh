#!/bin/bash
# Side by side timing of STRIDER, RDST and MultiROCKET-Hydra on hydra, per HYDRA_TIMING.md.
set -u
R=/local/ajb2u23/Results/Classification/strider-timing
W=/home/ajb2u23/Code/tsml-eval-stc
P=/local/ajb2u23/conda/env/stacking/bin/python
export PYTHONPATH=/local/ajb2u23/src/aeon-276368489:$W
export NUMBA_NUM_THREADS=1
cd $W
{
  echo "tsml-eval commit: $(git -C $W rev-parse HEAD) (ajb/stc)"
  echo "aeon: 276368489fb26369ff38ce7195ac449e3053bc48 at /local/ajb2u23/src/aeon-276368489"
  echo "python: $P"
  echo "data: UCR /local/ajb2u23/Data/UCR142, Multiverse /local/ajb2u23/Data/Multiverse"
  echo "start: $(date -Iseconds)"
  echo "uptime at start: $(uptime)"
  echo "memory at start:"; free -g
} > $R/run_meta.txt
$P -m tsml_eval._wip.shapelet_transform.timing run $R \
  --ucr /local/ajb2u23/Data/UCR142 --multiverse /local/ajb2u23/Data/Multiverse
echo "exit: $?" >> $R/run_meta.txt
{ echo "end: $(date -Iseconds)"; echo "uptime at end: $(uptime)"; echo "memory at end:"; free -g; } >> $R/run_meta.txt
