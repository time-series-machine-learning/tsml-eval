#!/bin/bash
# Rerun the 28 failed timing fits on the _eq / _nmv versions, once the machine is quiet.
set -u
R=/local/ajb2u23/Results/Classification/strider-timing
W=/home/ajb2u23/Code/tsml-eval-stc
P=/local/ajb2u23/conda/env/stacking/bin/python
F=/local/ajb2u23/Data/Multiverse_timing_fix/data
echo "waiting from $(date -Iseconds)"
# (wait for arb1g19 removed: its processes stayed, asleep, after the load fell)

until [ "$(awk '{print int($1)}' /proc/loadavg)" -lt 3 ]; do sleep 60; done
export PYTHONPATH=/local/ajb2u23/src/aeon-276368489:$W
export NUMBA_NUM_THREADS=1
cd $W
{ echo "fix start: $(date -Iseconds)"; echo "fix uptime at start: $(uptime)"; free -g | head -2; } >> $R/run_meta.txt
$P -m tsml_eval._wip.shapelet_transform.timing run $R --multiverse $F --problems $(ls $F)
echo "fix exit: $?" >> $R/run_meta.txt
{ echo "fix end: $(date -Iseconds)"; echo "fix uptime at end: $(uptime)"; } >> $R/run_meta.txt
