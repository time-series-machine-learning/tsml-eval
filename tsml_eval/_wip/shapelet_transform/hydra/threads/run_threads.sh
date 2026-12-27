#!/bin/bash
# STRIDER CPU thread study (HYDRA_THREADS.md), then the same on the local prototype.
# Waits for the LSSH-98 forecasting run (PGID 695548) and a quiet machine.
set -u
O=/local/ajb2u23/Results/Classification/strider-threads
PY=/local/ajb2u23/conda/env/stacking/bin/python
AEON=/local/ajb2u23/src/aeon-276368489
U=/local/ajb2u23/Data/UCR; M=/local/ajb2u23/Data/Multiverse
PROBLEMS="$U/FordA $U/ElectricDevices $U/Crop $U/StarLightCurves $M/FaceDetection $M/EigenWorms"
JOBS="1 2 4 8 16 32 64"
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS
export NUMBA_NUM_THREADS=1
log() { echo "$(date -u +%FT%TZ) $*" >> $O/run.log; }
log "waiting for PGID 695548"
while ps -p 695548 >/dev/null; do sleep 120; done
log "LSSH run gone; waiting for load < 3 over 10 minutes"
quiet=0
while [ $quiet -lt 5 ]; do
  l=$(cut -d' ' -f1 /proc/loadavg)
  if awk "BEGIN{exit !($l < 3)}"; then quiet=$((quiet+1)); else quiet=0; fi
  sleep 120
done
machine() {  # $1 worktree, $2 file
  { echo "== start $(date -u +%FT%TZ)"; echo "== tsml-eval $(git -C $1 rev-parse HEAD) clean=$(test -z "$(git -C $1 status --porcelain)" && echo yes || echo no)"
    echo "== aeon $(cat $AEON/COMMIT 2>/dev/null || echo 276368489fb26369ff38ce7195ac449e3053bc48)"
    echo "== uptime: $(uptime)"; echo "== lscpu"; lscpu; echo "== memory"; free -g
    echo "== nvidia-smi"; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv 2>&1
    echo "== python"; PYTHONPATH=$AEON:$1 $PY -c "
import sys,numpy,numba,scipy,sklearn,aeon,threadpoolctl,pprint
print(sys.version); print('numpy',numpy.__version__,'numba',numba.__version__,'scipy',scipy.__version__,'sklearn',sklearn.__version__)
print('aeon',aeon.__file__); pprint.pprint(threadpoolctl.threadpool_info())"
    echo "== env NUMBA_NUM_THREADS=$NUMBA_NUM_THREADS OMP=${OMP_NUM_THREADS-unset} OPENBLAS=${OPENBLAS_NUM_THREADS-unset} MKL=${MKL_NUM_THREADS-unset}"
  } > $2 2>&1
}
study() {  # $1 worktree, $2 name
  machine $1 $O/machine_$2.txt
  log "start $2 ($(git -C $1 rev-parse --short HEAD))"
  (cd $1 && PYTHONPATH=$AEON:$1 $PY -m tsml_eval._wip.shapelet_transform.thread_check $O/$2.csv $PROBLEMS --jobs $JOBS) >> $O/$2.log 2>&1
  log "end $2 status $?"; echo "== end $(date -u +%FT%TZ)" >> $O/machine_$2.txt
}
study /home/ajb2u23/Code/tsml-eval-strider-threads threads
study /home/ajb2u23/Code/tsml-eval-strider-threads-dev threads_dev
log "ALL DONE"
