#!/bin/bash
# Start the Arsenal control once every problem in nb120_datasets.txt has been built.
C=/gpfs/home/ajb/tsml-configs/nb120
until [ "$(for d in $(cat $C/nb120_datasets.txt); do [ -f /gpfs/scratch/ajb/DataNB120/$d/${d}_TEST.ts ] && echo x; done | wc -l)" -eq "$(wc -l < $C/nb120_datasets.txt)" ]; do sleep 300; done
echo "all built $(date -Iseconds)"
bash -lc "~/.conda/envs/tsml-eval/bin/python ~/Code/tsml-eval/_tsml_research_resources/slurm/tsml_slurm.py start $C/hali_nb120_arsenal.toml"
