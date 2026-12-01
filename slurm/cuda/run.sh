#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs logs/old results/cuda
mv logs/*.err logs/old/ 2>/dev/null || true
mv logs/*.out logs/old/ 2>/dev/null || true

CLUSTER="wice"
ACC="llp_h_pds"

submit() { sbatch -M "$CLUSTER" --account "$ACC" --parsable "$@" | cut -d';' -f1; }

b=$(submit slurm/cuda/00_build.slurm)

jr=$(submit --dependency=afterok:"$b" slurm/cuda/06_RUN.slurm)
jb=$(submit --dependency=afterany:"$jr" slurm/cuda/06_RUN_1block.slurm)
jB=$(submit --dependency=afterany:"$jb" slurm/cuda/06_RUN_bk.slurm)
jt=$(submit --dependency=afterany:"$jB" slurm/cuda/06_RUN_threads.slurm)

echo "Jobs started"
echo "Watch with:   squeue -u \$USER -M $CLUSTER"
