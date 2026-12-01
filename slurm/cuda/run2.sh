#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs logs/old results/cuda
mv logs/*.err logs/old/ 2>/dev/null || true
mv logs/*.out logs/old/ 2>/dev/null || true

CLUSTER="wice"
ACC="llp_h_pds"

submit() { sbatch -M "$CLUSTER" --account "$ACC" --parsable "$@" | cut -d';' -f1; }

b=$(submit slurm/cuda/00_build2.slurm)
jr=$(submit --dependency=afterok:"$b"   slurm/cuda/07_RUN.slurm)
jB=$(submit --dependency=afterany:"$jr" slurm/cuda/07_RUN_bk.slurm)
jt=$(submit --dependency=afterany:"$jB" slurm/cuda/07_RUN_threads.slurm)
jb=$(submit --dependency=afterany:"$jt" slurm/cuda/07_RUN_1block.slurm)

echo "Jobs started"
echo "Watch with:   squeue -u \$USER -M $CLUSTER"
