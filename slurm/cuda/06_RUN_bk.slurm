#!/usr/bin/env bash
#SBATCH --job-name=km_cuda_RUN
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=00:45:00
#SBATCH --ntasks=1

source /data/leuven/303/vsc30380/slurmhooks
source slurm/common.sh

load_cuda_modules
need_bins "$BIN_CUDA"
ensure_datasets

init_cuda_csv "RUN_blocks"
DATASET="datasets/3Mx6.csv"
ROWS=$(dataset_rows "$DATASET")

RUNS=10
for b in 1 2 4 16 64 256 1024 4096; do
  run_timed_cuda "blocks_sweep" "$BIN_CUDA" 256 cuda 10 "$b"
done

echo "Results in $CSV"
