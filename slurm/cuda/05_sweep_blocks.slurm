#!/usr/bin/env bash
#SBATCH --job-name=km_cuda_blocks
#SBATCH --partition=gpu_p100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=00:40:00
#SBATCH --ntasks=1

source slurm/common.sh
load_cuda_modules
need_bins "$BIN_CUDA"
ensure_datasets

init_cuda_csv "sweep_blocks"
ROWS=$(dataset_rows "$DATASET")

for b in 1 2 4 16 64 256 1024 4096; do
  run_timed_cuda "blocks_sweep" "$BIN_CUDA" 256 cuda 10 "$b"
done

echo "Results in $CSV"
