#!/usr/bin/env bash
#SBATCH --job-name=km_cuda_dbg
#SBATCH --partition=gpu_p100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=00:05:00
#SBATCH --ntasks=1

source slurm/common.sh
load_cuda_modules
need_bins "$BIN_CUDA"

DATASET="$DEBUG_DATASET"
ensure_datasets
init_cuda_csv cudadbg

RUNS=1
threads=256
blocks=$(cuda_blocks "$(dataset_rows "$DATASET")" "$threads")
run_timed_cuda cudadbg "$BIN_CUDA" "$threads" cuda "$K" "$blocks"

echo "Results in $CSV"
