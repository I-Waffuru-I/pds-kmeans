#!/usr/bin/env bash
#SBATCH --job-name=RUN1block_km_cuda
#SBATCH --partition=gpu_p100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=00:50:00
#SBATCH --ntasks=1

source /data/leuven/303/vsc30380/slurmhooks
source slurm/common.sh

load_cuda_modules
need_bins "$BIN_CUDA"
ensure_datasets

label="RUN_1block"
init_cuda_csv "$label"
ROWS=$(dataset_rows "$DATASET")

RUNS=10
run_timed_cuda "label" "$BIN_CUDA" 1024 cuda 10 1

echo "Results in $CSV"
