#!/usr/bin/env bash
#SBATCH --job-name=threadsRUN_cuda
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=00:40:00
#SBATCH --ntasks=1

source /data/leuven/303/vsc30380/slurmhooks
source slurm/common.sh

load_cuda_modules
need_bins "$BIN_CUDA"
ensure_datasets

init_cuda_csv "RUN_threads"
DATASET="datasets/3Mx6.csv"
ROWS=$(dataset_rows "$DATASET")

RUNS=5
for t in 32 64 128 256 512 1024; do
	run_timed_cuda "blocks_sweep" "$BIN_CUDA" "$t" cuda "$K" 16
done

echo "Results in $CSV"
