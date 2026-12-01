#!/usr/bin/env bash
#SBATCH --job-name=km_cuda_threads
#SBATCH --partition=gpu_p100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=00:20:00
#SBATCH --ntasks=1

# Effect of threads per block. Blocks are derived per thread count so every point
# is covered (blocks = ceil(rows / threads)); only the block shape changes.
source slurm/common.sh
load_cuda_modules
need_bins "$BIN_CUDA"
ensure_datasets

init_cuda_csv "sweep_threads"
ROWS=$(dataset_rows "$DATASET")

for t in $CUDA_THREAD_LIST; do
	run_timed_cuda "threads_sweep" "$BIN_CUDA" "$t" cuda "$K" "$(cuda_blocks "$ROWS" "$t")"
done

echo "Results in $CSV"
