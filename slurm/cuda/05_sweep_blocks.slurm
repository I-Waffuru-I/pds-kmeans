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

# Effect of the number of blocks, per block size. For every threads-per-block value we
# launch factor * ceil(rows/threads) blocks (factor 1 = exactly enough to cover the data).
# Do NOT go below factor 1: the kernel is not grid-stride, so missing blocks leave points
# unassigned and the clustering (and bestdist) no longer matches the reference output.
source slurm/common.sh
load_cuda_modules
need_bins "$BIN_CUDA"
ensure_datasets

init_cuda_csv "sweep_blocks"
ROWS=$(dataset_rows "$DATASET")

for t in $CUDA_THREAD_LIST; do
	for f in $BLOCK_FACTOR_LIST; do
		run_timed_cuda "blocks_sweep" "$BIN_CUDA" "$t" cuda "$K" "$(cuda_blocks "$ROWS" "$t" "$f")"
	done
done

echo "Results in $CSV"
