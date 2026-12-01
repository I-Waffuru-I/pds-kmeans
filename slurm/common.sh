#!/usr/bin/env bash
# Shared helpers, sourced by every .slurm script. Edit the defaults here.
set -euo pipefail

# Project root = parent of slurm/ (works under sbatch, where $0 is a spool copy)
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then ROOT="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"; else ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; fi
cd "$ROOT"

# ---- tunables (override with e.g. `sbatch --export=ALL,DATASET=... script.slurm`) ----
DATASET="${DATASET:-datasets/100000x5.csv}"
DEBUG_DATASET="${DEBUG_DATASET:-datasets/mouse_500x2.csv}"
K="${K:-10}"
REPS="${REPS:-5}"
SEED="${SEED:-1337}"
RUNS="${RUNS:-3}" # repeats per configuration for timing
THREAD_LIST="${THREAD_LIST:-1 2 4 8 16 32}"
MAX_THREADS="${MAX_THREADS:-${SLURM_CPUS_PER_TASK:-32}}"

BIN_SERIAL="$ROOT/build/bin/kmeans_serial"
BIN_OMP="$ROOT/build/bin/kmeans_omp"
BIN_CUDA="$ROOT/build/bin/kmeans_cuda"

RESULTS="$ROOT/results"
OUT="$ROOT/output"
mkdir -p "$RESULTS" "$OUT" "$ROOT/logs" "$ROOT/build/bin"

# env for reproducible OMP behaviour
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"

if command -v module >/dev/null 2>&1 && [[ -n "${MODULES:-}" ]]; then module load $MODULES; fi

need_bins() {
	for b in "$@"; do
		[[ -x "$b" ]] || {
			echo "Missing $b - run: sbatch slurm/00_build.slurm first" >&2
			exit 1
		}
	done
}

ensure_datasets() {
	if [[ ! -f "$DATASET" || ! -f "$DEBUG_DATASET" ]]; then
		echo "Datasets missing, generating synthetic ones (python3 slurm/openmp/gen_datasets.py)"
		python3 "$(ls slurm/gen_datasets.py slurm/openmp/gen_datasets.py 2>/dev/null | head -n1)"
	fi
}

# run_timed <label> <bin> <threads> <mode> [extra args...]
# Appends one row to $RESULTS/<csvname> (set CSV before calling).
# Row: label,mode,threads,run,bestdist,seconds,steps
run_timed() {
	local label="$1" bin="$2" threads="$3" mode="$4"
	shift 4
	local run out stdout steps
	for run in $(seq 1 "$RUNS"); do
		out="$OUT/${label}_${mode}_t${threads}_r${run}.csv"
		stdout=$("$bin" --input "$DATASET" --output "$out" --repetitions "$REPS" \
			--k "$K" --seed "$SEED" --threads "$threads" --mode "$mode" "$@" 2>>"$RESULTS/stderr_${label}.log" | tail -n1)
		# stdout: type,blocks,threads,file,seed,clusters,reps,bestdist,seconds
		IFS=',' read -r _ _ _ _ _ _ _ dist secs <<<"$stdout"
		steps=$(head -n1 "$out" | sed 's/# Steps: *//; s/,/;/g')
		echo "$label,$mode,$threads,$run,$dist,$secs,$steps" >>"$CSV"
		echo "[$label] mode=$mode threads=$threads run=$run -> ${secs}s (best dist $dist)"
	done
}

run_timed_with_k() {
	local label="$1" bin="$2" threads="$3" mode="$4" k="$5"
	shift 5
	local run out stdout steps
	for run in $(seq 1 "$RUNS"); do
		out="$OUT/${label}_${mode}_t${threads}_r${run}.csv"
		stdout=$("$bin" --input "$DATASET" --output "$out" --repetitions "$REPS" \
			--k "$k" --seed "$SEED" --threads "$threads" --mode "$mode" "$@" 2>>"$RESULTS/stderr_${label}.log" | tail -n1)
		# stdout: type,blocks,threads,file,seed,clusters,reps,bestdist,seconds
		IFS=',' read -r _ _ _ _ _ _ _ dist secs <<<"$stdout"
		steps=$(head -n1 "$out" | sed 's/# Steps: *//; s/,/;/g')
		echo "$label,$mode,$threads,$run,$dist,$secs,$k,$steps" >>"$CSV"
		echo "[$label] mode=$mode threads=$threads run=$run -> ${secs}s (best dist $dist)"
	done
}

# ---- CUDA-specific tunables & logging ----
# Threads per block to sweep (CUDA wants multiples of the warp size, max 1024)
CUDA_THREAD_LIST="${CUDA_THREAD_LIST:-32 64 128 256 512 1024}"
# Block-count sweep, expressed as a multiple of the minimum number of blocks that
# covers the dataset (ceil(rows/threads)). The kernel is NOT grid-stride: it handles
# exactly blocks*threads points, so fewer blocks than the minimum = unassigned points
# and wrong results. Factors > 1 launch extra (idle) blocks, which measures launch overhead.
BLOCK_FACTOR_LIST="${BLOCK_FACTOR_LIST:-1 2 4 8 16}"
K_LIST="${K_LIST:-4 8 16 32 64 128}"
BEST_THREADS="${BEST_THREADS:-256}"
CUDA_RESULTS="$RESULTS/cuda"
mkdir -p "$CUDA_RESULTS"

# load_cuda_modules: same toolchain as 00_build.slurm (the binary needs libcudart at runtime)
load_cuda_modules() {
	if command -v module >/dev/null 2>&1; then
		module load cluster/wice/gpu_p100 GCC/13.3.0 CUDA/12.6.0
	fi
}

# die <msg>: print to stderr and abort the job
die() { echo "ERROR: $*" >&2; exit 1; }

# require_uint <name> <value>: guards every number we hand to the binary, because
# main_*.cpp parses them with std::stoi/stoul, which throw on "", "cuda", "-", ...
require_uint() {
	[[ "$2" =~ ^[0-9]+$ ]] || die "$1='$2' is not a non-negative integer (the binary would die with a stoi exception)"
}

# dataset_rows <file>: number of data rows (= points) in the CSV
dataset_rows() { awk 'NF{n++} END{print n+0}' "$1"; }

# cuda_blocks <rows> <threads> [factor=1]: blocks needed to cover every point, times factor
cuda_blocks() {
	local rows="$1" threads="$2" factor="${3:-1}"
	require_uint rows "$rows"; require_uint threads "$threads"; require_uint factor "$factor"
	echo $(( ((rows + threads - 1) / threads) * factor ))
}

# run_timed_cuda <label> <bin> <threads_per_block> <mode> <k> <blocks> [extra args...]
# <mode> is "cuda" for the CUDA binary, anything else (serial/omp) is passed as --mode.
# Uses the global $DATASET, $REPS, $SEED, $RUNS and $CSV (see init_cuda_csv).
# Output CSV columns: label,gpu,dataset,blocks,threads,k,run,bestdist,seconds,steps
run_timed_cuda() {
	[[ $# -ge 6 ]] || die "run_timed_cuda needs <label> <bin> <threads> <mode> <k> <blocks>, got $# args: $*"
	local label="$1" bin="$2" threads="$3" mode="$4" k="$5" blocks="$6"
	shift 6
	require_uint threads "$threads"; require_uint k "$k"; require_uint blocks "$blocks"
	require_uint REPS "$REPS"; require_uint SEED "$SEED"; require_uint RUNS "$RUNS"
	((blocks >= 1 && threads >= 1 && k >= 1 && REPS >= 1 && SEED >= 1)) || die "blocks/threads/k/REPS/SEED must be >= 1"
	[[ -f "$DATASET" ]] || die "dataset $DATASET not found"

	local run out stdout steps ds_name gpu_name nfields
	local dist secs actual_blocks actual_threads
	local -a modeargs=()
	[[ "$mode" != "cuda" ]] && modeargs=(--mode "$mode")
	ds_name=$(basename "$DATASET")
	gpu_name=$( (nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 | tr ' ' '_') || true)
	[[ -n "$gpu_name" ]] || gpu_name="cpu"

	for run in $(seq 1 "$RUNS"); do
		out="$OUT/${label}_${ds_name%.csv}_t${threads}_b${blocks}_k${k}_r${run}.csv"
		rm -f "$out"
		stdout=$("$bin" --input "$DATASET" --output "$out" --repetitions "$REPS" --k "$k" --seed "$SEED" --blocks "$blocks" --threads "$threads" "${modeargs[@]}" "$@" 2>>"$CUDA_RESULTS/stderr_${label}.log" | tail -n1) || true
		if [[ ! -s "$out" || -z "$stdout" ]]; then
			echo "[$label] run $run FAILED (no output) - see $CUDA_RESULTS/stderr_${label}.log" >&2
			continue
		fi
		# The CUDA binary prints "Created new directory"/"Directory already exists" before the
		# result line, hence tail -n1 above.
		# cuda:       type,blocks,threads,file,seed,clusters,reps,bestdist,seconds       (9 fields)
		# serial/omp: type,mode,blocks,threads,file,seed,clusters,reps,bestdist,seconds (10 fields)
		nfields=$(awk -F',' '{print NF}' <<<"$stdout")
		if ((nfields == 9)); then
			IFS=',' read -r _ actual_blocks actual_threads _ _ _ _ dist secs <<<"$stdout"
		else
			IFS=',' read -r _ _ actual_blocks actual_threads _ _ _ _ dist secs <<<"$stdout"
		fi
		steps=$(head -n1 "$out" | sed 's/# Steps: *//; s/,/;/g')
		echo "$label,$gpu_name,$ds_name,$actual_blocks,$actual_threads,$k,$run,$dist,$secs,$steps" >>"$CSV"
		echo "[$label] gpu=$gpu_name ds=$ds_name blocks=$actual_blocks threads=$actual_threads k=$k run=$run -> ${secs}s"
	done
}

init_csv() { # init_csv <name>
	CSV="$RESULTS/$1.csv"
	echo "label,mode,threads,run,bestdist,seconds,steps" >"$CSV"
}
init_csv_k() { # init_csv <name>
	CSV="$RESULTS/$1.csv"
	echo "label,mode,threads,run,bestdist,seconds,k,steps" >"$CSV"
}
init_cuda_csv() { # init_cuda_csv <name>
	CSV="$CUDA_RESULTS/$1.csv"
	echo "label,gpu,dataset,blocks,threads,k,run,bestdist,seconds,steps" >"$CSV"
}
