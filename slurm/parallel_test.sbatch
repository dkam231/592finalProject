#!/bin/bash -l
#SBATCH --job-name=592-parallel-test
#SBATCH --account=cse592f26_class
#SBATCH --partition=spgpu
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a40:1
#SBATCH --time=03:00:00
#SBATCH --output=artifacts/logs/%x-%j.out
#SBATCH --error=artifacts/logs/%x-%j.err

# Answer the saved test questions several at a time with the study's parallel
# code, compare them with the saved one-at-a-time answers, and on a pass write
# the study's solver.json. Usage: sbatch slurm/parallel_test.sbatch TEST STUDY [SLOTS]
set -euo pipefail
test_dir=$(realpath -- "${1:?Supply the parallel test directory}")
study=$(realpath -- "${2:?Supply the study directory}")
slots="${3:-4}"
export LLM_PROJECT="$SLURM_SUBMIT_DIR"
cd -- "$LLM_PROJECT"
export MODEL_STORE_ROOT="${MODEL_STORE_ROOT:-$HOME/models}"
py="${RAG_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
export PYTHONPATH="$study/parallel-source/src" LLAMA_PARALLEL="$slots"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
module load "${CUDA_MODULE:-cuda/12.8.2}"
export LLAMA_SERVER="${LLAMA_SERVER:-$HOME/.local/src/llama.cpp-b9148/build-a40/bin/llama-server}"

# Timing covers whole runs, so a rerun must start from empty output folders.
[[ ! -e "$test_dir/runs" ]] || { printf 'Remove %s/runs before rerunning\n' "$test_dir" >&2; exit 1; }
: > "$test_dir/timing.tsv"
for run in "r0-train0-200 S0" "r5-val150 S1"; do
    read -r name system <<< "$run"
    start=$(date +%s)
    srun --kill-on-bad-exit=1 "$py" -m math_rag run --config "$test_dir/$name.json" \
        --system "$system" --output-dir "$test_dir/runs/$name"
    printf '%s\t%s\n' "$name" "$(( $(date +%s) - start ))" >> "$test_dir/timing.tsv"
done
"$py" scripts/parallel_check.py --test "$test_dir" --study "$study" --slots "$slots"
