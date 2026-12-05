#!/bin/bash -l
# Submit --array=0-3 STUDY for paired runs. Submit --partition=standard --gres=none
# --dependency=afterok:JOB --time=01:00:00 STUDY evaluate for fitting and replay.
# STUDY must be an absolute path created with math_rag.router_study prepare.
#SBATCH --job-name=592-router-study
#SBATCH --account=cse592f26_class
#SBATCH --partition=spgpu
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a40:1
#SBATCH --time=06:00:00
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --output=artifacts/logs/%x-%j.out
#SBATCH --error=artifacts/logs/%x-%j.err

set -euo pipefail
study="${1:?Supply the prepared study directory}"
export LLM_PROJECT="$SLURM_SUBMIT_DIR"
cd -- "$LLM_PROJECT"
export MODEL_STORE_ROOT="${MODEL_STORE_ROOT:-$HOME/models}"
py="${RAG_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

if [[ "${2:-}" == evaluate ]]; then
    export PYTHONPATH="$PWD/src"
    exec srun --kill-on-bad-exit=1 "$py" -m math_rag.router_study --output "$study" evaluate
fi

case "${SLURM_ARRAY_TASK_ID:?Submit with --array=0-3}" in
    0|1) dataset=train-0 ;;
    2|3) dataset=train-1 ;;
    *) printf 'Expected task 0 through 3.\n' >&2; exit 2 ;;
esac
branch=$((SLURM_ARRAY_TASK_ID % 2))
export PYTHONPATH="$PWD/artifacts/research/r1-r6-sample150/source/src"
module load "${CUDA_MODULE:-cuda/12.8.2}"
export LLAMA_SERVER="${LLAMA_SERVER:-$HOME/.local/src/llama.cpp-b9148/build-a40/bin/llama-server}"
exec srun --kill-on-bad-exit=1 "$py" -m math_rag run --config "$study/$dataset-r$branch.json" \
    --system "S$branch" --output-dir "$study/runs/$dataset/r$branch" --resume
