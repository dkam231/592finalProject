#!/bin/bash -l
#SBATCH --job-name=592-router-full
#SBATCH --account=cse592f26_class
#SBATCH --partition=spgpu
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a40:1
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --output=artifacts/logs/%x-%j.out
#SBATCH --error=artifacts/logs/%x-%j.err

set -euo pipefail
study="${1:?Supply the prepared study directory}"
stage="${2:?Supply the stage}"
export LLM_PROJECT="$SLURM_SUBMIT_DIR"
cd -- "$LLM_PROJECT"
export MODEL_STORE_ROOT="${MODEL_STORE_ROOT:-$HOME/models}"
py="${RAG_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
export PYTHONPATH="$study/source"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
runner=(srun --kill-on-bad-exit=1 "$py" -m math_rag.router_full --output "$study")

case "$stage" in
    evaluate) exec "${runner[@]}" evaluate "${3:-R${SLURM_ARRAY_TASK_ID:?Select a method}}" ;;
    publish) exec "${runner[@]}" publish ;;
    r1|r2-r6) ;;
    *) printf 'Unknown stage %s\n' "$stage" >&2; exit 2 ;;
esac

module load "${CUDA_MODULE:-cuda/12.8.2}"
export LLAMA_SERVER="${LLAMA_SERVER:-$HOME/.local/src/llama.cpp-b9148/build-a40/bin/llama-server}"
: "${SLURM_JOB_END_TIME:?Slurm did not provide the end time}"
remaining=$(( SLURM_JOB_END_TIME - $(date +%s) - 1800 ))
(( remaining > 0 )) || { printf 'No solve time remains in this allocation.\n' >&2; exit 1; }
minutes=$(LC_ALL=C awk -v seconds="$remaining" 'BEGIN { print seconds / 60 }')
if "${runner[@]}" solve "$stage" "${SLURM_ARRAY_TASK_ID:?Use the submission script}" --minutes "$minutes"; then
    exit 0
else
    status=$?
fi
(( status == 75 )) || exit "$status"
printf '%s task %s checkpointed; requeuing.\n' "$stage" "$SLURM_ARRAY_TASK_ID"
scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
