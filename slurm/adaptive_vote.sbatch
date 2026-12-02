#!/bin/bash -l
# Live early-stopping majority vote over R1-R6 (R0 is the baseline and never votes).
#
# Fit the policy once from saved validation answers (CPU, seconds), then submit:
#   PYTHONPATH=src ~/.conda/envs/finalProject/bin/python -m math_rag.adaptive_vote fit
#   sbatch --array=0-1 slurm/adaptive_vote.sbatch          # 0 = internal-test, 1 = math500
#   sbatch --array=2 slurm/adaptive_vote.sbatch            # 2 = validation (optional check)
# Smoke test on the first questions of a split (writes to a separate folder):
#   sbatch --time=01:00:00 slurm/adaptive_vote.sbatch math500 --limit 10
#SBATCH --job-name=qwen-adaptive-vote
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
#SBATCH --output=artifacts/logs/%x-%A_%a.out
#SBATCH --error=artifacts/logs/%x-%A_%a.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
export LLM_PROJECT="${LLM_PROJECT:-$SLURM_SUBMIT_DIR}"
export RAG_PYTHON="${RAG_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
export MODEL_STORE_ROOT="${MODEL_STORE_ROOT:-$HOME/models}"
cd -- "$LLM_PROJECT"
export PYTHONPATH="$LLM_PROJECT/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MPLCONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/math-rag-mpl-$SLURM_JOB_ID"

if [[ -n "${1:-}" ]]; then
    dataset=$1
    shift
else
    datasets=(internal-test math500 validation)
    dataset="${datasets[${SLURM_ARRAY_TASK_ID:?Pass a split or submit with --array=0-2}]}"
fi
[[ -s artifacts/research/r1-r6-sample150/adaptive-vote/policy.json ]] || {
    printf 'Fit the policy first: python -m math_rag.adaptive_vote fit\n' >&2; exit 2; }

CUDA_MODULE="${CUDA_MODULE-cuda/12.8.2}"
if [[ -n "$CUDA_MODULE" ]]; then module load "$CUDA_MODULE"; fi
export LLAMA_SERVER="${LLAMA_SERVER:-${LLAMA_CPP_SOURCE:-$HOME/.local/src/llama.cpp-b9148}/build-a40/bin/llama-server}"
[[ -x "$LLAMA_SERVER" ]] || { printf 'Missing A40 llama.cpp binary at %s\n' "$LLAMA_SERVER" >&2; exit 2; }
: "${SLURM_JOB_END_TIME:?Slurm did not provide the job end time}"
remaining=$(( SLURM_JOB_END_TIME - $(date +%s) - 1800 ))
if (( remaining <= 0 )); then printf 'No solve time remains in this allocation.\n' >&2; exit 1; fi
minutes=$(LC_ALL=C awk -v seconds="$remaining" 'BEGIN { print seconds / 60 }')
if srun --kill-on-bad-exit=1 "$RAG_PYTHON" -m math_rag.adaptive_vote run "$dataset" --minutes "$minutes" "$@"; then
    exit 0
else
    status=$?
fi
if (( status != 75 )); then exit "$status"; fi
printf '%s checkpointed with progress. Requeuing Slurm job %s.\n' "$dataset" "$SLURM_JOB_ID"
scontrol requeue "$SLURM_JOB_ID"
