#!/bin/bash -l
#SBATCH --job-name=vote-followup
#SBATCH --account=cse592f26_class
#SBATCH --partition=spgpu
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --gres=gpu:a40:1
#SBATCH --time=02:30:00
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --output=artifacts/logs/%x-%j.out
#SBATCH --error=artifacts/logs/%x-%j.err

set -euo pipefail
export LLM_PROJECT="${LLM_PROJECT:-$SLURM_SUBMIT_DIR}"
export RAG_PYTHON="${RAG_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
export MODEL_STORE_ROOT="${MODEL_STORE_ROOT:-$HOME/models}"
export PYTHONPATH="$LLM_PROJECT/src"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
cd -- "$LLM_PROJECT"

action=$1
shift
if [[ "$action" == run ]]; then
    module load "${CUDA_MODULE:-cuda/12.8.2}"
    export LLAMA_SERVER="${LLAMA_SERVER:-${LLAMA_CPP_SOURCE:-$HOME/.local/src/llama.cpp-b9148}/build-a40/bin/llama-server}"
    srun --kill-on-bad-exit=1 "$RAG_PYTHON" -m math_rag.vote_followup "$action" "$@" \
        --shard "${SLURM_ARRAY_TASK_ID:-0}" --shards "${SLURM_ARRAY_TASK_COUNT:-1}"
else
    srun --kill-on-bad-exit=1 "$RAG_PYTHON" -m math_rag.vote_followup "$action" "$@"
fi
