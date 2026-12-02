#!/bin/bash -l
#SBATCH --job-name=qwen-r1-r6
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
: "${SLURM_JOB_ID:?Submit using scripts/submit_research_sweep.sh}"
export LLM_PROJECT="${LLM_PROJECT:-$SLURM_SUBMIT_DIR}"
export RAG_PYTHON="${RAG_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
export MODEL_STORE_ROOT="${MODEL_STORE_ROOT:-$HOME/models}"
cd -- "$LLM_PROJECT"
source_dir="$LLM_PROJECT/artifacts/research/r1-r6-sample150/source"
[[ -d "$source_dir/src/math_rag" ]] || { printf 'Missing pinned sweep source at %s\n' "$source_dir" >&2; exit 2; }
export PYTHONPATH="$source_dir/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MPLCONFIGDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/math-rag-mpl-$SLURM_JOB_ID"

case "${1:-}" in
    prepare) exec srun --kill-on-bad-exit=1 "$RAG_PYTHON" -m math_rag.research_sweep prepare ;;
    publish)
        # Publish saved results with the checkout's notebook builder and template.
        export PYTHONPATH="$LLM_PROJECT/src"
        exec srun --kill-on-bad-exit=1 "$RAG_PYTHON" -m math_rag.research_sweep publish
        ;;
    validation) dataset=validation; method="R${SLURM_ARRAY_TASK_ID:?Missing validation array index}" ;;
    expansion) dataset=validation; method=R6 ;;
    heldout)
        index="${SLURM_ARRAY_TASK_ID:?Missing held-out array index}"
        dataset=internal-test
        if (( index >= 7 )); then dataset=math500; fi
        method="R$((index % 7))"
        ;;
    *) printf 'Unknown sweep stage. Use scripts/submit_research_sweep.sh.\n' >&2; exit 2 ;;
esac

CUDA_MODULE="${CUDA_MODULE-cuda/12.8.2}"
if [[ -n "$CUDA_MODULE" ]]; then module load "$CUDA_MODULE"; fi
export LLAMA_SERVER="${LLAMA_SERVER:-${LLAMA_CPP_SOURCE:-$HOME/.local/src/llama.cpp-b9148}/build-a40/bin/llama-server}"
[[ -x "$LLAMA_SERVER" ]] || { printf 'Missing A40 llama.cpp binary at %s\n' "$LLAMA_SERVER" >&2; exit 2; }
: "${SLURM_JOB_END_TIME:?Slurm did not provide the job end time}"
remaining=$(( SLURM_JOB_END_TIME - $(date +%s) - 1800 ))
if (( remaining <= 0 )); then printf 'No solve time remains in this allocation.\n' >&2; exit 1; fi
minutes=$(LC_ALL=C awk -v seconds="$remaining" 'BEGIN { print seconds / 60 }')
if srun --kill-on-bad-exit=1 "$RAG_PYTHON" -m math_rag.research_sweep run "$dataset" "$method" --minutes "$minutes"; then
    exit 0
else
    status=$?
fi
if (( status != 75 )); then exit "$status"; fi
printf '%s %s checkpointed with progress. Requeuing Slurm job %s.\n' "$dataset" "$method" "$SLURM_JOB_ID"
scontrol requeue "$SLURM_JOB_ID"
