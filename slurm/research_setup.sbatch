#!/bin/bash -l
#SBATCH --job-name=qwen-research-setup
#SBATCH --account=cse592f26_class
#SBATCH --partition=standard
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --output=artifacts/logs/%x-%j.out
#SBATCH --error=artifacts/logs/%x-%j.err

# Submit from the checkout root; create artifacts/logs before submitting.
set -euo pipefail

usage='Usage: sbatch [allocation flags] slurm/research_setup.sbatch [all|sample|reranker|report]'
if [[ "$#" -gt 1 ]]; then
    printf '%s\n' "$usage" >&2
    exit 2
fi
selection="${1:-all}"
case "$selection" in
    all|sample|reranker|report) ;;
    -h|--help) printf '%s\n' "$usage"; exit 0 ;;
    *) printf '%s\n' "$usage" >&2; exit 2 ;;
esac

: "${SLURM_JOB_ID:?Submit this script with sbatch}"
export LLM_PROJECT="${LLM_PROJECT:-$SLURM_SUBMIT_DIR}"
export RAG_PYTHON="${RAG_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
export MODEL_STORE_ROOT="${MODEL_STORE_ROOT:-$HOME/models}"
[[ -x "$RAG_PYTHON" ]] || { printf 'Missing project Python: %s\n' "$RAG_PYTHON" >&2; exit 2; }
cd -- "$LLM_PROJECT"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"

sample=data/splits/research_validation_150.jsonl
if [[ "$selection" == sample || "$selection" == all ]]; then
    # Share the fixed sample between runs and preserve an existing sample.
    (
        flock -x -w 30 9
        if [[ ! -s "$sample" || ! -s "${sample%.jsonl}.manifest.json" ]]; then
            srun --kill-on-bad-exit=1 "$RAG_PYTHON" -m math_rag research sample-validation \
                --records data/splits/validation.jsonl --count 150 --seed 592 --output "$sample"
        else
            printf 'Using existing validation sample %s.\n' "$sample"
        fi
    ) 9>"$sample.lock"
fi

if [[ "$selection" == reranker || "$selection" == all ]]; then
    # This explicit setup step requires outbound HTTPS or an existing verified checkpoint.
    srun --kill-on-bad-exit=1 env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE \
        "$RAG_PYTHON" -m math_rag download-reranker --config configs/research_r4.yaml
fi

if [[ "$selection" == report ]]; then
    srun --kill-on-bad-exit=1 "$RAG_PYTHON" -m math_rag research report \
        --records "$sample" --baseline R0 \
        --run R0=S0=artifacts/runs/research-pilot-r0 \
        --run R3=S1=artifacts/runs/research-pilot-r3 \
        --run R4=S1=artifacts/runs/research-pilot-r4 \
        --figures --output artifacts/research/pilot-r0-r3-r4
fi
