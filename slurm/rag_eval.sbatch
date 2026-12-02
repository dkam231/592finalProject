#!/bin/bash -l
#SBATCH --job-name=qwen-s1-eval
#SBATCH --account=cse592f26_class
#SBATCH --partition=gpu
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:v100:1
#SBATCH --time=08:00:00
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=artifacts/logs/%x-%j.out
#SBATCH --error=artifacts/logs/%x-%j.err

# Submit from the checkout root after creating artifacts/logs.
# Submit with no arguments to build the index if needed and run all four conditions.
set -euo pipefail

selection="${1:-all}"
usage='Usage: sbatch [allocation flags] slurm/rag_eval.sbatch [all|index|internal-test|internal-test-uncapped|math500|math500-uncapped]'
if [[ "$#" -gt 1 ]]; then
    echo "$usage" >&2
    exit 2
fi
case "$selection" in
    all) conditions=(internal-test internal-test-uncapped math500 math500-uncapped) ;;
    index) ;;
    internal-test|internal-test-uncapped|math500|math500-uncapped)
        conditions=("$selection")
        ;;
    -h|--help) echo "$usage"; exit 0 ;;
    *) echo "$usage" >&2; exit 2 ;;
esac

: "${SLURM_JOB_ID:?Submit this script with sbatch}"
export LLM_PROJECT="${LLM_PROJECT:-$PWD}"
export RAG_PYTHON="${RAG_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
export CUDA_MODULE="${CUDA_MODULE-cuda/12.8.2}"
[[ -x "$RAG_PYTHON" ]] || { printf 'Missing project Python: %s\n' "$RAG_PYTHON" >&2; exit 2; }
cd -- "$LLM_PROJECT"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"

index_config=configs/rag_eval_internal_test.yaml
index_dir="$("$RAG_PYTHON" -c '
from importlib.util import find_spec
import sys

from math_rag.config import load_config, project_path
from math_rag.io import read_json
from math_rag.registry import store_root

config = load_config(sys.argv[1])
missing = [name for name in ("torch", "sentence_transformers", "faiss") if find_spec(name) is None]
if missing:
    missing_names = ", ".join(missing)
    sys.exit(f"RAG setup incomplete. Missing Python modules: {missing_names}. "
             "See the retrieval setup in docs/code_walkthrough.md.")
embedding_manifest = store_root() / "manifests/embedding.json"
if not embedding_manifest.is_file() or read_json(embedding_manifest).get("status") != "downloaded":
    sys.exit("BGE embedding model is not ready. Run python -m math_rag download-embedding first.")
print(project_path(config["retrieval"]["index_dir"]))
' "$index_config")"

build_index() {
    mkdir -p -- "$index_dir"
    flock --nonblock --verbose "$index_dir/.build.lock" \
        srun --kill-on-bad-exit=1 "$RAG_PYTHON" -m math_rag index --config "$index_config"
}

if [[ "$selection" == index ]]; then
    build_index
    exit 0
fi

export LLAMA_SERVER="${LLAMA_SERVER:-$HOME/.local/src/llama.cpp-b9148/build/bin/llama-server}"
if [[ ! -x "$LLAMA_SERVER" ]]; then
    printf 'Missing CUDA backend at %s. See README.md for setup.\n' "$LLAMA_SERVER" >&2
    exit 1
fi

: "${SLURM_JOB_END_TIME:?Slurm did not provide the job end time}"
deadline="$("$RAG_PYTHON" -c '
import math
import sys
import time

now = time.time()
end = int(sys.argv[1])
budget = float(sys.argv[2])
if end <= now or not math.isfinite(budget) or budget <= 0:
    sys.exit("No usable evaluation time budget remains.")
# Allow the current answer to finish and model processes to clean up.
reserve = min(1800, (end - now) / 10)
print(int(min(now + budget * 60, end - reserve)))
' "$SLURM_JOB_END_TIME" "${RAG_TIME_BUDGET_MINUTES:-450}")"

made_progress=false
if [[ ! -s "$index_dir/manifest.json" ]]; then
    printf 'Building the ProofWiki index.\n'
    build_index
    made_progress=true
fi
if [[ -n "$CUDA_MODULE" ]]; then module load "$CUDA_MODULE"; fi

run_state() {
    "$RAG_PYTHON" -c '
from pathlib import Path
import sys
from math_rag.io import read_json

path = Path(sys.argv[1]) / "manifest.json"
if path.is_file():
    saved = read_json(path)
    print(saved["status"], int(saved.get("completed_answers", 0)))
else:
    print("new 0")
' "$1"
}

requeue_suite() {
    if [[ "$made_progress" == false ]]; then
        printf 'This allocation saved no new results. Check the logs and the time budget before resubmitting.\n' >&2
        exit 1
    fi
    printf 'Time budget reached. Requeuing job %s to continue from saved results.\n' "$SLURM_JOB_ID"
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
}

for condition in "${conditions[@]}"; do
    config="configs/rag_eval_${condition//-/_}.yaml"
    run_dir="artifacts/runs/qwen-s1-$condition"
    before="$(run_state "$run_dir")"
    read -r _ previous_answers <<< "$before"
    remaining_seconds=$((deadline - $(date +%s)))
    if (( remaining_seconds <= 0 )); then
        if [[ "$selection" == all ]]; then requeue_suite; fi
        printf 'No time left to start %s. Resubmit to continue.\n' "$condition" >&2
        exit 1
    fi
    remaining_minutes="$(LC_ALL=C awk -v seconds="$remaining_seconds" 'BEGIN { print seconds / 60 }')"
    printf 'Running or resuming %s.\n' "$condition"
    srun --kill-on-bad-exit=1 "$RAG_PYTHON" -m math_rag run --config "$config" --system S1 --live --resume \
        --output-dir "$run_dir" --time-budget-minutes "$remaining_minutes"
    after="$(run_state "$run_dir")"
    read -r status completed_answers <<< "$after"
    if (( completed_answers > previous_answers )); then made_progress=true; fi
    case "$status" in
        completed) ;;
        partial)
            if [[ "$selection" == all ]]; then requeue_suite; fi
            exit 0
            ;;
        *)
            printf 'Unexpected run status for %s: %s\n' "$condition" "$status" >&2
            exit 1
            ;;
    esac
done

printf 'Requested Qwen evaluations are complete.\n'
