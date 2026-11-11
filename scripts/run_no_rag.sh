#!/usr/bin/env bash
# Launch/resume the frozen Qwen No-RAG conditions inside a Slurm GPU allocation.
# Usage: bash scripts/run_no_rag.sh [internal-test|math500] [--uncapped] [run options]
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
dataset="${1:-internal-test}"
case "$dataset" in
    internal-test) stem=internal_test; run_stem=internal-test ;;
    math500) stem=math500; run_stem=math500 ;;
    -h|--help)
        echo 'Usage: bash scripts/run_no_rag.sh [internal-test|math500] [--uncapped] [run options]'
        exit 0 ;;
    *) echo "Unknown dataset: $dataset (choose internal-test or math500)" >&2; exit 2 ;;
esac
if [[ "$#" -gt 0 ]]; then shift; fi
suffix=""
run_suffix=""
if [[ "${1:-}" == "--uncapped" ]]; then
    shift
    suffix=_uncapped
    run_suffix=-uncapped
fi
: "${SLURM_JOB_ID:?Run in an allocated Slurm GPU terminal}"
if [[ -n "${CUDA_MODULE:-}" ]]; then module load "$CUDA_MODULE"; fi
export LLAMA_SERVER="${LLAMA_SERVER:-$HOME/.local/src/llama.cpp-b9148/build/bin/llama-server}"
if [[ ! -x "$LLAMA_SERVER" ]]; then
    echo "Missing CUDA backend: $LLAMA_SERVER. See README.md for setup." >&2
    exit 1
fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python -m math_rag run --config "configs/no_rag_${stem}${suffix}.yaml" \
    --system S0 --live --resume \
    --output-dir "artifacts/runs/qwen-s0-${run_stem}${run_suffix}" "$@"
