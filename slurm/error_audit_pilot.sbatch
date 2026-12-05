#!/bin/bash -l
#SBATCH --job-name=math-error-pilot
#SBATCH --account=cse592f26_class
#SBATCH --qos=class
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --array=0-5
#SBATCH --output=artifacts/logs/%x-%A_%a.out
#SBATCH --error=artifacts/logs/%x-%A_%a.err

set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/src"
export MODEL_STORE_ROOT="${MODEL_STORE_ROOT:-$HOME/models}"
export RAG_PYTHON="${RAG_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
llama_source="${LLAMA_CPP_SOURCE:-$HOME/.local/src/llama.cpp-b9148}"
cpu_build="$PWD/artifacts/analysis/final/error-audit-pilot/llama-cpu"
if [[ "${1:-}" == build ]]; then
    cmake -S "$llama_source" -B "$cpu_build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CUDA=OFF \
        -DCMAKE_CXX_STANDARD_LIBRARIES=-lstdc++fs \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_WEBUI=OFF
    exec cmake --build "$cpu_build" --target llama-server --parallel "$SLURM_CPUS_PER_TASK"
fi
if [[ "${1:-}" == --cpu || "${1:-}" == ranks ]]; then
    export LLAMA_SERVER="${LLAMA_SERVER:-$cpu_build/bin/llama-server}"
else
    module load "${CUDA_MODULE:-cuda/12.8.2}"
    export LLAMA_SERVER="${LLAMA_SERVER:-$llama_source/build-a40/bin/llama-server}"
fi
if [[ "${1:-}" == ranks ]]; then
    exec srun --kill-on-bad-exit=1 bash -c '
        exec "$RAG_PYTHON" -m math_rag.error_audit_pilot run \
            --shard "$((SLURM_PROCID + $1))" --shards "$2" --cpu
    ' pilot-rank "$2" "$3"
fi
exec srun --kill-on-bad-exit=1 "$RAG_PYTHON" -m math_rag.error_audit_pilot run \
    --shard "$SLURM_ARRAY_TASK_ID" --shards "$SLURM_ARRAY_TASK_COUNT" "$@"
