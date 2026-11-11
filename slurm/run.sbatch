#!/usr/bin/env bash
#SBATCH --job-name=math-rag
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Pass any command after this script. Choose your account and partition at submission.
# Export LLM_PROJECT to the checkout and activate your Python environment first.
set -euo pipefail
: "${LLM_PROJECT:?Export LLM_PROJECT to the repository checkout before submission}"
cd "$LLM_PROJECT"
if [[ -n "${CONDA_ENV:-}" ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
fi
if [[ -n "${CUDA_MODULE:-}" ]]; then module load "$CUDA_MODULE"; fi
if [[ "$#" -eq 0 ]]; then
    echo 'Usage: sbatch [allocation flags] slurm/run.sbatch COMMAND [arguments]' >&2
    exit 2
fi
srun "$@"
