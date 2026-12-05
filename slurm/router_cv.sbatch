#!/bin/bash -l
# Cross-validate router question representations on saved answers. CPU only.
# Usage: sbatch slurm/router_cv.sbatch OUTPUT [extra math_rag.router_cv options]
#SBATCH --job-name=592-router-cv
#SBATCH --account=cse592f26_class
#SBATCH --partition=standard
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --gres=none
#SBATCH --time=01:30:00
#SBATCH --output=artifacts/logs/%x-%j.out
#SBATCH --error=artifacts/logs/%x-%j.err

set -euo pipefail
output="${1:?Supply a new output directory}"
shift
export LLM_PROJECT="$SLURM_SUBMIT_DIR"
cd -- "$LLM_PROJECT"
export MODEL_STORE_ROOT="${MODEL_STORE_ROOT:-$HOME/models}"
py="${RAG_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
export PYTHONPATH="$LLM_PROJECT/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
srun "$py" -m math_rag.router_cv --output "$output" "$@"
