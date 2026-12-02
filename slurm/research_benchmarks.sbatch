#!/bin/bash -l
#SBATCH --job-name=qwen-research-relevant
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
#SBATCH --output=artifacts/logs/%x-%j.out
#SBATCH --error=artifacts/logs/%x-%j.err

set -euo pipefail
usage='Usage: sbatch slurm/research_benchmarks.sbatch [validation|internal-test|math500]'
if [[ "$#" -gt 1 ]]; then
    printf '%s\n' "$usage" >&2
    exit 2
fi
case "${1:-validation}" in
    validation|internal-test|math500) benchmark="${1:-validation}" ;;
    -h|--help) printf '%s\n' "$usage"; exit 0 ;;
    *) printf '%s\n' "$usage" >&2; exit 2 ;;
esac
cd -- "${LLM_PROJECT:-$SLURM_SUBMIT_DIR}"
exec bash slurm/research_validation.sbatch improved "$benchmark"
