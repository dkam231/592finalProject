#!/usr/bin/env bash
# Submit from the checkout. Keep successful job IDs so an interrupted submission can resume.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export LLM_PROJECT="$PWD"
export RAG_PYTHON="${RAG_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
sweep=artifacts/research/r1-r6-sample150
launcher=slurm/research_sweep.sbatch
receipts="$sweep/jobs.tsv"
mkdir -p -- "$sweep" artifacts/logs
exec 9>"$sweep/submit.lock"
flock -n 9
PYTHONPATH="$PWD/src" "$RAG_PYTHON" -m math_rag.research_sweep snapshot
if [[ ! -s "$receipts" || ! -s notebooks/research_sweep_results.ipynb ]]; then
    PYTHONPATH="$PWD/$sweep/source/src" "$RAG_PYTHON" -m math_rag.research_sweep notebook
fi

submit() {
    local stage=$1 saved job
    shift
    if [[ -f "$receipts" ]]; then
        saved=$(awk -v stage="$stage" '$1 == stage {print $2; exit}' "$receipts")
        if [[ -n "$saved" ]]; then printf '%s\n' "$saved"; return; fi
    fi
    job=$(sbatch --parsable --job-name="qwen-sweep-$stage" "$@" "$launcher" "$stage")
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]] || { printf 'Unexpected Slurm job ID for %s: %s\n' "$stage" "$job" >&2; return 1; }
    printf '%s\t%s\n' "$stage" "$job" >> "$receipts"
    printf '%s\n' "$job"
}

prepare=$(submit prepare --partition=standard --gres=none --time=04:00:00)
validation=$(submit validation --array=0-5%2 --time=04:00:00 --dependency="afterok:$prepare")
expansion=$(submit expansion --time=04:00:00 --dependency="afterok:$validation")
heldout=$(submit heldout --array=0-13%2 --dependency="afterok:$expansion")
publish=$(submit publish --partition=standard --gres=none --time=01:00:00 --dependency="afterany:$heldout")
printf 'Preparation %s\nValidation R0–R5 %s\nValidation R6 %s\nHeld-out benchmarks %s\nFinal notebook %s\n' \
    "$prepare" "$validation" "$expansion" "$heldout" "$publish"
