#!/usr/bin/env bash
# Prepare a full study and submit the two phases. Rerun with the same path to
# continue a partially successful submission without duplicating jobs.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export LLM_PROJECT="$PWD"
export RAG_PYTHON="${RAG_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
study=$(realpath -m -- "${1:?Supply an output directory for the full study}")
mkdir -p -- "$(dirname -- "$study")" artifacts/logs
exec 9>"$study.submit.lock"
flock -n 9
if [[ ! -f "$study/design.json" ]]; then
    PYTHONPATH="$PWD/src" "$RAG_PYTHON" -m math_rag.router_full --output "$study" prepare
fi
receipts="$study/jobs.tsv"
launcher=slurm/router_full.sbatch
job_counts=$("$RAG_PYTHON" -c 'import json, sys; plan = json.load(open(sys.argv[1]))["batches"]; print(len(plan["r1"]), len(plan["r2-r6"]))' "$study/design.json")
read -r r1_count later_count <<< "$job_counts"
parallel="${ROUTER_GPU_PARALLEL:-4}"
[[ "$parallel" =~ ^[1-9][0-9]*$ ]]
cpu=(--partition=standard --gres=none --cpus-per-task=4 --mem=12G --time=02:00:00)

submit() {
    local label=$1 stage=$2 saved job
    shift 2
    if [[ -f "$receipts" ]]; then
        saved=$(awk -v stage="$label" '$1 == stage {print $2; exit}' "$receipts")
        if [[ -n "$saved" ]]; then printf '%s\n' "$saved"; return; fi
    fi
    job=$(sbatch --parsable --job-name="592-router-$label" "${options[@]}" "$launcher" "$study" "$stage" "$@")
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]] || { printf 'Unexpected Slurm job ID for %s: %s\n' "$label" "$job" >&2; return 1; }
    printf '%s\t%s\n' "$label" "$job" >> "$receipts"
    printf '%s\n' "$job"
}

array_logs=(--output=artifacts/logs/%x-%A_%a.out --error=artifacts/logs/%x-%A_%a.err)
options=("${array_logs[@]}" --array="0-$((r1_count - 1))%$parallel")
r1=$(submit full-r0-r1 r1)
options=("${cpu[@]}" --dependency="afterok:$r1")
r1_eval=$(submit full-eval-r1 evaluate R1)
options=("${array_logs[@]}" --array="0-$((later_count - 1))%$parallel" --dependency="afterok:$r1_eval")
later=$(submit full-r2-r6 r2-r6)
options=("${array_logs[@]}" "${cpu[@]}" --array=2-6%2 --dependency="afterok:$later")
later_eval=$(submit full-eval-r2-r6 evaluate)
options=("${cpu[@]}" --dependency="afterok:$later_eval")
report=$(submit full-report publish)
printf 'R0/R1 solve %s\nR1 comparison %s\nR2–R6 solve %s\nR2–R6 comparison %s\nCombined report %s\n' \
    "$r1" "$r1_eval" "$later" "$later_eval" "$report"
