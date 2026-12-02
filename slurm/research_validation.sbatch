#!/bin/bash -l
#SBATCH --job-name=qwen-research-pilot
#SBATCH --account=cse592f26_class
#SBATCH --partition=spgpu
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --output=artifacts/logs/%x-%j.out
#SBATCH --error=artifacts/logs/%x-%j.err

# Submit from the checkout root. Setup, inference, and reporting share this allocation.
set -euo pipefail

usage='Usage: sbatch [allocation flags] slurm/research_validation.sbatch [all|r0|r3|r4|report|improved|improved-report] [validation|internal-test|math500]'
if [[ "$#" -gt 2 ]]; then
    printf '%s\n' "$usage" >&2
    exit 2
fi
selection="${1:-all}"
benchmark="${2:-validation}"
improved=false
case "$selection" in
    all) methods=(r0 r3 r4) ;;
    r0|r3|r4) methods=("$selection") ;;
    report) ;;
    improved|improved-report) improved=true ;;
    -h|--help) printf '%s\n' "$usage"; exit 0 ;;
    *) printf '%s\n' "$usage" >&2; exit 2 ;;
esac
if [[ "$selection" == improved ]]; then
    methods=(r4-relevant-uncapped)
    if [[ "$benchmark" == validation ]]; then
        methods=(r0-uncapped "${methods[@]}")
    fi
fi
case "$benchmark" in
    validation) records=data/splits/research_validation_150.jsonl; split=validation; prefix=research-pilot ;;
    internal-test) records=data/splits/internal_test.jsonl; split=internal_test; prefix=research-internal-test ;;
    math500) records=data/splits/math500.jsonl; split=test; prefix=research-math500 ;;
    *) printf '%s\n' "$usage" >&2; exit 2 ;;
esac

: "${SLURM_JOB_ID:?Submit this script with sbatch}"
: "${SLURM_JOB_END_TIME:?Slurm did not provide the job end time}"
export LLM_PROJECT="${LLM_PROJECT:-$SLURM_SUBMIT_DIR}"
export RAG_PYTHON="${RAG_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
export MODEL_STORE_ROOT="${MODEL_STORE_ROOT:-$HOME/models}"
[[ -x "$RAG_PYTHON" ]] || { printf 'Missing project Python: %s\n' "$RAG_PYTHON" >&2; exit 2; }
cd -- "$LLM_PROJECT"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

setup=slurm/research_setup.sbatch
report_results() {
    if [[ "$improved" == true ]]; then
        local controls
        if [[ "$benchmark" == validation ]]; then
            controls=(--run "R0=S0=artifacts/runs/$prefix-r0-uncapped")
        else
            controls=(--run "R0=S0=artifacts/runs/qwen-s0-$benchmark-uncapped"
                      --run "Dense=S1=artifacts/runs/qwen-s1-$benchmark-uncapped")
        fi
        srun --kill-on-bad-exit=1 "$RAG_PYTHON" -m math_rag research report \
            --records "$records" --baseline R0 "${controls[@]}" \
            --run "R4-relevant=S1=artifacts/runs/$prefix-r4-relevant-uncapped" \
            --figures --output "artifacts/research/$benchmark-uncapped-relevance"
    elif [[ "$benchmark" == validation ]]; then
        bash "$setup" report
    else
        srun --kill-on-bad-exit=1 "$RAG_PYTHON" -m math_rag research report \
            --records "$records" --baseline R0 \
            --run "R0=S0=artifacts/runs/$prefix-r0" \
            --run "R3=S1=artifacts/runs/$prefix-r3" \
            --run "R4=S1=artifacts/runs/$prefix-r4" \
            --figures --output "artifacts/research/$benchmark-r0-r3-r4"
    fi
}
if [[ "$selection" == report || "$selection" == improved-report ]]; then
    report_results
    exit
fi

if [[ "$benchmark" == validation ]]; then
    bash "$setup" sample
fi
config_dir=$(mktemp -d "${TMPDIR:-/tmp}/qwen-research.XXXXXX")
trap 'rm -f -- "$config_dir"/*.yaml; rmdir -- "$config_dir"' EXIT
expected=$("$RAG_PYTHON" - "$records" "$split" "$config_dir" "${methods[@]}" <<'PY'
from pathlib import Path
import sys

from math_rag.config import load_config, project_path
from math_rag.data import load_problems
from math_rag.io import file_hash, read_json, write_json
from math_rag.research_workflow import freeze

records, split, directory, *methods = sys.argv[1:]
path = Path(records)
problems = load_problems(path)
source = "HuggingFaceH4/MATH-500" if split == "test" else "PrimeIntellect/Hendrycks-Math"
if not problems or any(row["split"] != split or row["source"] != source for row in problems):
    sys.exit(f"Unexpected benchmark records in {records}.")
validation_report = Path("artifacts/research/pilot-r0-r3-r4/runs.json")
if "r4-relevant-uncapped" in methods:
    validation_report = Path("artifacts/research/validation-uncapped-relevance/runs.json")
if split == "validation":
    saved = read_json(path.with_suffix(".manifest.json"))
    if len(problems) != 150 or saved["count"] != 150 or saved["seed"] != 592 or saved["selected_sha256"] != file_hash(path):
        sys.exit("Validation sample disagrees with its manifest or the fixed pilot configuration.")
else:
    if not validation_report.is_file():
        sys.exit(f"Complete the matching validation run first. Missing {validation_report}.")
    saved = read_json(validation_report)

for method in methods:
    output = Path(directory) / f"{method}.yaml"
    if split == "validation":
        name = "validation" if method == "r0" else method
        if method in {"r0-uncapped", "r4-relevant-uncapped"}:
            name = "r4_relevant_uncapped"
        config = load_config(f"configs/research_{name}.yaml")
    elif method == "r0":
        config = saved["runs"]["R0"]["config"]
    else:
        label = "R4-relevant" if method == "r4-relevant-uncapped" else method.upper()
        freeze(validation_report, label, output)
        config = load_config(output)
    config["data"].update(split=split, records=records)
    if method not in {"r0", "r0-uncapped"}:
        index = project_path(config["retrieval"]["index_dir"])
        if not (index / "manifest.json").is_file():
            sys.exit(f"Missing ProofWiki index at {index}. Build the existing dense index first.")
    write_json(output, config)
print(len(problems))
PY
)
heldout=()
if [[ "$benchmark" == math500 ]]; then
    heldout=(--allow-heldout)
fi

prepare_reranker() {
    local status
    if "$RAG_PYTHON" - <<'PY'
import sys

from math_rag.config import load_config
from math_rag.retrieval_methods import local_reranker

options = load_config("configs/research_r4.yaml")["retrieval"]["reranker"]
try:
    checkpoint = local_reranker(options)
except FileNotFoundError:
    if options.get("path"):
        raise
    sys.exit(3)
print(f"Using R4 checkpoint: {checkpoint}")
PY
    then
        return 0
    else
        status=$?
    fi
    if (( status != 3 )); then return "$status"; fi
    printf 'Installing the missing R4 checkpoint in this allocation.\n'
    if ! bash "$setup" reranker; then
        printf '%s\n' 'R4 setup failed. If the node cannot reach Hugging Face, install the checkpoint on a transfer node and resubmit.' >&2
        return 1
    fi
}

CUDA_MODULE="${CUDA_MODULE-cuda/12.8.2}"
if [[ -n "$CUDA_MODULE" ]]; then
    module load "$CUDA_MODULE"
fi

source_dir="${LLAMA_CPP_SOURCE:-$HOME/.local/src/llama.cpp-b9148}"
volta_server="$source_dir/build/bin/llama-server"
if [[ "${SLURM_JOB_PARTITION:-spgpu}" == spgpu ]]; then
    export LLAMA_BUILD_DIR="$source_dir/build-a40"
    if [[ -z "${LLAMA_SERVER:-}" || "$LLAMA_SERVER" == "$volta_server" || \
          "$LLAMA_SERVER" == "$HOME/.local/src/llama.cpp-b9148/build/bin/llama-server" ]]; then
        export LLAMA_SERVER="$LLAMA_BUILD_DIR/bin/llama-server"
    fi
    if [[ "$LLAMA_SERVER" == "$LLAMA_BUILD_DIR/bin/llama-server" && ! -x "$LLAMA_SERVER" ]]; then
        export LLAMA_CUDA_ARCHITECTURES=86
        export LLAMA_CXX_STANDARD_LIBRARIES="${LLAMA_CXX_STANDARD_LIBRARIES--lstdc++fs}"
        mkdir -p "$LLAMA_BUILD_DIR"
        printf 'Preparing the A40 CUDA backend in %s.\n' "$LLAMA_BUILD_DIR"
        srun --kill-on-bad-exit=1 env -u CUDA_MODULE flock -n "$LLAMA_BUILD_DIR/.build.lock" \
            bash scripts/setup_inference.sh
    fi
else
    export LLAMA_SERVER="${LLAMA_SERVER:-$volta_server}"
fi
[[ -x "$LLAMA_SERVER" ]] || { printf 'Missing CUDA backend: %s\n' "$LLAMA_SERVER" >&2; exit 2; }
if [[ "$improved" == true ]]; then
    baseline="$benchmark"
    if [[ "$benchmark" == validation ]]; then baseline=internal-test; fi
    "$RAG_PYTHON" - "$LLAMA_SERVER" "artifacts/runs/qwen-s0-$baseline-uncapped/backend.json" <<'PY'
import sys

from math_rag.io import file_hash, read_json

if file_hash(sys.argv[1]) != read_json(sys.argv[2])["identity"]["executable_sha256"]:
    sys.exit("The llama.cpp binary differs from the saved uncapped baseline. Use slurm/research_benchmarks.sbatch with the original V100 build.")
PY
fi

# Reserve time for the current answer, persistence, and backend cleanup.
started="$(date +%s)"
allocation_left=$(( SLURM_JOB_END_TIME - started ))
reserve=$(( allocation_left / 10 ))
if (( reserve > 1800 )); then reserve=1800; fi
if (( reserve < 120 )); then reserve=120; fi
deadline=$(( SLURM_JOB_END_TIME - reserve ))

for method in "${methods[@]}"; do
    if [[ "$method" == r0 || "$method" == r0-uncapped ]]; then
        system=S0
    else
        system=S1
    fi
    output="artifacts/runs/$prefix-$method"
    remaining=$(( deadline - $(date +%s) ))
    if (( remaining <= 0 )); then
        printf 'Time budget reached before %s. Resubmit to resume.\n' "$method" >&2
        exit 1
    fi
    if [[ "$method" == r4 || "$method" == r4-relevant-uncapped ]]; then
        prepare_reranker
        remaining=$(( deadline - $(date +%s) ))
        if (( remaining <= 0 )); then
            printf 'Time budget reached after R4 setup. Resubmit to resume.\n' >&2
            exit 1
        fi
    fi
    minutes="$(LC_ALL=C awk -v seconds="$remaining" 'BEGIN { print seconds / 60 }')"
    printf 'Running or resuming %s in %s.\n' "$method" "$output"
    srun --kill-on-bad-exit=1 "$RAG_PYTHON" -m math_rag run \
        --config "$config_dir/$method.yaml" --system "$system" --resume "${heldout[@]}" \
        --output-dir "$output" --time-budget-minutes "$minutes"
    "$RAG_PYTHON" - "$output/manifest.json" "$method" "$expected" <<'PY'
import sys

from math_rag.io import read_json

saved = read_json(sys.argv[1])
status = saved["status"]
completed = saved.get("completed_answers", 0)
expected = int(sys.argv[3])
if status != "completed" or completed != expected or saved.get("expected_answers") != expected or saved.get("runtime_errors"):
    sys.exit(f"{sys.argv[2]} saved {completed}/{expected} answers (status: {status}). "
             "Inspect the log and resubmit to resume if partial.")
print(f"{sys.argv[2]} complete: {completed}/{expected} answers.")
PY
done

if [[ "$selection" == all || "$selection" == improved ]]; then
    report_results
fi
