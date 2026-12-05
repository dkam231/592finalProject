# Know, Search or Ask

Can a frozen math solver use its uncertainty to retrieve only when retrieval could
improve the answer, and ask for clarification when the problem is underspecified?
The original S0–S2 systems provide the no-retrieval, always-dense, and question-only
retrieval baselines. The research workflow benchmarks BM25, hybrid ProofWiki
retrieval, cross-encoder reranking, theorem retrieval, and query expansion. An
adaptive vote runs these methods in validation-ranked order and stops once two
answers agree or the remaining votes cannot change the winner. The experiments
use a frozen local Qwen3.5-4B Q4_K_M checkpoint and Math-Verify.

For a file-by-file explanation, the execution flow, and current commands for
running and extending benchmarks, read
[the code walkthrough and benchmark runbook](docs/code_walkthrough.md). This
guide describes the original CLI and launchers. For the retrieval study, router
training, final evaluation, and report commands, see the
[research runbook](docs/research_workflow.md).

## Retrieval methods

R0 is the reference condition. Qwen answers the question without searching
ProofWiki. R1–R6 use the same Qwen model to answer, with different ways of
finding and ranking ProofWiki evidence.

Consider the example question *“How many ways can eight people sit around a round table?”*

| Method | What it does | How it could handle the example |
| --- | --- | --- |
| **R1 · Dense retrieval** | Embeds the question with BGE and uses FAISS to find passages with similar meaning. | Could find *circular permutations* even though that phrase is absent from the question. |
| **R2 · BM25 keyword search** | Ranks the same passages by word overlap, accounting for term rarity, frequency, and passage length. | Could rank a passage highly because it contains terms such as *round* or *table*. |
| **R3 · Hybrid retrieval** | Runs dense and BM25 search, then merges their ranked lists with reciprocal rank fusion. | A relevant passage that ranks highly in both searches gets credit from both lists. |
| **R4 · Cross-encoder reranking** | Takes the top 20 candidates from R3 and uses a BGE cross-encoder to score each question–passage pair. | Could promote a passage that counts circular arrangements above a passage that merely mentions round tables. |
| **R5 · Theorem-level hybrid retrieval** | Runs dense and BM25 search over whole theorem statements. The sweep leaves optional proof attachments disabled. | Could give Qwen the complete rule for counting arrangements up to rotation. |
| **R6 · Query expansion** | Makes an extra Qwen call to generate a second search query, searches with both queries, and fuses the rankings. It uses the best hybrid method on validation, which was R5 in this sweep. | Could search for *circular permutations of distinct people up to rotation* alongside the original question. |

## Results

The R0–R6 sweep is complete on 150 Hendrycks validation questions, 1,118
Hendrycks internal-test questions, and 500 MATH-500 questions. Accuracy counts
confirmed correct answers over all questions, including ungraded attempts.

| Sweep condition | Hendrycks internal test | MATH-500 |
| --- | ---: | ---: |
| R0 no retrieval | 88.82% | 89.00% |
| Best single retrieval method | 89.27% (BM25) | 91.60% (hybrid) |
| Full six-method vote, validation-ranked replay | 93.74% | 95.60% |
| Live adaptive vote | **92.58%** | **94.80%** |

The live vote solved **474/500** MATH-500 questions, up from **445/500** for R0
(**+5.8 percentage points**, paired 95% bootstrap interval **+3.6 to +8.2**).
It averaged **2.18 voter passes** and **5,843 tokens** per question. That is
**60.3% fewer tokens** than the summed cost of the validation-ranked six-method
replay, which scored 95.60%. The single-pass R0 baseline averaged 1,501 tokens
and 13.7 seconds per question. The live vote averaged 40.5 seconds.

On the Hendrycks internal test the live vote solved **1,035/1,118**, up from
993 for R0 (**+3.8 points**, 68 gained and 26 lost).

Studies after the live vote found nothing that beats it:

- **Follow-ups.** A verifier, a symbolic fallback, and self-consistency each lost
  more MATH-500 questions than they gained.
- **Router studies.** Question-only routers cannot tell when retrieval will help.
  Routers on TF-IDF features and on frozen BGE embeddings score within 0.2 points
  of each other for every retrieval method and for the vote. Every router stays
  near chance at spotting the questions where retrieval helps (AUROC 0.50–0.59).
- **Parallel answering.** Answering four questions at once per GPU server was 1.7–2.0×
  faster but changed answers, cutting accuracy by 2–5 points, so it was not used.

See the [full benchmark results](docs/research_workflow.md#benchmark-results)
for all seven retrieval conditions, the other vote orders, token and latency
costs, the follow-ups, error analysis, and router studies, and saved artifact
locations. The results notebook source,
[`notebooks/final_results.py`](notebooks/final_results.py), rebuilds every table
from saved outputs.

### Original no-retrieval and dense baselines

These earlier S0/S1 comparisons use separate prompts and generation settings
from the sweep. The counts come from the original `evaluation.jsonl` files.

| Dataset | Output budget | S0 correct | S1 correct | S0 ungraded | S1 ungraded |
| --- | --- | ---: | ---: | ---: | ---: |
| Hendrycks internal test | 2,048 tokens | 891/1,118 | 856/1,118 | 156 | 210 |
| Hendrycks internal test | Uncapped | 992/1,118 | 1,011/1,118 | 15 | 12 |
| MATH-500 | 2,048 tokens | 401/500 | 398/500 | 65 | 79 |
| MATH-500 | Uncapped | 451/500 | 456/500 | 5 | 3 |

The uncapped internal-test condition was added after observing truncation in the
capped run. With uncapped generation, topic-filtered reranking scored 91.00%
on MATH-500 and used 1,795 mean tokens per question. Dense retrieval scored
91.20% and used 2,776 mean tokens. See the
[generation-budget and relevance results](docs/research_workflow.md#generation-budgets-and-topic-filtered-retrieval).

## Reproduce the original Qwen no-retrieval runs

In your existing GPU terminal, using the same window:

```bash
conda activate finalProject
cd "$HOME/592finalProject"
bash scripts/run_no_rag.sh internal-test
```

This selects `configs/no_rag_internal_test.yaml`: all 1,118 internal-test
questions, Qwen Q4_K_M, 2,048 output tokens, seed 592, and live S0 generation with
zero retrieval. Results are saved in `artifacts/runs/qwen-s0-internal-test/`.
The script loads CUDA 12.8.2 and reuses the existing compiled backend. It does not
download anything, train a model, or build an index.

Repeating the command resumes saved answers instead of overwriting them.
Once all selected answers are saved, repeating it returns without loading a
model. A run-directory lock prevents two writers from using the same output.
Resume checks configuration/data provenance, grader dependency versions, and
solver identity. Per-session backend/load/warmup records remain available.
The backend version identity uses only the version and compiler/build lines;
CUDA discovery messages from `--version` are retained as session diagnostics.
If an identity check fails, the error lists changed fields and the session's
backend file is saved for inspection. Existing answers remain intact.

An allocated job may end before all questions finish. To stop cleanly between
answers after a chosen session budget, use:

```bash
bash scripts/run_no_rag.sh internal-test --time-budget-minutes 50
```

It completes the current answer, writes a `partial` manifest, and exits. Run the
same command in a later GPU allocation to continue. For batch execution, pass
`bash scripts/run_no_rag.sh internal-test --time-budget-minutes 50` to
`slurm/run.sbatch` with your account and GPU partition. Export
`LLM_PROJECT="$PWD"` from the checkout before submitting.

After execution, rebuild the results notebook:

```bash
python -m math_rag notebook --execute
```

Open `notebooks/final_results.ipynb` in your notebook editor with the
`finalProject` kernel. It is the single results notebook for the project: run
status, the R0–R6 sweep, the vote replays, the live adaptive vote, accuracy by
difficulty, the capped and uncapped S0/S1 runs, topic-filtered retrieval, and
the pilots. It reads saved result files only. It never runs inference, regrades
answers, tunes settings, downloads data, or trains a model. A run that is still
going is labeled partial. Its tables (CSV) and figures (PNG/SVG) are also saved in
`artifacts/analysis/final/`.

Notebook/plot dependencies are the optional `analysis` extra. If they are absent,
install them in the activated environment when you choose to:

```bash
python -m pip install -e '.[analysis]'
```

`notebooks/final_results.py` is the notebook's source template. Rebuilding
replaces its code cells and outputs from that template. The builder executes the
plain Python analysis cells in-process and captures their real text, tables, and
image outputs; it does not start a notebook kernel, server, or background watcher.

### Uncapped variant (separate run)

The 2,048-token run above left 155 of 1,118 answers ungraded because they were
truncated mid-solution. A second run with no output-token cap (generation stops
when the model finishes or the 32,768-token context fills) is kept fully separate:

```bash
bash scripts/run_no_rag.sh internal-test --uncapped
python -m math_rag notebook --execute
```

| | Capped (original) | Uncapped |
| --- | --- | --- |
| Config | `configs/no_rag_internal_test.yaml` | `configs/no_rag_internal_test_uncapped.yaml` |
| Run | `artifacts/runs/qwen-s0-internal-test/` | `artifacts/runs/qwen-s0-internal-test-uncapped/` |
| Results | `notebooks/final_results.ipynb`, section 7 | `notebooks/final_results.ipynb`, section 7 |

The uncapped condition was chosen after seeing internal-test truncation; report
it as a post-hoc variant alongside the original, not as a replacement.

Treat this internal split as evaluation: keep prompts, decoding, grading, and
future S1/S2 comparisons fixed. MATH-500 has a separate explicit held-out
evaluation launcher; choose its condition before inspecting its results. Do not tune using the
notebook's internal-test performance.

## Start here: download the datasets only

Run these commands yourself when ready:

```bash
conda activate finalProject
cd "$HOME/592finalProject"
python -m math_rag download --config configs/default.yaml
```

The downloader requires `huggingface_hub` and `PyYAML`. If either is missing,
install just those packages in the activated environment:

```bash
python -m pip install huggingface_hub PyYAML
```

To download one source at a time:

```bash
python -m math_rag download --config configs/default.yaml --source hendrycks
python -m math_rag download --config configs/default.yaml --source math500
python -m math_rag download --config configs/default.yaml --source proofwiki
```

Sources:

| Key | Hugging Face dataset | Role |
| --- | --- | --- |
| hendrycks | PrimeIntellect/Hendrycks-Math | Development questions |
| math500 | HuggingFaceH4/MATH-500 | Held-out benchmark; overlap audit first |
| proofwiki | avewright/proofwiki-math | Retrieval corpus |

Downloads live under `data/raw/SOURCE/COMMIT_SHA/`. The downloader pins each
repository revision before transferring files and records filenames, local
SHA-256 hashes, sizes, and errors in `data/manifests/downloads.json`. It downloads
supported data files and the dataset card; it does not execute remote dataset
scripts. Hugging Face handles partial downloads in local temporary files.
Rerun the same command to resume. A completed download is rehashed and reused.
An existing file that fails the recorded checksum is preserved for inspection.

If a source requires authentication, use `hf auth login` interactively and
complete the source's access requirements. Do not put tokens in source code.
The research runbook documents separate local imports for GSM8K and SUM.

## Install research dependencies when ready

Use the existing environment, not a new environment or the Conda base:

```bash
conda activate finalProject
cd "$HOME/592finalProject"
python -m pip install -e '.[dev,retrieval,analysis]'
python -m pytest
python -m math_rag smoke --config configs/smoke.yaml
python -m pip freeze > configs/environment.lock.txt
```

Dependency lower bounds are declared in `pyproject.toml`; an exact lock is not
provided because installation has not been tested. Freeze versions after a
successful installation and fixture run. Python 3.11+ is supported by the source;
the existing environment's interpreter will be used. Real inference uses a
separate llama.cpp CUDA executable, not a Transformers checkpoint download.

The fixture workflow uses ten synthetic addition questions, a toy tokenizer,
and deterministic hash embeddings. Every output is marked `measurement_mode:
fixture`; those results are not benchmark evidence. It needs no model weights,
GPU, or network access once Python dependencies are installed.

If answer-equivalence tests return `correct: null`, run the local grader
diagnostic before preparing baseline jobs:

```bash
python -m math_rag check-grader
```

It prints the active interpreter, Conda prefix, parser dependency versions, and
the full error for decimal, LaTeX, symbolic, and wrong-answer comparisons. A
missing Math-Verify/ANTLR installation can be addressed in `finalProject` with:

```bash
python -m pip install 'math-verify[antlr4_13_2]'
python -m pytest tests/test_answers.py -q
```

Research runs now perform a small grader preflight before loading models, so
an unavailable parser cannot quietly turn an entire experiment into ungraded
rows. Parser and verifier errors retain their original exception details and
remain ungraded instead of becoming incorrect-answer labels.

## Prepare data and prevent leakage

Preparation reads only the verified local downloads. It inspects actual fields
and split schemas and saves normalized JSONL records and schema/count reports.
Current source field aliases include question/problem, answer/gold_answer,
statement/theorem/problem/question, and proof/solution/answer. An unsupported
schema fails visibly and must be inspected; no substitute production data is used.

For Great Lakes, submit preprocessing to a compute allocation:

```bash
mkdir -p logs
my_accounts
sacctmgr -nP show associations where user="$USER" format=Cluster,Account,Partition,QOS
sinfo -o '%P %a %l %D %G'
export GL_ACCOUNT="YOUR_VALID_ACCOUNT"
export GL_CPU_PARTITION="YOUR_ALLOWED_CPU_PARTITION"
export LLM_PROJECT="$PWD"
sbatch --account="$GL_ACCOUNT" --partition="$GL_CPU_PARTITION" --gres=none slurm/run.sbatch \
  python -m math_rag prepare --config configs/default.yaml
```

Run scheduler lookups once, not in polling loops. Account/partition values above
are intentionally placeholders, because allocation access has not been verified.

Outputs:

```text
data/processed/hendrycks.jsonl
data/processed/math500.jsonl
data/processed/proofwiki.jsonl
data/splits/train.jsonl
data/splits/validation.jsonl
data/splits/internal_test.jsonl
data/splits/pilot.jsonl
data/splits/math500.jsonl
data/manifests/prepared.json
reports/overlap.json
```

Question normalization applies Unicode NFKC, whitespace normalization, and
removes selected LaTeX spacing/layout commands. It preserves variable case and
mathematical symbols. Exact normalized overlaps with MATH-500 are removed.
RapidFuzz ratio candidates at the fixed default threshold of 96 are quarantined
pending manual review; they are not automatically declared equivalent. The
overlap report records questions, matches, and scores. Candidate release after
manual review is not automated in this initial implementation.

Canonical duplicate groups receive seeded 70/15/15 train/validation/internal-test
assignments with seed 592. One representative per group is retained and all group
IDs are recorded. Splits are not stratified. The 50-question pilot is a subset of
training, not an independent test set. Missing answers are excluded with reasons;
diagram-dependent questions are flagged, not silently removed. Record all such
counts when interpreting results.

ProofWiki statements are deduplicated, and exact full-statement overlaps with
MATH-500 are excluded from the corpus. This is an obvious-duplication audit, not
a guarantee that all paraphrased benchmark contamination has been found.

## Reuse existing model weights

```bash
export MODEL_STORE_ROOT="$HOME/models"
python -m math_rag register-models --config configs/default.yaml
```

The registration command reads the existing GGUF files and Hugging Face local
download metadata, checks file size/header, computes SHA-256, and records them in
`$MODEL_STORE_ROOT/manifests/models.json`. It never downloads or alters weights.
If revision metadata is missing, inspect the source before explicitly registering
one model with `--model qwen --revision FULL_COMMIT_SHA` (or llama/phi). An
explicit revision with no upstream checksum is identified as local-only checksum
provenance; do not present that as independent upstream authenticity verification.

Expected local files:

```text
$MODEL_STORE_ROOT/llm/Qwen3.5-4B/Qwen3.5-4B-Q4_K_M.gguf
$MODEL_STORE_ROOT/llm/Llama-3.2-3B-Instruct/Llama-3.2-3B-Instruct-Q4_K_M.gguf
$MODEL_STORE_ROOT/llm/Phi-4-mini-reasoning/Phi-4-mini-reasoning-Q4_K_M.gguf
```

Future code can call `math_rag.registry.get_model_path("qwen")`. Model initialization
requires a verified registry entry and checks its checksum again. Keep a single
copy shared by all baselines. Authorized Turbo storage can replace the default
through `MODEL_STORE_ROOT`; register the paths for that store. `/scratch` is not
the persistent model store.

## Configure llama.cpp with CUDA

Reuse a suitable existing `llama-server` via `LLAMA_SERVER` if available. Otherwise,
explicitly fetch pinned source on a network-enabled login/transfer node:

```bash
mkdir -p "$HOME/.local/src"
git clone --depth 1 --branch b9148 https://github.com/ggml-org/llama.cpp.git \
  "$HOME/.local/src/llama.cpp-b9148"
```

The chosen release includes Qwen3.5 support. Compatibility with all three exact
files is still unverified. The setup script never downloads source automatically.
Install CMake/Ninja into `finalProject` if needed before submitting a build.

```bash
module spider cuda/12.8.2
export CUDA_MODULE="cuda/12.8.2"       # select a module compatible with the node/driver
export GL_GPU_PARTITION="YOUR_ALLOWED_GPU_PARTITION"
export LLM_PROJECT="$PWD"
sbatch --account="$GL_ACCOUNT" --partition="$GL_GPU_PARTITION" slurm/run.sbatch bash scripts/setup_inference.sh
```

Use any compiler prerequisite reported by the module system. The script compiles
only inside a Slurm GPU allocation with `GGML_CUDA=ON`, disables host-specific CPU
instructions, and targets NVIDIA compute capabilities 70/75/80/86/89/90. GPUs
outside that list require an explicitly adapted build. No sudo is needed.

For an allocated V100, use CUDA 12.8 and set
`export LLAMA_CUDA_ARCHITECTURES=70` before building to target that GPU only.
CUDA 13 dropped compilation support for Volta. The CUDA version shown by
`nvidia-smi` describes driver capability; load a compatible CUDA toolkit module
and inspect `nvcc --version` to confirm the actual compiler version. A build
targeted only at V100 must be rebuilt for a different GPU architecture.

If the final link step fails with `undefined reference to std::filesystem` while
using GNU C++ 8.x (the observed system compiler is 8.5.0), add its separate
filesystem library and rerun in the same GPU allocation:

```bash
export LLAMA_CXX_STANDARD_LIBRARIES="-lstdc++fs"
bash scripts/setup_inference.sh
```

The setup script passes this explicit toolchain setting through
`CMAKE_CXX_STANDARD_LIBRARIES`. It fixes the library order at the end of the link
command. Keep the existing build directory: Ninja can reuse the compiled CPU
and CUDA objects and repeat the affected link steps. The link setting remains
in that build's CMake cache. A new build directory with GCC 8 needs the setting
again. GCC 9+ no longer requires this separate library for standard filesystem.

After the build:

```bash
export LLAMA_SERVER="$HOME/.local/src/llama.cpp-b9148/build/bin/llama-server"
```

Each real solver checks Slurm GPU visibility, starts a loopback-only authenticated
server, requires a chat template and full CUDA layer-offload evidence, performs
a separately timed one-token warmup, and closes the server on completion/error.
There is no CPU fallback. If a backend version changes its log/API format, inspect
the saved server log before adapting validation. Qwen thinking is explicitly
disabled by default; Phi retains intrinsic reasoning. Settings are recorded.

## Build and inspect ProofWiki retrieval

First explicitly download the embedding model; inference/index loading is local-only:

```bash
python -m math_rag download-embedding --config configs/default.yaml
sbatch --account="$GL_ACCOUNT" --partition="$GL_GPU_PARTITION" slurm/run.sbatch \
  python -m math_rag index --config configs/pilot.yaml
sbatch --account="$GL_ACCOUNT" --partition="$GL_GPU_PARTITION" slurm/run.sbatch \
  python -m math_rag inspect-retrieval --config configs/pilot.yaml --limit 10
```

The embedding download lives under `$MODEL_STORE_ROOT/embeddings/` and has a pinned
revision and hashes. Real encoders are frozen and run on the allocated GPU by
default. The index is FAISS IndexFlatIP over L2-normalized embeddings. Chunks use
384 embedding-token windows including metadata, with 50-token overlap and stable
IDs. Proof and statement chunks are separate. Missing titles/URLs remain explicit;
no source URL is invented. The default query prefix follows the BGE retrieval
format. Inspect `reports/retrieval-inspection/matches.jsonl` before the pilot.

Index manifests contain corpus/encoder/chunking provenance and file checksums.
Changed settings require a new `retrieval.index_dir`. Query encoding uses the same
frozen encoder and normalization; query text beyond encoder limits follows its
documented truncation behavior. Top-k is fixed at four for the initial condition.

## Run GPU baselines

Start with Qwen and ten training questions:

```bash
sbatch --account="$GL_ACCOUNT" --partition="$GL_GPU_PARTITION" slurm/run.sbatch \
  python -m math_rag run --config configs/pilot.yaml --system S0 --limit 10 \
  --output-dir artifacts/runs/qwen-s0-smoke
```

Then run both branches on the identical 50-question training pilot:

```bash
sbatch --account="$GL_ACCOUNT" --partition="$GL_GPU_PARTITION" slurm/run.sbatch \
  python -m math_rag paired --config configs/pilot.yaml \
  --output-dir artifacts/runs/qwen-paired-pilot
```

Inspect `manifest.json`, `runtime.jsonl`, `evaluation.jsonl`, and
`labels/summary.json` in the run directory. The summary retains both-correct,
RAG-fix, RAG-harm, and both-wrong transitions, plus exclusion reasons. No observed
benefit is assumed. Unsupported scoring and truncated generations are ungraded
and excluded from verified router targets, not silently labeled negative.

Run Llama and Phi as separate jobs by adding `--model llama` or `--model phi` and
choosing distinct output directories. Compare all systems within the same frozen
model condition. Do not mix solver-specific labels when fitting a router.

Runs are resumable with the same command and `--resume`. Matching generation
caches are immutable; model/source/prompt/generation/index changes create a new
key. Use `--live` for latency experiments: it forces actual generation while
preserving any older cache entry. Replayed timings are explicitly separated from
live timings. Source/configuration mismatches are rejected.

Interactive runs print startup stages for grading checks, checkpoint hashing,
server launch, CUDA offload verification, and warmup. The backend log path is
printed before model startup. A tqdm bar then counts completed answers (one per
question/system pair), with elapsed time and an estimated remaining time after
completed answers become available. It advances after generation, persistence,
and grading; it does not stream individual generated tokens. Resumed runs begin
at the number of already saved question/system pairs. Each completed answer
also prints its output-token count, per-question elapsed time, and runtime error
status. Noninteractive Slurm logs keep the startup and answer lines without
terminal redraws. Display updates occur outside the recorded per-question
pipeline timing. Changes to display code apply to the next Python process, not
an already running experiment.

`error=None` means no runtime exception occurred; it does not guarantee a parsed
or correct answer. A `finish=length` response exhausted its output-token budget.
Its incomplete answer remains ungraded. Terminal output now includes the stop
reason and parse status, and completed-run manifests count runtime errors, parse
failures, and truncated generations separately.

The initial 10-question Qwen S0 run saved in `artifacts/runs/qwen-s0-smoke` used
2,048 output tokens. If investigating output truncation on development questions,
the separate `configs/pilot-long.yaml` configuration allows 4,096 output tokens:

```bash
python -m math_rag run --config configs/pilot-long.yaml --system S0 \
  --limit 10 --live --output-dir artifacts/runs/qwen-s0-smoke-4096
```

Use a new output directory because this is a different experimental configuration.
The earlier outputs remain intact. `--resume` skips saved question/system pairs;
it does not regenerate truncated answers in a completed run. More tokens do not
guarantee a correct or completed answer. All compared branches must use the same
chosen budget, and decisions about that budget must use development data only.

## Train the question-only router (S2)

Only expand after the small pilot passes software, retrieval, parsing, and
label-feasibility checks. Example training/validation generation commands:

```bash
sbatch --account="$GL_ACCOUNT" --partition="$GL_GPU_PARTITION" slurm/run.sbatch \
  python -m math_rag paired --config configs/full.yaml \
  --output-dir artifacts/runs/qwen-train
sbatch --account="$GL_ACCOUNT" --partition="$GL_GPU_PARTITION" slurm/run.sbatch \
  python -m math_rag paired --config configs/full.yaml \
  --records data/splits/validation.jsonl --limit 200 \
  --output-dir artifacts/runs/qwen-validation
```

Then, in an appropriate CPU compute allocation:

```bash
python -m math_rag train-router --config configs/pilot.yaml \
  --train-labels artifacts/runs/qwen-train/labels/labels.jsonl \
  --validation-labels artifacts/runs/qwen-validation/labels/labels.jsonl
```

Question-only features are computed before generation. They include text length,
numeric/operator/LaTeX counts, and lexical domain markers. Gold difficulty,
subject, answers, correctness, and alternate generations never enter features.
The pipeline uses imputation, scaling, and balanced logistic regression. It refuses
to fit with too few positives/negatives or without validation positives.

The explicit default threshold-selection utility is validation branch accuracy
minus `retrieval_cost_penalty * retrieval_rate`, with the penalty initially zero.
Ties prefer lower retrieval rates, then lower C. This is configurable and must be
agreed/frozen for evaluation; it is not an observed performance claim. The artifact
stores the complete fitted pipeline, threshold, feature schema, and label/model/
index provenance; the validation sidecar records all candidate operating points.

```bash
sbatch --account="$GL_ACCOUNT" --partition="$GL_GPU_PARTITION" slurm/run.sbatch \
  python -m math_rag run --config configs/pilot.yaml --system S2 \
  --records data/splits/internal_test.jsonl --limit 100 --live \
  --output-dir artifacts/runs/qwen-s2-internal-test
```

S2 executes one selected solver generation. It does not generate a base answer
before routing or inspect the other branch. Embedding/index and model loading
are initialization costs; per-question embedding/search cost is incurred and
recorded only when retrieval is selected.

## Evaluation handoff

```bash
python -m math_rag export --config configs/default.yaml --run-dir artifacts/runs/qwen-paired-pilot \
  --output-dir artifacts/evaluation/qwen-pilot
```

This joins existing runtime/scoring records into JSONL, CSV, and Parquet. It does
not recompute correctness or choose evaluation definitions. See
`docs/code_walkthrough.md` for fields and timing conventions. The exports support
analysis of accuracy, latency, token consumption, retrieval rate, and failures,
with unsupported scoring and exclusions recorded explicitly.

Freeze code, checkpoints, prompts, settings, index, router, and threshold before
final MATH-500 evaluation. Only then explicitly enable a single-system final run:

```bash
sbatch --account="$GL_ACCOUNT" --partition="$GL_GPU_PARTITION" slurm/run.sbatch \
  python -m math_rag run --config configs/pilot.yaml --system S0 \
  --records data/splits/math500.jsonl --limit 500 --allow-heldout --live \
  --output-dir artifacts/runs/qwen-s0-math500-final
```

The explicit held-out flag is an operational guard, not automated proof that a
research configuration has been frozen. Do not use results to change settings.
The research workflow adds a matched random control, confidence-based policies,
and GSM8K evaluation.

## Relevant sources

- https://huggingface.co/datasets/PrimeIntellect/Hendrycks-Math
- https://huggingface.co/datasets/HuggingFaceH4/MATH-500
- https://huggingface.co/datasets/avewright/proofwiki-math
- https://huggingface.co/docs/huggingface_hub/guides/download
- https://github.com/ggml-org/llama.cpp/releases/tag/b9148
- https://github.com/ggml-org/llama.cpp/tree/master/tools/server
- https://github.com/huggingface/Math-Verify
