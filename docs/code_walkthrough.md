# Code walkthrough and benchmark runbook

This guide describes the source currently in this repository and the commands
to reproduce or extend the experiments. Run commands from the repository root.
The [research workflow](research_workflow.md#benchmark-results) records the
completed benchmark results and the local artifacts behind each table.

## Contents

- [What the experiment measures](#what-the-experiment-measures)
- [How an answer moves through the code](#how-an-answer-moves-through-the-code)
- [Source file reference](#source-file-reference)
- [Environment and local files](#environment-and-local-files)
- [Prepare datasets and model weights](#prepare-datasets-and-model-weights)
- [Run the existing No-RAG benchmarks](#run-the-existing-no-rag-benchmarks)
- [Resume runs and inspect outputs](#resume-runs-and-inspect-outputs)
- [Analyze and audit saved results](#analyze-and-audit-saved-results)
- [Run retrieval and adaptive benchmarks](#run-retrieval-and-adaptive-benchmarks)
- [Add a future benchmark](#add-a-future-benchmark)
- [Checks and troubleshooting](#checks-and-troubleshooting)

## What the experiment measures

The project asks when retrieval helps a frozen local math solver. It compares:

| System | Work done for each question | Prerequisites |
| --- | --- | --- |
| S0 | Generate one answer without retrieval | Registered GGUF model and CUDA backend |
| S1 | Retrieve ProofWiki passages, then generate one answer | S0 prerequisites plus embedding model and index |
| S2 | Use question features to choose S0 or S1 before generation | S1 prerequisites plus a fitted router |

S2 generates once through its selected branch. It does not generate both answers
and choose the better one. Gold answers are used afterward for evaluation;
they are not inputs to prompts or router features. Only the small logistic
router is trained; solver and embedding weights remain frozen.

There are four distinct data roles: training (including the training pilot),
validation, internal test, and held-out MATH-500. Select prompts, budgets, and
router settings on development data, then freeze them before evaluation. Report
internal-test and MATH-500 results separately. Fixture runs test the plumbing;
their accuracy, timing, and token counts are synthetic.

The retrieval sweep compares seven single-method conditions, R0 through R6.
The adaptive vote is a separate system that can generate several answers for one
question. It compares answers by normalized exact match and mathematical
equivalence, and uses vote agreement to stop early. See the
[live adaptive vote results](research_workflow.md#live-adaptive-voting).

## How an answer moves through the code

```text
python -m math_rag run
  -> cli.py: parse arguments and apply explicit overrides
  -> config.py: load YAML and recursively merge its extends parent
  -> experiment.py: lock output, load questions, validate resume provenance
  -> answers.py: check the grader before loading the model
  -> solver.py: verify registered weights, start CUDA server, warm up
  -> retrieval.py / router.py: load only when S1 or S2 needs them
  -> pipeline.py: choose route, retrieve if selected, build prompt, generate
  -> answers.py: extract the final answer
  -> experiment.py: append runtime row, grade, append evaluation row
  -> experiment.py: update manifest and close the owned model server
```

`--live` bypasses generation-cache reads. Generated answers can still populate
the cache. Without `--live`, compatible entries may be replayed and are marked
as replay; replay timing is not a fresh inference measurement.

## Source file reference

Paths below are relative to the repository root. The tables highlight the
benchmark, retrieval, grading, and reporting entry points.

### Entry points, settings, and records

| File | Responsibilities and useful entry points |
| --- | --- |
| `src/math_rag/__init__.py` | Package marker. |
| `src/math_rag/__main__.py` | Calls `cli.main()` for `python -m math_rag`. |
| `src/math_rag/cli.py` | `build_parser()` defines data, model, experiment, router, export, notebook, and audit commands. `main()` dispatches them and applies CLI overrides. |
| `src/math_rag/config.py` | `load_config()` resolves `extends` relative to the child file and merges nested dictionaries. `project_path()` resolves project-relative paths. `LLM_PROJECT` overrides the source-derived project root. |
| `src/math_rag/schemas.py` | `ProblemRecord` describes questions and provenance; `GenerationRecord` holds output, usage, timing, and stop reason; `MathSolver` defines the backend interface. |
| `src/math_rag/io.py` | Stable serialization and hashing; atomic replacement writes; JSON/JSONL reads and writes; append-and-sync result saving; exclusive output locks. |
| `pyproject.toml` | Package metadata, Python requirement, dependencies, optional `dev`, `analysis`, and `retrieval` extras, console entry point, and pytest configuration. |
| `Makefile` | Shortcuts for help, tests, fixture smoke, download, preparation, and notebook generation. `CONFIG` and `PYTHON` can be overridden. |
| `.gitignore` | Excludes local configs, JSON formats, model/data/output stores, generated notebooks, environments, and caches from normal Git staging. |

### Data and model preparation

| File | Responsibilities and useful entry points |
| --- | --- |
| `src/math_rag/download.py` | Explicit downloads with revision pinning, per-file hashes, manifest locks, and verification/reuse. `download_datasets()`, `download_model()`, and `download_embedding()` fetch their respective resources. Existing damaged files are preserved for inspection. |
| `src/math_rag/registry.py` | `MODELS` maps `qwen`, `llama`, and `phi` to GGUF locations. `register_models()` records existing files; `verified_entry()` rechecks size and checksum before inference. `MODEL_STORE_ROOT` defaults to `~/models`. |
| `src/math_rag/data.py` | `normalize_problem()` maps source fields into question records; `normalize_document()` maps corpus records. `prepare_data()` verifies downloads, audits overlap, produces splits and reports. `load_problems()` checks IDs and question hashes. |
| `src/math_rag/dedup.py` | Canonical question normalization and hashing, exact/near overlap auditing, and seeded grouped splitting. Near-duplicate candidates are quarantined rather than automatically accepted as independent questions. |

`prepare_data()` currently expects Hendrycks training data, the MATH-500 test
split, and ProofWiki. It creates train/validation/internal-test splits from
the filtered Hendrycks pool, a pilot subset of training, and a separate MATH-500
file. Its corpus filter removes exact statement matches to held-out questions;
this is not a guarantee against every possible semantic overlap.

### Generation, retrieval, routing, and measurement

| File | Responsibilities and useful entry points |
| --- | --- |
| `src/math_rag/experiment.py` | `run_experiment()` locks the run. `_run_experiment()` validates saved provenance, skips saved attempts, initializes backends, saves answers and scores incrementally, and records sessions/status. `evaluate()` keeps failures/truncations ungraded. `export_evaluation()` joins original runtime and scoring rows. |
| `src/math_rag/pipeline.py` | `ExperimentPipeline.answer()` implements S0/S1/S2, enforces router provenance, builds prompts, reads/writes generation caches, extracts answers, and records timing, usage, retrieval, route, and errors. |
| `src/math_rag/prompts.py` | `build_prompt()` formats the target problem, optional reference material, and final-answer contract. Change its prompt version when changing the contract. |
| `src/math_rag/solver.py` | `LlamaCppMathSolver` owns an authenticated loopback server, requires a Slurm allocation and full GPU layer offload, records model/backend identity, counts real tokens, and closes its process. `LLAMA_PARALLEL` sets how many questions one server answers at once (default 1); batched answers can differ from one-at-a-time answers, so keep 1 for accuracy runs. `FakeMathSolver` supports fixture-only arithmetic. |
| `src/math_rag/retrieval.py` | `make_chunks()` creates overlapping token windows for statements and proofs. `build_index()` freezes corpus/encoder identity and checksums. `Retriever.search()` performs normalized embedding similarity search and records embedding/search time. Real retrieval uses a frozen SentenceTransformer and FAISS; fixtures use hash vectors and NumPy. |
| `src/math_rag/retrieval_methods.py` | Builds sparse and hybrid rankings, applies cross-encoder reranking, and packs evidence by theorem and token budget. |
| `src/math_rag/instrumentation.py` | `GenerationCache` keys generations by question, model, decoding, prompt, and retrieval provenance and verifies cached content. |
| `src/math_rag/question_features.py` | Fixed question-only counts of text length, numbers, operators, LaTeX, and domain words; `FEATURE_NAMES` fixes vector ordering and `FEATURE_VERSION` identifies the schema. |
| `src/math_rag/labels.py` | `create_labels()` joins matched S0/S1 development answers, excludes uncertain/incomplete cases, and retains all correctness transitions. A positive means S0 wrong and S1 correct. Held-out/test labels cannot be used for fitting. |
| `src/math_rag/router.py` | `train_router()` fits a logistic regression on training labels over one question representation (`router.representation`: `counts`, `tfidf` or frozen-BGE `embedding`) and selects regularization/threshold on validation accuracy minus an optional retrieval penalty. `Router` loads the fitted pipeline and predicts retrieval-benefit probability. |

### Grading and analysis

| File | Responsibilities and useful entry points |
| --- | --- |
| `src/math_rag/answers.py` | Extracts `FINAL_ANSWER`, balanced LaTeX boxes, or `####` answers. Grading tries normalized exact equality and then Math-Verify equivalence. Missing, unsupported, or failed parsing stays ungraded. `check_grader()` diagnoses the active parser stack. |
| `src/math_rag/no_rag_analysis.py` | `load_no_rag_run()` validates standalone S0 results against original inputs. `summarize_rows()` separates completion, grading coverage, accuracy denominators, live latency, and usage. Other helpers produce difficulty summaries, figures, narrative, and exports. |
| `src/math_rag/research_report.py` | Joins matched attempts, separates token costs and live latency, and reports accuracy, retrieval transitions, and paired intervals. |
| `src/math_rag/research_sweep.py` | Runs frozen R0–R6 conditions and builds reports and vote replays from saved answers. |
| `src/math_rag/voting.py` | Groups equivalent final answers, breaks ties by voter order, and determines whether more votes are needed. |
| `src/math_rag/adaptive_vote.py` | Fits voter order and stopping rule on saved validation answers, runs live inference with per-call checkpoints, and summarizes paired accuracy and cost. |
| `src/math_rag/grading_audit.py` | `audit_grading()` writes every decision, all ungraded cases, and seeded samples of correct/incorrect cases to a separate review directory. Optional regrading never changes original experiment records. |
| `src/math_rag/notebook.py` | Builds `notebooks/final_results.ipynb` from its percent-cell Python template. `--execute` runs saved-result analysis in-process and captures outputs without starting a model or notebook server. |
| `notebooks/final_results.py` | Source of the single results notebook: run status, the R0–R6 sweep, vote replays, the live adaptive vote, accuracy by difficulty, generation budgets, topic-filtered retrieval, pilots, latency, follow-ups, error analysis, and the BGE vs TF-IDF router comparison. Exports tables and figures to `artifacts/analysis/final/`. |

### Studies after the live vote

| File | Responsibilities and useful entry points |
| --- | --- |
| `src/math_rag/vote_followup.py` | Runs the verifier, symbolic-fallback, and self-consistency follow-ups on the vote's saved answers, chooses their triggers on validation, and reports paired changes on MATH-500. |
| `src/math_rag/symbolic_fallback.py` | Asks Qwen for a small polynomial system, checks it without executing model code, and solves it with SymPy under a time limit. |
| `src/math_rag/error_audit_checks.py` | Recognizes five narrow question templates and answers them exactly in code, then replays them against the saved vote answers. |
| `src/math_rag/error_audit_pilot.py` | Plans, runs (`--cpu` supported), and reports the paired prompt pilot: worked-example retrieval and hand-written diagram descriptions. |
| `src/math_rag/router_study.py` | Router pilot: freezes 400 seeded training questions and the R0/R1 configs, pairs saved answers into labels with `paired()`, and fits and replays a router per representation with `evaluate_pairs()`. |
| `src/math_rag/router_full.py` | Full router study: shards every development question per method for Slurm, solves with resume and requeue, and evaluates one method's routers. An optional `solver.json` in the study selects the solver code and parallel slots. |
| `src/math_rag/router_cv.py` | Cross-validates counts, TF-IDF, BGE, and BGE word-average routers on saved answers for R1–R6 and the adaptive vote over all three splits; writes `summary.json`, `summary.md`, and out-of-fold probabilities. |
| `scripts/parallel_check.py` | Compares a parallel test run with saved one-at-a-time answers and writes the study's `solver.json` only if accuracy changes stay within the gate. |

### Launchers

| File | Behavior |
| --- | --- |
| `scripts/run_no_rag.sh` | Selects internal-test or MATH-500, optionally `--uncapped`, then runs S0 live with resume and a fixed output directory. Requires an existing Slurm GPU allocation. Loads `CUDA_MODULE` only if set and enables offline Hub/Transformers mode. |
| `scripts/setup_inference.sh` | Builds an already-present llama.cpp source tree if the server is absent, checks CUDA visibility, and prints versions. Requires a GPU allocation and toolkit; it does not fetch source. |
| `slurm/run.sbatch` | Generic one-node GPU job wrapper. Changes to `LLM_PROJECT`, optionally activates `CONDA_ENV` and loads `CUDA_MODULE`, then executes the supplied command with `srun`. Account/partition are supplied at submission. |
| `scripts/submit_research_sweep.sh` | Snapshots the source and submits the index preparation, validation, held-out R0–R6, and reporting jobs in dependency order. |
| `slurm/adaptive_vote.sbatch` | Runs a live adaptive vote over one split on an A40 using the saved validation policy. It requeues after checkpointing when the allocation approaches its limit. |
| `slurm/vote_followup.sbatch` | Runs a follow-up shard per array task on an A40, or summarizes a split. |
| `slurm/error_audit_pilot.sbatch` | Builds a CPU llama-server (`build`), then runs the prompt pilot shards on CPU (`--cpu`). |
| `slurm/router_study.sbatch` | Runs the router pilot's paired R0/R1 solves as an array, or `evaluate` on CPU. |
| `slurm/router_full.sbatch` | Solves one full-study batch per array task with checkpoint and requeue, or runs `evaluate`/`publish`. |
| `scripts/submit_full_router.sh` | Prepares the full router study and submits its solve and comparison jobs in dependency order, recording receipts in `jobs.tsv`. |
| `slurm/parallel_test.sbatch` | Answers saved test questions with parallel slots, then runs `scripts/parallel_check.py`. |
| `slurm/router_cv.sbatch` | Runs `router_cv` on a CPU node; the BGE encoder needs a Slurm allocation. |

### Tests

| File | What it checks |
| --- | --- |
| `tests/conftest.py` | Fixture config, questions, and temporary cache/index paths. |
| `tests/test_answers.py` | Extraction, exact/symbolic equivalence, and visible ungraded parser/verifier failures. |
| `tests/test_data.py` | Source schema mapping, overlap quarantine, deterministic grouped splits. |
| `tests/test_download.py` | Pinned download reuse, verification, corruption handling, and retryable metadata failures. |
| `tests/test_evaluation_additions.py` | Matched benchmark settings, notebook output separation, accuracy denominators, truncation, and audit preservation. |
| `tests/test_experiment.py` | End-to-end fixture workflow without network or real models, including parallel slots (same answers with the fake solver, error stops, and time budgets). |
| `tests/test_no_rag_analysis.py` | Saved-record validation, partial/missing results, denominators, usage, replay timing, and difficulty summaries. |
| `tests/test_no_rag_resume.py` | Complete/partial resume, session budgets, backend/grader consistency, output locking, and interrupted manifests. |
| `tests/test_pipeline.py` | S0 never retrieves; S1 retrieves/generates once; S2 takes one branch; usage/timing fields. |
| `tests/test_retrieval_cache.py` | Fixture index round trip and generation-cache integrity/config separation. |
| `tests/test_router_labels.py` | Correctness transitions, question-only features, router fitting for each representation, serialization, and minimum class support. |
| `tests/test_router_full.py` | How the full router study picks the solver code and parallel slots from `solver.json`. |
| `tests/test_solver_identity.py` | Stable backend build identity and capped/uncapped generation behavior. |

The local `tests/fixtures/problems.jsonl` and `documents.jsonl` contain synthetic
questions and documents. They are excluded from Git by the JSON rules, so a
fresh checkout needs these local fixtures restored before fixture tests/smoke.

## Environment and local files

Use the existing environment for this workspace:

```bash
cd "$HOME/592finalProject"
conda activate finalProject
export LLM_PROJECT="$PWD"
python --version
```

For a new environment/checkout, install the package and extras that you need:

```bash
python -m pip install -e '.[dev,analysis]'
# Add this extra when preparing/running S1 or S2:
python -m pip install -e '.[retrieval]'
python -m math_rag --help
python -m math_rag check-grader
```

Source requires Python 3.11 or newer; dependency wheels must also support the
chosen interpreter. This guide does not claim every dependency combination has
been tested. Editable installation provides both `math-rag` and
`python -m math_rag`.

YAML and JSON files intentionally remain local. A fresh clone does not contain
the experiment configs, prepared records, manifests, or JSONL test fixtures.
Restore them from your local research copy or recreate them before running.
Git ignore rules do not prevent the application from reading/writing them.
Data, checkpoints, indexes, caches, and result directories are also local.

For a fresh benchmark setup, create `configs/default.yaml` locally with this
baseline. This is a reference recipe, not the provenance of an existing run;
use an existing run's manifest when reproducing that run exactly.

```yaml
seed: 592
data:
  split: pilot
  records: data/splits/pilot.jsonl
  train_fraction: 0.70
  validation_fraction: 0.15
  pilot_size: 50
  near_duplicate_threshold: 96
  sources:
    hendrycks: PrimeIntellect/Hendrycks-Math
    math500: HuggingFaceH4/MATH-500
    proofwiki: avewright/proofwiki-math
model:
  backend: llama_cpp
  name: qwen
  context_size: 8192
  qwen_thinking: false
generation:
  max_tokens: 2048
  temperature: 0.0
  top_p: 1.0
  top_k: 0
  min_p: 0.0
  repeat_penalty: 1.0
retrieval:
  backend: sentence_transformers
  embedding_id: BAAI/bge-small-en-v1.5
  device: cuda
  index_dir: indexes/proofwiki
  top_k: 4
  chunk_tokens: 384
  chunk_overlap: 50
  batch_size: 32
  query_prefix: 'Represent this sentence for searching relevant passages: '
router:
  artifact: artifacts/routers/router.joblib
  feature_version: question-v1
  C_candidates: [0.1, 1.0, 10.0]
  min_positive_train: 5
  min_negative_train: 5
  retrieval_cost_penalty: 0.0
  threshold_rule: validation_accuracy_minus_retrieval_penalty
experiment:
  limit: 50
  cache_dir: artifacts/generations
  live: false
  allow_heldout: false
```

Other configs inherit it using `extends: default.yaml`. A pilot config can
contain only that line. `limit: null` selects every row; a number selects a
prefix, not a random sample. `max_tokens` limits output tokens per answer.

## Prepare datasets and model weights

These are explicit preparation commands. Use a network-enabled environment
for downloads, and an appropriate compute allocation for substantial data work.
Existing local prepared data and verified models can be reused.

```bash
python -m math_rag download --config configs/default.yaml
python -m math_rag prepare --config configs/default.yaml
python -m math_rag download-model --config configs/default.yaml --model qwen
```

For existing weights that are not yet registered:

```bash
export MODEL_STORE_ROOT="$HOME/models"
python -m math_rag register-models --config configs/default.yaml --model qwen
```

Registration needs a real 40-character source revision from prior registry/Hub
metadata or an explicit `--revision`. Retain those manifests: without them a
new download pins the revision available at download time and may differ from
an older experiment. Inspect `data/manifests/prepared.json` for actual split
sizes rather than assuming a fixed internal-test count.

Real inference also needs a CUDA-enabled `llama-server`. Reuse the verified
backend for existing runs; changing its bytes/build creates a different
identity. With an existing source tree and a suitable CUDA toolkit loaded,
build inside a GPU allocation if needed:

```bash
bash scripts/setup_inference.sh
export LLAMA_SERVER="$HOME/.local/src/llama.cpp-b9148/build/bin/llama-server"
```

`LLAMA_CPP_SOURCE` can select another existing source directory, and
`LLAMA_CUDA_ARCHITECTURES` controls compilation targets. Obtain missing source
separately before running the setup script. Select cluster modules using
`module avail` or `module spider`; the launchers do not select a module for you.

## Run the existing No-RAG benchmarks

These commands assume the local `no_rag_*.yaml` files and prepared records
already exist. A later section explains how to make a new condition from the
baseline. All inference commands below run inside a Slurm GPU allocation.

```bash
conda activate finalProject
cd "$HOME/592finalProject"
export LLM_PROJECT="$PWD"
# If needed, set CUDA_MODULE to your cluster's compatible toolkit module.
export LLAMA_SERVER="$HOME/.local/src/llama.cpp-b9148/build/bin/llama-server"

bash scripts/run_no_rag.sh internal-test --time-budget-minutes 50
```

Choose one condition at a time:

| Condition | Launcher arguments | Output under `artifacts/runs/` |
| --- | --- | --- |
| Internal test, capped | `internal-test` | `qwen-s0-internal-test` |
| Internal test, uncapped | `internal-test --uncapped` | `qwen-s0-internal-test-uncapped` |
| MATH-500, capped | `math500` | `qwen-s0-math500` |
| MATH-500, uncapped | `math500 --uncapped` | `qwen-s0-math500-uncapped` |

For example, after freezing the MATH-500 evaluation settings:

```bash
bash scripts/run_no_rag.sh math500 --time-budget-minutes 50
```

The capped configs use 2,048 output tokens and an 8,192-token context. The
uncapped configs set `max_tokens: null` and context size 32,768. Therefore this
comparison changes both the output cap and available context. Uncapped still
stops at model termination or backend/context limits; `finish_reason: length`
remains ungraded.

For batch execution, first activate the environment and export the variables
above. Create the log directory before submission:

```bash
mkdir -p logs
export CONDA_ENV=finalProject
# Set YOUR_ACCOUNT and YOUR_GPU_PARTITION to your actual allocation values.
sbatch --account="$YOUR_ACCOUNT" --partition="$YOUR_GPU_PARTITION" \
  slurm/run.sbatch bash scripts/run_no_rag.sh internal-test \
  --time-budget-minutes 50
```

The wrapper requests one GPU and one hour by default. A session budget is
checked between answers and includes initialization; the current answer can
run past the budget. Allow enough walltime margin, particularly for uncapped
answers. There is no automatic resubmission. Check scheduler state manually
at most once a minute; do not use polling loops or `watch` on this cluster.

## Resume runs and inspect outputs

Repeat the same launcher with the same configuration/output directory to
continue. The launcher already passes `--resume`. For direct CLI runs, add it:

```bash
python -m math_rag run --config configs/no_rag_internal_test.yaml \
  --system S0 --live --resume --time-budget-minutes 50 \
  --output-dir artifacts/runs/qwen-s0-internal-test
```

Resume skips every saved attempt, including failed or truncated attempts; it
does not silently regenerate failures. It checks configuration/data hashes,
grader package versions, saved record provenance, and the model/backend
identity before appending new answers. A fully saved run can finalize its
manifest without loading a model. One lock prevents concurrent writers.

Changing the selected limit, records, decoding, context, model, or other
configuration requires a separate run directory. The time budget is a
per-session setting and can change during resume. Preserve failed runs when
starting a corrected condition.

| Run file | Contents |
| --- | --- |
| `manifest.json` | Effective configuration, run/data identity, expected/completed counts, environment, sessions, and status (`initializing`, `partial`, `completed`, `failed`). |
| `runtime.jsonl` | One row per saved question/system attempt: raw/parsed answer, route, prompt/model/config hashes, tokens, timings, stop reason, cache state, and errors. |
| `evaluation.jsonl` | Original grading result for each runtime row, gold answer, and scoring success/error. |
| `backend.json` | Initial solver/backend identity, load/warmup times, and GPU information. |
| `backend-session-NNN.json` | Backend record for each initialized session, including diagnostic version output. |

Backend server logs are saved separately under `artifacts/backend/<job-id>/`.
These generated JSON files remain local under the current Git rules.

## Analyze and audit saved results

The [benchmark results](research_workflow.md#benchmark-results) give the scores
for all retrieval conditions and identify the matching report directories. The
results notebook gathers every reported metric. Its command reads existing results
and does not run inference:

```bash
python -m math_rag notebook --execute
```

It writes `notebooks/final_results.ipynb` and exports its tables and figures to
`artifacts/analysis/final/`. Keep the local configs, original question files, and
saved run directories available.
The validators recheck their provenance.

For a standalone S0 grading review:

```bash
python -m math_rag audit \
  --run-dir artifacts/runs/qwen-s0-math500 --sample-size 25
```

This creates a separate timestamped review directory containing `review.csv`,
decisions, summary, and provenance. It includes all ungraded cases and up to
25 sampled correct and 25 sampled incorrect cases. `--regrade` compares the
current extractor/verifier with saved decisions in separate audit files; it is
a reproducibility check, not an independent mathematical judge.

For any system, export the joined original records:

```bash
python -m math_rag export --config configs/default.yaml \
  --run-dir artifacts/runs/qwen-s0-math500 \
  --output-dir artifacts/evaluation/qwen-s0-math500
```

Export writes JSONL, CSV, and Parquet. Parquet requires an installed pandas
engine such as `pyarrow` or `fastparquet`; install a compatible engine if absent.
This export joins records without regrading.

Report the selected question count, attempts, correct/incorrect/ungraded
counts, truncations, runtime failures, grading coverage, actual token usage,
and live latency. Keep these denominators explicit:

- Confirmed correct share of attempts = correct / attempted.
- Graded-only accuracy = correct / (correct + incorrect).
- Grading coverage = (correct + incorrect) / attempted.
- Full benchmark accuracy = correct / selected questions, reported only once
  all selected questions have saved attempts.

Ungraded cases earn no confirmed success in the full benchmark rate; their
mathematical correctness remains unknown. A partial run is not a final full
benchmark score. Keep cache replay out of live latency statistics and report
model loading/warmup separately from per-answer timing.

## Run retrieval and adaptive benchmarks

The S1 evaluation uses Qwen with ProofWiki retrieval for the same four
conditions as the saved S0 evaluation. Each S1 config inherits the matching S0
dataset, generation settings, and context window.

| Condition | Dataset | Questions | Output budget | Context window |
| --- | --- | ---: | --- | ---: |
| `internal-test` | Hendrycks-Math internal test | 1,118 | 2,048 tokens | 8,192 |
| `internal-test-uncapped` | Hendrycks-Math internal test | 1,118 | Uncapped | 32,768 |
| `math500` | MATH-500 | 500 | 2,048 tokens | 8,192 |
| `math500-uncapped` | MATH-500 | 500 | Uncapped | 32,768 |

Run these commands from the repository root.
The batch script uses the `finalProject` interpreter by default. For another
environment, set `RAG_PYTHON` to its absolute Python path. The BGE encoder runs
on CPU and uses `indexes/proofwiki-cpu/`. Qwen generation uses the V100.
The setup uses the CPU build of Torch. [PyTorch installation options](https://pytorch.org/get-started/previous-versions/)

```bash
# One-time setup from a network-enabled node.
export RAG_PYTHON="${RAG_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
"$RAG_PYTHON" -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
"$RAG_PYTHON" -m pip install --no-cache-dir -e '.[retrieval]'
"$RAG_PYTHON" -m math_rag download-embedding --config configs/rag_eval_internal_test.yaml

mkdir -p artifacts/logs
sbatch slurm/rag_eval.sbatch
```

One submission builds the ProofWiki index if needed and runs all four
conditions in order. When the allocation's time budget expires between
answers, the job asks Slurm to requeue it. It continues from the saved answers
and skips inference for completed conditions. After an interruption that
leaves the job stopped, submit the same command to resume. Setup and runtime
errors stop the job and are recorded in the logs. [Slurm requeue documentation](https://slurm.schedmd.com/scontrol.html)

You can also build the index in a CPU allocation or run one named condition.
A named condition builds the index first if it is missing.

```bash
sbatch --partition=standard --gres=none slurm/rag_eval.sbatch index
# Once the index job succeeds, select a single condition.
sbatch slurm/rag_eval.sbatch internal-test
```

S1 writes each condition to `artifacts/runs/qwen-s1-<condition>/`. Slurm logs
are named `artifacts/logs/qwen-s1-eval-<job-id>.out` and
`artifacts/logs/qwen-s1-eval-<job-id>.err`. The launcher uses
`cse592f26_class` with the `class` QoS on the `gpu` partition. The default
request is one V100 for eight hours, with up to 7 hours 30 minutes shared
across the conditions in each allocation. The launcher uses Slurm's end time
to leave cleanup time even with shorter `--time` requests.
`RAG_TIME_BUDGET_MINUTES` can lower the shared budget. Resubmit a named condition
if its manifest shows `partial`.

The launcher checks the retrieval dependencies and BGE model before starting a
Slurm job step. A runtime error records the failing question and exits with a
nonzero status. To queue an evaluation behind a new index job, use an
`afterok` dependency. Slurm cancels the dependent job if the index job fails.

```bash
index_job=$(sbatch --parsable --partition=standard --gres=none slurm/rag_eval.sbatch index) &&
  sbatch --dependency="afterok:${index_job%%;*}" slurm/rag_eval.sbatch internal-test
```

For S1/S2, prepare the frozen embedding model explicitly in a network-enabled
environment:

```bash
python -m math_rag download-embedding --config configs/default.yaml
```

Inside an appropriate GPU allocation, build and inspect the index:

```bash
python -m math_rag index --config configs/default.yaml
python -m math_rag inspect-retrieval --config configs/default.yaml --limit 10
```

The real index uses prepared ProofWiki, not benchmark solutions. If chunking,
corpus, or encoder identity changes, choose a new `retrieval.index_dir` rather
than replacing an existing index.

Create two local configs inheriting `default.yaml`: `router_train.yaml` selects
`data/splits/train.jsonl`, `data.split: train`, and `experiment.limit: null`;
`router_validation.yaml` selects the validation equivalents. Keep model,
generation, and retrieval settings identical. Generate paired development
answers with fresh output directories:

```bash
python -m math_rag paired --config configs/router_train.yaml --live \
  --output-dir artifacts/runs/router-train-v1
python -m math_rag paired --config configs/router_validation.yaml --live \
  --output-dir artifacts/runs/router-validation-v1
```

`paired` runs S0 and S1 and automatically writes `labels/labels.jsonl`. It is
for development data; MATH-500 allows one system per run. If using a session
budget on paired runs, the intermediate labels can exclude missing branches;
resume to completion before fitting.

```bash
python -m math_rag train-router --config configs/default.yaml \
  --train-labels artifacts/runs/router-train-v1/labels/labels.jsonl \
  --validation-labels artifacts/runs/router-validation-v1/labels/labels.jsonl \
  --output-dir artifacts/routers/router-v1
```

Use `router.artifact: artifacts/routers/router-v1/router.joblib` in the local
evaluation config. Training requires sufficient positive/negative training
cases and validation positives. It rejects train/validation overlap and mixed
model/generation/index provenance. Gather more development evidence when those
checks fail. A router must match the evaluation solver, generation settings,
and index; changing those conditions requires compatible labels and fitting.

After freezing settings, use `run` separately for S0, S1, and S2 with the same
selected questions and unique directories. For example:

```bash
python -m math_rag run --config configs/adaptive_eval.yaml --system S1 \
  --live --resume --output-dir artifacts/runs/eval-v1-s1
python -m math_rag run --config configs/adaptive_eval.yaml --system S2 \
  --live --resume --output-dir artifacts/runs/eval-v1-s2
```

The `audit` loader validates standalone S0 only. Use the exported records for
per-question S1/S2 analysis.

For R0–R6 and the live vote, follow the
[sweep and voting commands](research_workflow.md#reproduce-the-sweep-and-live-vote).
The sweep writes one manifest, runtime file, and evaluation file per method.
Vote replay uses the saved per-method answers. The live runner creates
`calls.jsonl` for individual voter attempts and `votes.jsonl` for final decisions.
Its `summarize` command joins the decisions to the saved R0 answers on question ID
and writes the paired accuracy, token, and latency comparison to `summary.json`.

## Add a future benchmark

### 1. Prepare independent normalized questions

For another dataset, create a local JSONL file with one normalized record per
question. Required fields used by loading/running are `example_id`, `source`,
`source_revision`, `split`, `question`, `gold_answer`, and `question_hash`.
Add `subject`, `difficulty`, and `metadata` when available. Use
`normalize_problem()` for supported field aliases; it constructs provenance
and hashes. Use `question_hash()` rather than implementing a different hash.

The preparation command is currently specific to its three configured sources.
For a new source, write an adapter that pins its revision, records checksums,
normalizes its answer schema, and audits overlap with existing development,
evaluation, and retrieval corpora. Check that the current answer contract and
grader make sense for its task. Diagram-dependent questions are annotated but
the solver receives text; disclose that limitation for affected benchmarks.

The runtime's special held-out gate recognizes the exact MATH-500 source ID.
For a new held-out source, enforce separation in your adapter/process and
extend the gate if needed; a new split name alone does not add protection.

### 2. Define a separate local condition

For example, create `configs/benchmark_next.yaml` locally:

```yaml
extends: default.yaml
data:
  split: benchmark_next
  records: data/splits/benchmark_next.jsonl
model:
  name: qwen
experiment:
  limit: null
  live: true
  allow_heldout: false
  stop_on_runtime_error: true
```

For MATH-500, use `split: math500`, its prepared records path, and explicit
held-out permission (`allow_heldout: true` or `--allow-heldout`). The internal
test config uses `split: internal_test` and its corresponding records path.
For an uncapped child condition, override `generation.max_tokens: null` and
`model.context_size: 32768`, and use a separate output directory.

For a different registered model, `--model llama` or `--model phi` overrides
the name, or set it in the local config. New model families require a registry
entry and backend/chat-template compatibility checks. Existing launcher names
and notebook assertions are Qwen-specific, so use the generic CLI and exported
records for such runs.

### 3. Verify on development data, then run the frozen condition

Use development questions for a small compatibility run with a separate output
directory. Freeze prompts, grader, checkpoint, decoding, context, retrieval,
and router before the full benchmark. A smoke prefix does not establish final
accuracy, and changing its limit cannot resume into the full condition.

Inside a GPU allocation, run the selected frozen dataset:

```bash
python -m math_rag run --config configs/benchmark_next.yaml \
  --system S0 --live --resume --time-budget-minutes 50 \
  --output-dir artifacts/runs/benchmark-next-qwen-s0-v1
```

Use a unique directory for each dataset/model/system/budget/version. Repeat
the same command to resume. For comparisons, keep all settings fixed except
the factor being studied, and state each deliberate difference.

### 4. Preserve provenance and extend reporting

Retain the original questions, configs, download/preparation manifests, model
registry, index/router identities where applicable, backend build identity,
package versions, and complete run directory in your local research storage.
Git currently excludes the YAML/JSON provenance files, so a source commit alone
cannot reproduce a run.

Use `export` for generic benchmarks. To add notebook support, extend
`notebook.py` variants and the template's dataset/model checks and paths;
environment overrides alone do not remove the existing assertions. Add
appropriate validation when changing adapters, routing, grading, or reporting.

## Checks and troubleshooting

With local configs and synthetic fixtures available, run the offline checks
in an appropriate environment (no GPU inference is required):

```bash
python -m math_rag check-grader
python -m pytest -q
python -m math_rag smoke --config configs/smoke.yaml \
  --output-dir artifacts/runs/fixture-check-v1
```

The smoke config inherits defaults and sets the model/retrieval backends to
`fake`, question path to `tests/fixtures/problems.jsonl`, index directory to
`indexes/fixture`, and limit to 10. Use a new output directory or explicit
resume for repeat checks. Fixture success verifies behavior, not real model
quality or CUDA compatibility.

| Symptom | What to check |
| --- | --- |
| Missing config or question file after cloning | YAML/JSON are intentionally ignored. Restore/create local inputs first. |
| `No module named math_rag` | Activate the intended environment and install the checkout with `pip install -e`. |
| Grader preflight fails | Run `check-grader` with the same interpreter; inspect Math-Verify/ANTLR/SymPy versions before starting an expensive run. |
| Missing Slurm/GPU or no full layer offload | Run in an allocated GPU job, load the compatible toolkit, verify `LLAMA_SERVER`, and inspect `artifacts/backend/<job-id>/`. |
| Missing model registry/revision | Register the intended existing weights with verified source revision metadata. |
| Resume configuration/data or identity mismatch | Restore the original condition to resume, or create a new run directory for the new condition. |
| Run is completed but includes errors/ungraded answers | Completed means every selected pair has an attempt; inspect runtime/scoring errors and report them separately. |
| `finish_reason: length` | The answer reached a generation/context limit and remains ungraded; a different budget is a new condition. |
| Another writer holds the lock | Use one writer per output directory. Resume after that writer exits. |
| Router provenance mismatch | Fit with matching development model/generation/index identities and use the matching artifact. |
| Notebook rejects a new dataset/model | Current templates enforce existing Qwen/S0 benchmark assumptions; use exports or extend templates. |
| Parquet export fails | Install a compatible Parquet engine in the active environment. |

Keep work inside the project or a specifically selected local storage directory.
Do not recursively search shared filesystem roots, and stop any manually
started server when finished. The normal experiment runner closes the model
server it owns on completion or failure.
