# Know, Search or Ask research workflow

The frozen Qwen3.5-4B Q4_K_M solver and Math-Verify scorer serve all conditions.
Exact matching precedes symbolic equivalence. The original S0/S1 prompts,
generation settings, caches, and run directories are available for replication.
S2 is the original question-only logistic baseline.

## Benchmark results

Accuracy in these tables is confirmed correct answers divided by all questions
in the specified split. It includes ungraded attempts in the denominator. The
scorer accepts normalized exact matches and mathematical equivalence through
Math-Verify. The completed runs use the frozen Qwen3.5-4B Q4_K_M checkpoint with
temperature 0 and Qwen thinking disabled.

### Retrieval sweep and vote replays

The R0–R6 sweep completed all seven methods on the fixed 150-question Hendrycks
validation sample and both held-out splits. It used a 32,768-token context and
uncapped output. R5 searched whole theorem statements with proof attachment
disabled. It scored 93.33% on validation and supplied the parent retrieval
configuration for R6. The vote rows combine saved answers by exact or symbolic
equivalence. When clusters tie, the earliest method in the selected order wins.

| Method | Hendrycks validation (150) | Hendrycks internal test (1,118) | MATH-500 (500) |
| --- | ---: | ---: | ---: |
| R0 · No retrieval | 88.00% | 88.82% | 89.00% |
| R1 · Dense, compact evidence prompt | 92.67% | 88.10% | 91.00% |
| R2 · BM25 | 90.67% | 89.27% | 89.60% |
| R3 · Dense and BM25 with reciprocal rank fusion | 89.33% | 89.18% | 91.60% |
| R4 · R3 with cross-encoder reranking | 86.67% | 88.64% | 89.80% |
| R5 · Whole-theorem hybrid retrieval | 93.33% | 87.57% | 90.80% |
| R6 · R5 with query expansion | 91.33% | 88.64% | 89.20% |
| Six-method replay, R1–R6 order | 94.67% | 93.65% | 95.80% |
| Six-method replay, validation-ranked order | 96.00% | 93.74% | 95.60% |
| Seven-method replay, including R0 | 96.00% | 94.10% | 95.20% |

The 96.00% validation-ranked result is in-sample because the validation scores
determine the tie-break order. Single-method scores, token usage, and available
latency are saved in `artifacts/research/r1-r6-sample150/reports/<split>/`. The vote
summaries and per-question choices are in `artifacts/research/r1-r6-sample150/vote/`.

### Live adaptive voting

The policy ranks the six retrieval methods as **R5, R1, R6, R2, R3, R4** using the
150 saved validation answers per method. It stops at two equivalent answers, an
unbeatable lead, or the end of the list. The validation replay of this policy
scored 96.00% with 2.13 mean voter passes. R0 supplies a paired baseline and
does not vote. A voter pass is one retrieval-method attempt. R6 can issue an
additional model call to expand the query.

| MATH-500 condition | Correct | Accuracy | Mean voter passes | Mean total tokens | Mean end-to-end seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| R0 no retrieval | 445/500 | 89.00% | — | 1,501 | 13.66 |
| Full six-method replay, validation-ranked order | 478/500 | 95.60% | 6 | 14,717 | — |
| Live adaptive vote | 474/500 | 94.80% | 2.18 | 5,843 | 40.48 |

The live vote gained 34 correct answers and lost 5 against R0. The paired gain
was **5.8 percentage points** (95% bootstrap interval **3.6 to 8.2 points**,
exact McNemar **p = 2.43 × 10⁻⁶**). The vote finished after two passes on 440 of
500 questions. It used 60.3% fewer total tokens than the six-method replay, whose
token cost sums the saved attempts for all voters. The live run used an NVIDIA A40.
Source records are `artifacts/research/r1-r6-sample150/adaptive-vote/policy.json`
and `artifacts/research/r1-r6-sample150/adaptive-vote/math500/summary.json`.

As of the December 2, 2026 snapshot, the live Hendrycks vote had 515 saved
decisions out of 1,118, and the separate full-validation R0 run had 256 saved
grades out of 1,117. The table reports only the completed live benchmark. The
completed Hendrycks voting scores above come from replay.

### Generation budgets and topic-filtered retrieval

These earlier S0/S1 and topic-filtered conditions use separate run directories
and settings from the R0–R6 sweep. The capped runs used a 2,048-token output cap
and an 8,192-token context. The uncapped runs used a 32,768-token context and
terminated when the model finished or filled that window. The uncapped
internal-test conditions followed the observed truncation in the capped runs.

| Condition | Hendrycks correct | MATH-500 correct | Truncations, Hendrycks / MATH-500 | Mean total tokens, Hendrycks / MATH-500 |
| --- | ---: | ---: | ---: | ---: |
| S0 no retrieval, capped | 891/1,118 (79.70%) | 401/500 (80.20%) | 155 / 65 | 871 / 822 |
| S1 dense, capped | 856/1,118 (76.57%) | 398/500 (79.60%) | 208 / 79 | 2,078 / 2,042 |
| S0 no retrieval, uncapped | 992/1,118 (88.73%) | 451/500 (90.20%) | 14 / 5 | 1,780 / 1,639 |
| S1 dense, uncapped | 1,011/1,118 (90.43%) | 456/500 (91.20%) | 10 / 3 | 3,036 / 2,776 |
| R4-relevant, uncapped | 997/1,118 (89.18%) | 455/500 (91.00%) | 6 / 1 | 2,143 / 1,795 |

On MATH-500, topic filtering reduced the average evidence budget used from
952 to 185 tokens relative to dense retrieval. The measured retrieval stage
took about 4.48 seconds on average for the filtered cross-encoder condition
and 0.027 seconds for dense retrieval. For the original S0/S1 results, use
`artifacts/runs/qwen-s{0,1}-<benchmark>[-uncapped]/evaluation.jsonl` and
`runtime.jsonl`. For comparisons with filtered retrieval, use
`artifacts/research/<benchmark>-uncapped-relevance/table_a_retrieval.csv`.

The early 150-question capped validation pilot scored 82.67% for R0, 52.67% for
R3, and 48.67% for R4. The separate uncapped relevance pilot scored 92.00% for
R0 and 91.33% for R4-relevant. The reports are saved under
`artifacts/research/pilot-r0-r3-r4/` and
`artifacts/research/validation-uncapped-relevance/`.

### Reproduce the sweep and live vote

After preparing the datasets and checkpoints below, use
[`scripts/submit_research_sweep.sh`](../scripts/submit_research_sweep.sh) to
submit the staged sweep. It prepares the fixed validation sample and theorem
index, snapshots the source, and runs validation before the held-out jobs.
With completed single-method artifacts, replay the default six-method vote
locally and fit the early-stopping policy before submitting the live job.

```bash
export PYTHONPATH="$PWD/src"
python -m math_rag.research_sweep vote --tie-break validation
python -m math_rag.adaptive_vote fit
mkdir -p artifacts/logs
sbatch slurm/adaptive_vote.sbatch math500
```

After the live job completes, rebuild its saved summary from `votes.jsonl`
and `calls.jsonl` with `python -m math_rag.adaptive_vote summarize math500`.
The artifacts are local outputs covered by `.gitignore`.

## Data and leakage controls

| Source | Role |
| --- | --- |
| PrimeIntellect/Hendrycks-Math | Router training, calibration, retrieval selection, internal test |
| HuggingFaceH4/MATH-500 | Primary external mathematical reasoning benchmark |
| avewright/proofwiki-math | Retrieval corpus |
| Ayushnangia/unanswerable-math-question | External answerability benchmark |
| openai/gsm8k | External reasoning generalization |

The prepared Hendrycks splits contain 5,213 training, 1,117 validation, and 1,118
internal-test questions. Existing preprocessing normalizes questions with variable
case preserved and deterministically splits canonical groups 70/15/15 with seed
592. The saved MATH-500 overlap report records zero exact matches and 21
quarantined near-match candidates, including their questions and similarity.
ProofWiki statements are screened by exact hash against MATH-500. Paraphrased
contamination remains possible. The router fitter accepts Hendrycks train and
validation only and checks for overlapping question hashes and parent groups.

## Compute and checkpoints

Use a Slurm GPU allocation for real solver runs. Use a CPU allocation for
substantial index builds, feature materialization, classifier fitting, or report
generation. [slurm/run.sbatch](../slurm/run.sbatch) accepts a command and its
arguments. Within an allocation, activate the existing environment and use the
same local backend as the original runs.

~~~bash
conda activate finalProject
export PYTHONPATH="$PWD/src"
export MODEL_STORE_ROOT="$HOME/models"
export LLAMA_SERVER="$HOME/.local/src/llama.cpp-b9148/build/bin/llama-server"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
~~~

The registry resolves Qwen and BGE. The original exact inner-product index has
55,236 chunk vectors with 384 dimensions, and the theorem index has 20,769
statement vectors. Both sides use normalized `BAAI/bge-small-en-v1.5`
embeddings, with the saved BGE prefix applied to queries. Runtime verifies the
index hashes, shape, metric, and chunk IDs.

### Submit the R0, R3, and R4 pilot

From the checkout root, submit one A40 job on Great Lakes' `spgpu` partition.
On the first run it builds an A40 llama.cpp backend from the existing local
source into `build-a40/` and keeps the existing V100 build available.
It prepares the fixed 150-question Hendrycks validation sample if needed
and reuses the installed Qwen weights, BGE encoder, and dense ProofWiki
index. It runs R0 and R3, installs the pinned cross-encoder if R4 needs it,
runs R4, and writes the report under `artifacts/research/pilot-r0-r3-r4/`.

~~~bash
mkdir -p artifacts/logs
sbatch slurm/research_validation.sbatch
~~~

The first reranker download needs outbound HTTPS. If the GPU node cannot
reach Hugging Face, install the checkpoint on a transfer node using the
command below and resubmit. The launcher requests one GPU for four hours under
the existing class account. Logs go to `artifacts/logs/`.

Repeat the same command to resume saved answers. You can pass `r0`, `r3`,
or `r4` to run one method, or `report` to regenerate the comparison from
completed runs. Resumption checks the backend binary identity, so continue
with the same build and partition for this pilot.

### Run the same methods on both held-out benchmarks

Once the pilot report is available, the launcher can compare R0, R3, and R4
on all 1,118 Hendrycks internal-test questions and all 500 MATH-500 questions.
Each job uses the corresponding frozen pilot settings and writes a report for
its own benchmark.

~~~bash
sbatch slurm/research_validation.sbatch all internal-test
sbatch slurm/research_validation.sbatch all math500
~~~

Resubmit the same job to resume after a time limit, or select one method using
`r0`, `r3`, or `r4` as the first argument. Use `report` as the first argument
to rebuild a completed comparison. The report directories are
`artifacts/research/internal-test-r0-r3-r4/` and
`artifacts/research/math500-r0-r3-r4/`. Rebuild `notebooks/final_results.ipynb` with
`python -m math_rag notebook --execute` to display completed reports alongside
the original dense comparisons.

### Evaluate uncapped, topic-filtered retrieval

The topic-filtered run uses uncapped generation with a 32,768-token context window.
It includes at most two relevant ProofWiki passages in an 800-token evidence
budget. If the evidence answer is cut off, unparseable, or explicitly declares
the question underspecified or contradictory, the solver checks the question
again with the original no-retrieval prompt. This retry uses only the generated
answer and its completion status. The grader runs afterward.

Submit the fixed Hendrycks validation sample before either held-out run. The
held-out runs freeze the completed validation configuration and compare against
the saved uncapped no-retrieval and dense runs. The launcher uses the original
V100 llama.cpp build to match those saved runs.

~~~bash
validation_job=$(sbatch --parsable slurm/research_benchmarks.sbatch validation)
sbatch --dependency="afterok:${validation_job%%;*}" slurm/research_benchmarks.sbatch internal-test
sbatch --dependency="afterok:${validation_job%%;*}" slurm/research_benchmarks.sbatch math500
~~~

The two held-out jobs cover all 1,118 Hendrycks questions and all 500 MATH-500
questions. Each report goes to `artifacts/research/<benchmark>-uncapped-relevance/`.
Resubmit the same benchmark to continue from saved answers after a time limit.
The results notebook displays each completed comparison and a saved example
where retrieval corrected a graded baseline miss, if one exists.

Run `python scripts/monitor_progress.py` from the checkout for live progress
bars. The monitor follows saved grades for validation and both benchmarks.
Use `--run RUN_DIRECTORY_NAME` for one run or `--once` for a JSON snapshot.

### Install the R4 cross-encoder

For a separate installation, use a network-enabled transfer node with the
same model store used by the GPU job. The command installs the published
BAAI/bge-reranker-base checkpoint at a pinned revision. It fetches the
Safetensors checkpoint and tokenizer files, about 1.13 GB total, and saves
checksums in the local model registry. [Published checkpoint and files](https://huggingface.co/BAAI/bge-reranker-base/tree/2cfc18c9415c912f9d8155881c133215df768a70)

~~~bash
env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE \
  python -m math_rag download-reranker --config configs/research_r4.yaml
~~~

Repeat the command after an interrupted transfer. R4 discovers the
registered path, checks its files, and runs the frozen cross-encoder offline.
An existing compatible single-score cross-encoder can also be selected with
retrieval.reranker.path. The reranker uses CPU by default while the frozen
Qwen solver uses the allocated GPU. It scores the top 20 results from R3
before the shared evidence builder selects up to four distinct references.

## Validate retrieval before fitting routers

R1–R6 use the same frozen Qwen solver and vary how they select evidence. Use
*“How many ways can eight people sit around a round table?”* as an illustrative
question to compare them.

| ID | Implementation | How it could handle the example |
| --- | --- | --- |
| R0 | Use the existing S0 solver without retrieval. Compatible saved answers can be reused. | Qwen answers from the question alone. |
| R1 | Embed the question with BGE and rank ProofWiki passages with FAISS. The sweep uses the shared compact evidence prompt. | Semantic similarity could retrieve *circular permutations* even though that phrase is absent from the question. |
| R2 | Rank the same ProofWiki chunks and metadata with Okapi BM25, which accounts for term rarity, frequency, and passage length. | A passage containing *round* or *table* could rank highly through word overlap. |
| R3 | Run dense search and BM25 for the original question, then merge the two lists with reciprocal rank fusion (RRF). | A related passage ranked highly by both searches gets credit from both lists. |
| R4 | Use a frozen BGE cross-encoder to score each question–passage pair among the top 20 R3 candidates. | The reranker could promote a passage that explains counting circular arrangements above a candidate that merely mentions round tables. |
| R4-relevant | Add question topic classification and a minimum reranker score to R4. Supply evidence when passages pass those filters. | Topic filtering could retain combinatorics evidence and discard candidates with an unrelated topic. |
| R5 | Run hybrid search over whole theorem statements. Proof attachment is optional and disabled in the sweep. | The evidence could contain the complete rule for counting arrangements up to rotation. |
| R6 | Make one additional Qwen call to generate a second search query. Run both queries with the hybrid method selected on validation (R5 in this sweep) and fuse their rankings. | The second query could be *circular permutations of distinct people up to rotation*. |

RRF uses one-based ranks and stable chunk IDs. Traces retain original dense and
BM25 scores and ranks, fusion scores, and reranker outcomes. The solver tokenizer
measures the labeled evidence. The default budget is 1,200 tokens from at most
four distinct theorem parents. A theorem-aware statement that exceeds the
remaining budget is skipped whole. One proof passage per theorem can be added
when the complete passage fits. The dense encoder's input limit can truncate a
long theorem's embedding input. The evidence still uses the stored statement.

Start with the same 150 validation examples across methods. The fixed sample
allocates existing split records across subject and difficulty in proportion to
their prevalence. Compare the original S1 run with R1-prompt to check the
effect of formatting. R1-prompt requests the original count of four dense
candidates, with parent deduplication off and a loose token ceiling. The
regular R1 compact condition uses the shared evidence budget and deduplication.

~~~bash
python -m math_rag research sample-validation \
  --records data/splits/validation.jsonl --count 150 \
  --output data/splits/research_validation_150.jsonl

# CPU allocation, once, for both R5 conditions.
python -m math_rag index --config configs/research_r5.yaml

# GPU allocation. Repeat with the same output path to resume.
python -m math_rag run --config configs/research_validation.yaml --system S0 \
  --resume --output-dir artifacts/runs/research-pilot-r0
python -m math_rag run --config configs/research_validation.yaml --system S1 \
  --resume --output-dir artifacts/runs/research-pilot-r1-legacy
for method in r1_prompt r1 r2 r3 r4 r5 r5_proofs; do
  python -m math_rag run --config "configs/research_$method.yaml" --system S1 \
    --resume --output-dir "artifacts/runs/research-pilot-$method" || break
done

python -m math_rag research report --records data/splits/research_validation_150.jsonl \
  --run R0=S0=artifacts/runs/research-pilot-r0 \
  --run R1-legacy=S1=artifacts/runs/research-pilot-r1-legacy \
  --run R1-prompt=S1=artifacts/runs/research-pilot-r1_prompt \
  --run R1-compact=S1=artifacts/runs/research-pilot-r1 \
  --run R2=S1=artifacts/runs/research-pilot-r2 \
  --run R3=S1=artifacts/runs/research-pilot-r3 \
  --run R4=S1=artifacts/runs/research-pilot-r4 \
  --baseline R0 --figures --output artifacts/research/pilot-report
~~~

Add the R5 conditions and R6 with the same run-spec format. Before running
R6, set its parent config to the validation
hybrid choice. For an R4 parent, enable retrieval.reranker.enabled. R6 spends
one extra model call only after SEARCH and fuses its expansion with the original
query. Compare accuracy gains against the extra tokens and latency.

To evaluate topic-filtered retrieval, run the same validation sample with
`configs/research_r4_relevant.yaml` and label the run `R4-relevant` in the report.
The classifier reads the question text and can assign several topics. Passages
with a clear topic mismatch are dropped before reranking. The remaining passages
must pass the BGE score cutoff, including passages with missing topic metadata.
The starting cutoff of `0.0` is a raw score threshold. Use the validation
sample to measure accuracy and coverage before tuning it. The solver uses
the standard answer prompt if no passage fits. Runtime rows record the detected
topics, candidate decisions, and any fallback.

~~~bash
python -m math_rag run --config configs/research_r4_relevant.yaml --system S1 \
  --resume --output-dir artifacts/runs/research-pilot-r4-relevant
~~~

Confirm the strongest configurations on the full validation split with
--records data/splits/validation.jsonl and fresh run directories. Use inherited
configs to check 600 and 1,800 evidence tokens at top-k 4. Then check top-k 2
and 6 at the winning budget. Select using downstream accuracy, helpful and
harmful transitions, and costs. Compare live latency from matching fresh runs
with --live. Omit that flag to reuse compatible cache entries. The
--time-budget-minutes option works with --resume and stops between questions.

### Relevance and error review

Pool validation candidates and grade theorems 0 for irrelevant, 1 for related
but inapplicable, 2 for applicable and potentially useful, and 3 for directly
useful. Mark whether the corpus appears to contain applicable evidence.
Review at least 50 validation errors if available and record reasons.

~~~bash
python -m math_rag research annotation-pool --records data/splits/research_validation_150.jsonl \
  --corpus data/processed/proofwiki.jsonl --count 75 \
  --run R2=S1=artifacts/runs/research-pilot-r2 \
  --run R3=S1=artifacts/runs/research-pilot-r3 \
  --output artifacts/research/annotation_pool.jsonl
python -m math_rag research relevance-report --annotations artifacts/research/annotation_pool.jsonl \
  --output artifacts/research/relevance.json
python -m math_rag research error-sample --records data/splits/research_validation_150.jsonl \
  --baseline R0 --count 50 --run R0=S0=artifacts/runs/research-pilot-r0 \
  --run R3=S1=artifacts/runs/research-pilot-r3 --output artifacts/research/error_review.jsonl
~~~

Unjudged candidates remain unknown. Rows with usable judgments contribute to
precision, pooled recall, MRR, nDCG, and the applicable-theorem rate. Error
exports include observable transitions and leave causal categories for review.

## Fit Router A and Router B

Router A receives question length and base-generation features. They include
response length, parsing and stop status, available final-answer log probabilities,
an entropy proxy from backend top probabilities, and explicit underspecification
cues. Confidence and self-consistency are optional cached features. The frozen
backend uses the original decoding settings, so confidence can be absent.

A correct base answer receives KNOW, an incorrect base corrected by RAG receives
SEARCH, and two incorrect attempts receive UNRESOLVED. The binary classifier
fits KNOW/SEARCH. End-to-end validation also includes unresolved rows. Runtime
errors and uncertain grader results on completed parsed answers are excluded from
supervised labels and reported. A second ablation fits retrieval-helpful and
retrieval-harmful probabilities and subtracts the validation-selected retrieval
penalty from their difference. B6 requires both utility models.

Router B compares three feature groups. These use post-generation confidence
alone, add model-produced underspecification cues, and finally add retrieval
scores, rank agreement, evidence tokens, and distinct theorem count. Missing
features remain missing at extraction and go through the fitted imputer. Both
stages standardize logistic inputs and tune regularization and thresholds on
independent validation rows.

Use the selected retrieval YAML in the following workflow. Run inference on
GPU and materialization and fitting on CPU.

~~~bash
rag_config=configs/research_r3.yaml
for split in train validation; do
  rows="data/splits/$split.jsonl"
  base="artifacts/runs/research-router-a-$split-s0"
  rag="artifacts/runs/research-router-a-$split-s1"
  python -m math_rag run --config "$rag_config" --records "$rows" --system S0 \
    --resume --output-dir "$base" || break
  python -m math_rag run --config "$rag_config" --records "$rows" --system S1 \
    --resume --output-dir "$rag" || break
  python -m math_rag research router-features --stage a --records "$rows" \
    --base-run "$base" --rag-run "$rag" \
    --output "artifacts/research/router-a-$split.jsonl" || break
done
python -m math_rag research fit-router --stage a \
  --train artifacts/research/router-a-train.jsonl \
  --validation artifacts/research/router-a-validation.jsonl \
  --output artifacts/research/router-a.joblib
~~~

Create 200 training and approximately 100 validation review records. Confirm
unanswerability with two valid completions yielding different answers, a
concrete contradiction, or an explanation of why the target is undefined.
After that check, fill modified_question, missing_information, corruption_type
and validation_evidence. Use validation_status = "validated" and
answerability_label = "unanswerable". Proposals are review candidates.
Original questions and their variants stay together within a split.

~~~bash
for split in train validation; do
  count=100
  if [[ "$split" == train ]]; then count=200; fi
  python -m math_rag research variant-templates --split "$split" --count "$count" \
    --records "data/splits/$split.jsonl" \
    --output "artifacts/research/review-$split.jsonl" || break
done

# After human review.
for split in train validation; do
  rows="data/splits/router_b_$split.jsonl"
  base="artifacts/runs/research-router-b-$split-s0"
  rag="artifacts/runs/research-router-b-$split-s1"
  python -m math_rag research reviewed-variants --split "$split" \
    --records "data/splits/$split.jsonl" \
    --reviews "artifacts/research/review-$split.jsonl" --output "$rows" || break
  python -m math_rag run --config "$rag_config" --records "$rows" --system S0 \
    --resume --output-dir "$base" || break
  python -m math_rag run --config "$rag_config" --records "$rows" --system S1 \
    --resume --output-dir "$rag" || break
  python -m math_rag research router-features --stage b --records "$rows" \
    --base-run "$base" --rag-run "$rag" \
    --output "artifacts/research/router-b-$split.jsonl" || break
done
python -m math_rag research fit-router --stage b \
  --train artifacts/research/router-b-train.jsonl \
  --validation artifacts/research/router-b-validation.jsonl \
  --output artifacts/research/router-b.joblib
python -m math_rag research router-report \
  --validation artifacts/research/router-a.validation.json \
  --validation artifacts/research/router-b.validation.json \
  --figures --output artifacts/research/router-report
python -m math_rag research assess-router-b --records data/splits/router_b_validation.jsonl \
  --base-run artifacts/runs/research-router-b-validation-s0 \
  --rag-run artifacts/runs/research-router-b-validation-s1 \
  --policy-a artifacts/research/router-a.joblib --policy-b artifacts/research/router-b.joblib \
  --output artifacts/research/router-b-forced-deployed.json
~~~

## Freeze and evaluate

Freeze the chosen label from the full validation runs.json and supply the matching
policies. The frozen config records the validation report hash and the model,
generation, retrieval, and policy identities. Use --records to select the
benchmark and --allow-heldout on external benchmarks.

~~~bash
python -m math_rag research freeze --report artifacts/research/full-validation/runs.json \
  --selection R3 --policy-a artifacts/research/router-a.joblib \
  --policy-b artifacts/research/router-b.joblib \
  --output artifacts/research/frozen.yaml

python -m math_rag run --config artifacts/research/frozen.yaml \
  --records data/splits/internal_test.jsonl --system B8 \
  --resume --output-dir artifacts/runs/research-internal-test-b8
python -m math_rag run --config artifacts/research/frozen.yaml \
  --records data/splits/math500.jsonl --allow-heldout --system B8 \
  --resume --output-dir artifacts/runs/research-math500-b8
~~~

| ID | Actions |
| --- | --- |
| B0 | Base answer |
| B1 | Base answer with uncertainty-based abstention |
| B2 | Original always-dense RAG |
| B3 | Always-on selected RAG |
| B4 | Router A rules |
| B5 | Router A logistic classifier |
| B6 | Router A retrieval-utility policy |
| B7 | Router A rules, then Router B rules after SEARCH |
| B8 | Router A logistic, then learned Router B after SEARCH |

ASK records a reason and response. It can ask for a missing value, constraint,
or ambiguous target, explain contradictory premises, or abstain due to
solver uncertainty or insufficient evidence. KNOW bypasses Router B. Assess
forced and deployed abstention to measure unanswerable KNOW bypasses.

Reuse the saved capped qwen-s0-* and qwen-s1-* runs as B0 and B2 when their
stored model/decoding identities match. Use separate reports for caps and
uncapped runs. Add one --run argument per completed system for each dataset.

~~~bash
python -m math_rag research report --records data/splits/math500.jsonl \
  --baseline B0 --run B0=S0=artifacts/runs/qwen-s0-math500 \
  --run B2=S1=artifacts/runs/qwen-s1-math500 \
  --run B8=B8=artifacts/runs/research-math500-b8 \
  --figures --output artifacts/research/math500
~~~

Normalize pinned local test files with research prepare-external. GSM8K uses
the main configuration's test JSONL or Parquet. SUM expects paired
answerable_question and unanswerable_question fields. SUM can measure
answerability without mathematical gold answers or category labels. The dataset
viewer currently reports the SUM data file unavailable. [SUM data card](https://huggingface.co/datasets/Ayushnangia/unanswerable-math-question)
[GSM8K data card](https://huggingface.co/datasets/openai/gsm8k)

~~~bash
python -m math_rag research prepare-external --dataset gsm8k \
  --input "$GSM8K_LOCAL_TEST" --revision "$GSM8K_REVISION" --output data/splits/gsm8k.jsonl
python -m math_rag research prepare-external --dataset sum \
  --input "$SUM_LOCAL_TEST" --revision "$SUM_REVISION" --output data/splits/sum.jsonl
~~~

Use the same frozen configuration and --allow-heldout on both. Compare B0,
B2, B3, and selective systems on GSM8K without refitting. Use --records
data/splits/sum.jsonl for SUM. With matching S0/S1 attempts, use the same
forced/deployed assessment on SUM as on validation.

## Caching and reporting

Existing generation keys are preserved. They include the source example ID,
source revision, normalized question, solver identity, decoding and seed, and
exact prompt hash. A changed evidence block changes that prompt hash. Query
expansion uses a separate generation cache. Retrieval, fusion, reranking,
and evidence use versioned keys in artifacts/research/cache. Sparse
conditions also reuse a compressed posting index for each corpus layout. Feature files
include provenance manifests. Validation predictions are saved next to
each policy. The runner saves runtime and grade rows per question and checks
config, data, model, and policy identities when resuming.

Research reports emit tables A, B, D, and E in CSV and JSON. Router reports
emit table C, ROC/precision-recall/calibration curves and confusion matrices.
Table B reports normalized exact match and answer match. Answer match includes
both exact matches and mathematical equivalents accepted by Math-Verify. It
is also reported as accuracy. Both rates use all answerable questions with a
gold answer, including ungraded attempts. To rebuild the completed R0–R6
comparisons from saved grades in a separate directory, run the following from
the checkout with the project environment active.

```bash
PYTHONPATH=src python -m math_rag.research_sweep publish \
  --report-dir artifacts/research/r1-r6-sample150/answer-match
```

Abstentions reduce raw accuracy and are excluded from coverage. Selective
accuracy is undefined at zero coverage. Paired intervals resample question IDs.
The reports count the necessary branch tokens and model calls. Always-RAG
charges the augmented answer only, with expansion when configured. Latency
summaries distinguish live from replay timing. Figures export to PNG and SVG.

Manual relevance annotations, reviewed Router B data, and benchmark results
for the learned Router A and Router B classifiers remain pending. The adaptive
vote above uses a separate policy fitted to the completed retrieval sweep.
