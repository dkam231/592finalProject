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

The live vote also completed the Hendrycks internal test: **1,035/1,118
(92.58%)** against 88.82% for R0. The paired gain was **3.8 percentage points**
(68 questions gained, 26 lost, exact McNemar **p = 1.7 × 10⁻⁵**). It averaged
2.26 voter passes, 7,172 total tokens, and 54.0 seconds per question, against
1,768 tokens and 16.4 seconds for R0. Its summary is
`artifacts/research/r1-r6-sample150/adaptive-vote/internal-test/summary.json`.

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

The studies below came after the live vote. Each one asks whether something
can beat the vote's accuracy or explain its mistakes. Their tables are also in
sections 11–13 of the [results notebook](../notebooks/final_results.py).

### Follow-ups after the vote

[`vote_followup.py`](../src/math_rag/vote_followup.py) tests three ways to fix
the live vote's remaining mistakes with the same frozen Qwen settings:

- **Verifier.** Qwen sees up to three of the most common distinct answers from
  all six voters, each with one derivation, and picks one. If it picks none, the
  vote's answer stands.
- **Symbolic fallback.** Qwen rewrites the problem as a small system of
  polynomial equations, and SymPy solves it
  ([`symbolic_fallback.py`](../src/math_rag/symbolic_fallback.py)). A solver
  answer replaces the vote's.
- **Self-consistency.** Three fresh no-retrieval answers at temperature 0.7,
  combined by majority vote, replace the vote's answer on every question.

The 150 validation questions decided whether the verifier and the symbolic
fallback run on every question or only when the vote disagreed. Both were
chosen to run only on disagreements, meaning the vote needed more than two
passes or ended without two agreeing answers. None of the follow-ups beat the
live vote on MATH-500:

| MATH-500 condition | Correct | Change against the live vote | Gained / lost |
| --- | ---: | ---: | ---: |
| Live adaptive vote | 474/500 (94.80%) | — | — |
| Verifier, disagreements only | 463/500 (92.60%) | −2.2 points | 5 / 16 |
| Symbolic fallback, disagreements only | 471/500 (94.20%) | −0.6 points | 0 / 3 |
| Self-consistency, three samples | 451/500 (90.20%) | −4.6 points | 8 / 31 |

```bash
sbatch --array=0-2 slurm/vote_followup.sbatch run validation
sbatch slurm/vote_followup.sbatch summarize validation --shards 3  # chooses the triggers
sbatch --array=0-2 slurm/vote_followup.sbatch run math500
sbatch slurm/vote_followup.sbatch summarize math500 --shards 3
```

Results are saved under `artifacts/research/r1-r6-sample150/adaptive-vote/followup/`.

### Error analysis on MATH-500 misses

These are diagnostics, not results. Both were designed after reading the live
vote's MATH-500 mistakes.

- **Exact answer checks** ([`error_audit_checks.py`](../src/math_rag/error_audit_checks.py)).
  Five narrow question templates are recognized by pattern and answered exactly
  in code. They matched 6 MATH-500 questions and fixed 4 misses with no losses
  (474 to 478). They matched 4 internal-test questions and changed nothing.
- **Prompt pilot** ([`error_audit_pilot.py`](../src/math_rag/error_audit_pilot.py)).
  A worked example chosen by BM25 or by question structure solved no more of four
  retrieval misses than R5's ProofWiki evidence did. A hand-written description
  of the figure solved 3 of 6 diagram misses, against 0 of 6 with the raw
  Asymptote code. The pilot ran on CPU with a 3,072-token output cap, so its
  accuracy is not comparable with the tables above.

```bash
python -m math_rag.error_audit_checks artifacts/analysis/final/error-audit-checks
python -m math_rag.error_audit_pilot prepare
sbatch --array=0 slurm/error_audit_pilot.sbatch build  # CPU llama-server, once
sbatch slurm/error_audit_pilot.sbatch --cpu
python -m math_rag.error_audit_pilot report
```

### Router studies: can the question alone tell when retrieval helps?

A router reads only the question and chooses between the no-retrieval answer
(R0) and a strategy's answer. A question's label is 1 when R0 was wrong and the
strategy was right, and 0 otherwise. Only a small logistic regression is
trained. The solver and the BGE encoder stay frozen.

**Pilot** ([`router_study.py`](../src/math_rag/router_study.py)). R0 and R1
answered 400 seeded Hendrycks training questions, and 24 of them were R1 fixes.
Routers on three question representations were fitted on these, tuned on the
150 validation questions, and replayed on the saved held-out answers:

- *Counts*: the hand-made question features in
  [`question_features.py`](../src/math_rag/question_features.py).
- *TF-IDF*: word 1–2-grams and character 3–5-grams.
- *BGE*: the frozen bge-small-en-v1.5 question vector.

| Held-out accuracy | Hendrycks internal test | MATH-500 |
| --- | ---: | ---: |
| Never retrieve (R0) | 88.82% | 89.00% |
| Always retrieve (R1) | 88.10% | 91.00% |
| Counts router | 88.19% | 91.00% |
| TF-IDF router | 88.91% | 90.40% |
| BGE router | 89.00% | 90.40% |
| Perfect router | 94.28% | 95.20% |

**BGE against TF-IDF, cross-validated** ([`router_cv.py`](../src/math_rag/router_cv.py)).
This study repeated the comparison with more labels, using saved answers only.
It covered R1–R6 and the adaptive vote on all three splits, about 1,765
questions per strategy. It also added a fourth representation, the average of
BGE's per-token vectors. Five-fold cross-validation was repeated five times, and
every representation used the same folds. C and the decision threshold were
chosen inside each training fold.

| Strategy | Never (R0) | Always | TF-IDF router | BGE router | BGE − TF-IDF, points (95% interval) | AUROC, TF-IDF / BGE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R1 | 88.88% | 89.51% | 89.15% | 89.06% | −0.1 (−0.6 to +0.5) | 0.54 / 0.56 |
| R2 | 88.95% | 89.58% | 89.27% | 89.27% | −0.0 (−0.4 to +0.4) | 0.50 / 0.53 |
| R3 | 88.90% | 89.97% | 89.70% | 89.46% | −0.2 (−0.6 to +0.1) | 0.54 / 0.51 |
| R4 | 88.90% | 88.90% | 88.85% | 88.65% | −0.2 (−0.8 to +0.4) | 0.54 / 0.54 |
| R5 | 88.89% | 89.17% | 88.74% | 88.67% | −0.1 (−0.6 to +0.5) | 0.52 / 0.52 |
| R6 | 88.89% | 89.17% | 88.73% | 88.93% | +0.2 (−0.2 to +0.6) | 0.53 / 0.54 |
| Adaptive vote | 88.90% | 93.54% | 93.36% | 93.42% | +0.1 (−0.2 to +0.3) | 0.54 / 0.54 |

BGE and TF-IDF are within 0.2 points for every strategy, and every interval
includes zero. Across all four representations, AUROC stays between 0.50 and
0.59, where 0.5 is chance. No router clearly beats always using the strategy.
The notebook also reports Hendrycks and MATH-500 separately. On validation, the
vote's answers are a replay of the saved sweep answers. Because the
cross-validation trains on the evaluation splits, it compares the
representations fairly but is not a held-out router result.

**Full R5 study, stopped** ([`router_full.py`](../src/math_rag/router_full.py)).
The plan was to answer 5,213 training and 1,117 validation questions with R0 and
R5, then compare the representations with about 300 positives. R0 finished for
3,476 training questions. With one GPU per user, the remaining solves would take
about 36 GPU-hours. A parallel mode was therefore tested first: one llama.cpp
server answering four questions at once, set by `LLAMA_PARALLEL`.
[`scripts/parallel_check.py`](../scripts/parallel_check.py) compared its answers
with saved one-at-a-time answers on the same questions:

| Parallel check | One at a time | Four at a time | Speed-up |
| --- | ---: | ---: | ---: |
| R0, 200 training questions | 92.5% | 87.5% | 2.0× |
| R5, 150 validation questions | 93.3% | 91.3% | 1.7× |

Batched decoding changed 25 of 350 right-or-wrong outcomes, and 19 of those
changes were for the worse. The check failed its gate, which allows at most 3%
changed, so the study's remaining jobs were cancelled. Parallel slots remain
available but should not be used for labels or accuracy runs.

```bash
# Pilot: R0 and R1 on 400 training questions, then fit and replay the routers.
study="$PWD/artifacts/research/router-study"
python -m math_rag.router_study --output "$study" prepare
sbatch --array=0-3 slurm/router_study.sbatch "$study"
sbatch --partition=standard --gres=none --time=01:00:00 --dependency=afterok:<JOB> \
  slurm/router_study.sbatch "$study" evaluate

# Representation cross-validation on saved answers (CPU, a few minutes).
sbatch slurm/router_cv.sbatch artifacts/research/router-cv

# Parallel check: TEST holds R0 and R5 run configs copied from the study,
# pointed at saved questions with a fresh generation cache.
sbatch slurm/parallel_test.sbatch TEST STUDY 4
```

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
