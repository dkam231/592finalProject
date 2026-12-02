# %% [markdown]
# # Qwen retrieval comparison
#
# Does retrieval improve confirmed math accuracy over the uncapped Qwen
# baseline? This sweep compares R1–R6 and R0 on a fixed sample of 150 Hendrycks
# validation questions, 1,118 Hendrycks internal-test questions, and all 500 MATH-500
# questions. Each comparison uses the same questions within its split.
#
# | Method | What Qwen receives |
# | --- | --- |
# | R0 | The question alone. |
# | R1 | ProofWiki chunks ranked by dense semantic similarity. |
# | R2 | ProofWiki chunks ranked by BM25, which scores matching terms. |
# | R3 | ProofWiki chunks from dense and BM25 search merged by reciprocal rank fusion. |
# | R4 | R3's shortlist reordered by a frozen BGE cross-encoder. |
# | R5 | Hybrid search over whole theorem statements, using a separate index. |
# | R6 | The best of R3–R5 on validation, plus a Qwen-generated search query fused with the original query. |
#
# All runs use the same frozen Qwen checkpoint, 32,768-token context window,
# and decoding settings with the separate output cap removed. R1–R6 use a common
# answer-first prompt and up to four distinct pieces of evidence within 1,200
# tokens. Qwen can solve independently even when references are present. When no
# reference fits, it receives the R0 prompt.
#
# R6's parent is picked by highest validation accuracy, then lowest mean solver
# token use, then method ID. The selected settings are frozen before either
# held-out benchmark runs. R6's validation score is exploratory because its
# parent was selected on that split. The held-out scores test how the frozen
# settings generalize.
#
# [Markdown walkthrough](../artifacts/research/r1-r6-sample150/walkthrough.md) ·
# [PDF walkthrough](../artifacts/research/r1-r6-sample150/walkthrough.pdf)

# %%
import json
import os
from pathlib import Path

from IPython.display import Image, Markdown, display
import pandas as pd

project = Path(os.environ.get("LLM_PROJECT", Path.cwd())).expanduser().resolve()
if project.name == "notebooks" and (project.parent / "src/math_rag").is_dir():
    project = project.parent
if not (project / "src/math_rag").is_dir():
    raise FileNotFoundError("Set LLM_PROJECT to the project checkout.")
sweep = project / "artifacts/research/r1-r6-sample150"
datasets = {"validation": ("Hendrycks validation sample", 150),
            "internal-test": ("Hendrycks internal test", 1118), "math500": ("MATH-500", 500)}
methods = ("R0", "R1", "R2", "R3", "R4", "R5", "R6")


def read_object(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


# %% [markdown]
# ## Run status
#
# Run this cell again for a fresh snapshot. Counts include saved ungraded
# answers. The final Slurm reporting job also refreshes this notebook with its
# captured output so it can be opened later without executing anything first.

# %%
status = []
for dataset, (label, expected) in datasets.items():
    for method in methods:
        folder = sweep / "runs" / dataset / method.lower()
        manifest = read_object(folder / "manifest.json")
        saved = folder / "evaluation.jsonl"
        count = 0
        if saved.is_file():
            with saved.open("rb") as stream:
                count = sum(line.endswith(b"\n") for line in stream)
        state = manifest.get("status", "awaiting run files")
        sessions = manifest.get("sessions") or [{}]
        if state == "initializing" and count > sessions[-1].get("completed_at_start", 0):
            state = "running"
        status.append({"Split": label, "Method": method, "Saved": f"{count}/{expected}", "Status": state})
display(pd.DataFrame(status).set_index(["Split", "Method"]))

# %% [markdown]
# ## Scores, changes, and token cost
#
# Exact match counts normalized text matches. Answer match also credits
# mathematical equivalence and is the accuracy used for gains and losses
# against R0. Both rates include ungraded attempts in the denominator. The
# 95% intervals resample matched questions.
#
# Mean solver tokens include inputs, outputs, and R6's expansion call. The
# per-split reports also include latency based on uncached measurements.

# %%
parent = read_object(sweep / "r6_parent.json")
if parent:
    display(Markdown(f"**R6 uses {parent['method']}** as its parent "
                     f"({parent['validation_accuracy']:.1%} validation accuracy before expansion)."))
comparison = []
for dataset, (label, _) in datasets.items():
    report_dir = sweep / "reports" / dataset
    report = read_object(report_dir / "runs.json")
    for method, row in report.get("runs", {}).items():
        change = row["transitions"]
        low, high = row["accuracy_difference_ci95"]
        correct = change["retained_correct"] + change["helpful"]
        exact = row.get("exact_match")
        comparison.append({
            "Split": label, "Method": method,
            "Correct": f"{correct}/{row['gold_available']}",
            "Exact match": f"{exact:.1%}" if exact is not None else "—",
            "Answer match": f"{row.get('answer_match', row['accuracy']):.1%}",
            "Gained": change["helpful"], "Lost": change["harmful"],
            "Change (pp)": f"{100 * change['net_accuracy_gain']:+.1f}",
            "95% interval (pp)": f"[{100 * low:+.1f}, {100 * high:+.1f}]",
            "Used evidence": f"{row['retrieval_rate']:.1%}",
            "Mean solver tokens": round(row["tokens"]["llm_total_tokens"]),
        })
if comparison:
    display(pd.DataFrame(comparison).set_index(["Split", "Method"]))
else:
    display(Markdown("Scores appear after all seven methods complete a split."))

# %%
for dataset, (label, _) in datasets.items():
    chart = sweep / "reports" / dataset / "figures/accuracy_vs_tokens.png"
    if chart.is_file():
        display(Markdown(f"**{label}**"))
        display(Image(filename=str(chart)))

# %% [markdown]
# ## Where to inspect answers
#
# The experiment writes `runtime.jsonl` and `evaluation.jsonl` for every method.
# Runtime records include the solution, final answer, retrieved theorem or
# chunk IDs, ranking scores, and token counts. Evaluation records include the
# gold answer, grading outcome, and any grading error. Join on `example_id`
# within a split to examine questions a method gained or lost against R0.
#
# [Validation tables and figures](../artifacts/research/r1-r6-sample150/reports/validation/runs.json) ·
# [Hendrycks internal test](../artifacts/research/r1-r6-sample150/reports/internal-test/runs.json) ·
# [MATH-500](../artifacts/research/r1-r6-sample150/reports/math500/runs.json)
