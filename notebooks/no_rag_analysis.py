# %% [markdown]
# # Qwen · No-RAG baseline
#
# **CSE 592 — When does retrieval help?**
#
# This notebook analyzes saved generations only. Running its cells never starts
# a model, submits a Slurm job, downloads data, retrains a model, or changes a
# grader decision. The generated run-selection cell chooses either the
# internal-test split or the separate held-out MATH-500 benchmark, with its
# declared capped or uncapped condition. Read the dataset and settings below.
#
# The two development smoke runs appear in their own section. They must not be
# pooled with evaluation results. A missing full run stays **pending**.

# %%
"""Source template for the saved-results No-RAG notebook.

Percent-cell markers divide narrative and executable analysis. Read the selected
evaluation run separately from training smoke runs, show pending/partial
status honestly, and export derived tables and figures without model inference.
"""
from pathlib import Path
from collections import Counter
from io import BytesIO
import html
import json
import os
import sys

PROJECT = Path(os.environ.get("LLM_PROJECT", str(Path.cwd()))).expanduser().resolve()
if PROJECT.name == "notebooks" and not (PROJECT / "src/math_rag").is_dir():
    PROJECT = PROJECT.parent
if not (PROJECT / "src/math_rag").is_dir():
    raise FileNotFoundError("Set LLM_PROJECT to the project directory before opening this notebook")
sys.path.insert(0, str(PROJECT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import HTML, Image, Markdown, display
from math_rag.config import load_config
from math_rag.io import digest, file_hash, read_json, read_jsonl, write_json
from math_rag.no_rag_analysis import (
    OUTCOME_COLORS, compare_development_runs, difficulty_summary, export_analysis,
    load_no_rag_run, metric_cards, narrative, plot_difficulty, plot_overview,
)

# Override with NO_RAG_RUN_DIR / NO_RAG_CONFIG to analyze another run (e.g. uncapped).
FULL_RUN = PROJECT / os.environ.get("NO_RAG_RUN_DIR", "artifacts/runs/qwen-s0-internal-test")
ANALYSIS = PROJECT / os.environ.get("NO_RAG_ANALYSIS_DIR", "artifacts/analysis/no_rag")
FIGURES = ANALYSIS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
planned = load_config(PROJECT / os.environ.get("NO_RAG_CONFIG", "configs/no_rag_internal_test.yaml"))
selected_path = PROJECT / planned["data"]["records"]
selected_questions = read_jsonl(selected_path)
expected_count = len(selected_questions)
assert planned["model"]["name"] == "qwen" and planned["model"]["backend"] == "llama_cpp"
assert planned["experiment"]["limit"] is None
DATASET = "MATH-500" if planned["data"]["split"] == "math500" else "Hendrycks internal-test"
IS_MATH500 = planned["data"]["split"] == "math500"
expected_split = "test" if IS_MATH500 else "internal_test"
assert all(p["split"] == expected_split for p in selected_questions)
if IS_MATH500:
    assert expected_count == 500
    assert all(p["source"] == "HuggingFaceH4/MATH-500" for p in selected_questions)
    heldout_hashes = {p["question_hash"] for p in selected_questions}
    for split in ("train", "validation", "internal_test"):
        assert not heldout_hashes.intersection(
            p["question_hash"] for p in read_jsonl(PROJECT / f"data/splits/{split}.jsonl")), \
            f"MATH-500 overlaps {split}"
LAUNCHER = "scripts/run_no_rag.sh math500" if IS_MATH500 else "scripts/run_no_rag.sh internal-test"
LAUNCH_ARGS = " --uncapped" if planned["generation"]["max_tokens"] is None else ""
full = load_no_rag_run(FULL_RUN, PROJECT)
if full is not None:
    assert full["manifest"]["config"] == planned, "Full run differs from the declared frozen configuration"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "figure.facecolor": "#f8fafc", "axes.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": "#243a53", "text.color": "#10243b",
    "axes.titleweight": "bold", "savefig.dpi": 180,
})

display(HTML("""<style>
table {border-collapse:collapse;font-size:12px;width:100%;margin:12px 0;}
th {background:#e9f0f6;color:#16334a;text-align:left;padding:9px;border-bottom:2px solid #cedce7;}
td {padding:8px 9px;border-bottom:1px solid #e4ebf1;vertical-align:top;}
tr:nth-child(even) {background:#f7fafc;} code {font-size:12px;}
</style>"""))

def table(rows, columns=None, formats=None):
    """Display an escaped, optionally formatted table or an explicit missing-results message."""
    frame = pd.DataFrame(rows, columns=columns)
    if frame.empty:
        display(Markdown("No measured rows are available for this section yet."))
        return
    shown = frame.copy()
    for key, formatter in (formats or {}).items():
        if key in shown:
            shown[key] = shown[key].map(lambda x: "—" if pd.isna(x) else formatter(x))
    display(HTML('<div style="overflow-x:auto;">'
                 + shown.to_html(index=False, escape=True, na_rep="—") + '</div>'))

def show_figure(figure, name):
    """Save a figure as PNG/SVG, display its actual rendered image, and release figure memory."""
    if figure is None:
        return
    figure.savefig(FIGURES / (name + ".png"), bbox_inches="tight")
    figure.savefig(FIGURES / (name + ".svg"), bbox_inches="tight")
    buffer = BytesIO()
    figure.savefig(buffer, format="png", bbox_inches="tight", dpi=140)
    display(Image(data=buffer.getvalue()))
    plt.close(figure)

analysis_environment = {"python_executable": sys.executable, "python_version": sys.version,
                        "pandas": pd.__version__, "matplotlib": matplotlib.__version__}
print("Analysis interpreter:", sys.executable)
print("Inference environment and hardware are read separately from each run manifest.")

# %% [markdown]
# ## 1 · Evaluation dashboard
#
# The dashboard below concerns **only the selected evaluation run**. Before it
# starts, its score and cost fields are empty; development scores are not used
# as substitutes. Partial results remain labeled partial.

# %%
status = "PENDING" if full is None else full["manifest"]["status"].upper()
display(HTML(f"""<div style="background:#10243b;color:white;padding:25px;border-radius:14px;">
<div style="color:#7edbc6;font-size:12px;letter-spacing:2px;">CSE 592 / LOCAL LLM EVALUATION</div>
<h1 style="margin:10px 0;color:white;font-size:30px;">Qwen · No-RAG</h1>
<div style="color:#d4dfeb;">{expected_count:,} {DATASET} questions · Q4_K_M · frozen solver · {status}</div>
</div>"""))
display(HTML(metric_cards(full, expected_count)))
display(Markdown(narrative(full)))
if full:
    for note in full["notes"]:
        display(Markdown("**Data note:** " + note))
else:
    display(Markdown("**Next execution:** in your allocated GPU terminal, run "
                     f"`bash {LAUNCHER}{LAUNCH_ARGS}`. Refresh this notebook after the run "
                     "or after a checkpoint. This notebook will not launch it for you."))

# %% [markdown]
# ### How to read the numbers
#
# - **Primary success rate:** confirmed correct / all attempted questions.
#   Ungraded attempts earn no confirmed success but retain unknown mathematical
#   correctness. A full benchmark score requires every selected question.
# - **Accuracy among graded:** correct / successfully graded. This diagnostic
#   excludes failures and can be optimistic. Read it with grading coverage.
# - **Truncated:** the backend stopped at an output or context limit. These outputs
#   remain ungraded under the recorded scoring protocol.
# - **Latency:** current live per-question wall time, including prompt building
#   and parsing; model/index initialization and warmup are separate. Gold grading
#   is outside the timed inference pipeline. Replayed cache timings are excluded.
# - **Tokens:** actual backend input/output counters. Missing usage is explicit;
#   missing values are never replaced with zero cost.
#
# This notebook reuses recorded grading decisions. It does not regrade, adjust
# prompts, select an output budget, or fit a router using Hendrycks internal-test results.

# %%
if full:
    s = full["summary"]
    metrics = [
        ("Run status", full["manifest"]["status"]),
        ("Attempted / expected", f"{s['attempted_questions']} / {s['expected_questions']}"),
        ("Correct / incorrect / ungraded", f"{s['correct_questions']} / {s['incorrect_questions']} / {s['ungraded_questions']}"),
        ("Primary denominator", f"{s['attempted_questions']} attempted questions, including failures"),
        ("Full benchmark confirmed-correct rate", s["benchmark_accuracy"]),
        ("Graded-only diagnostic denominator", f"{s['graded_questions']} successfully graded questions"),
        ("Confirmed correct / attempted", f"{s['correct_questions']} / {s['attempted_questions']}"),
        ("Mean live latency (s)", s["live_latency_seconds"]["mean"]),
        ("Median live latency (s)", s["live_latency_seconds"]["median"]),
        ("p95 live latency (s)", s["live_latency_seconds"]["p95"]),
        ("Summed measured per-question latency (s)", s["live_latency_seconds"]["total"]),
        ("Mean input / output / total LLM tokens", f"{s['input_tokens']['mean']} / {s['output_tokens']['mean']} / {s['total_tokens']['mean']}"),
        ("Observed total LLM tokens", s["total_tokens"]["total"]),
        ("Rows with / without token counters", f"{s['usage_rows']} / {s['missing_usage_rows']}"),
        ("Runtime errors / parse failures / truncated", f"{s['runtime_errors']} / {s['parse_failures']} / {s['truncated_questions']}"),
        ("Cached replay rows", s["cache_replays"]),
    ]
    table([{"Metric": key, "Observed value": value} for key, value in metrics])

# %% [markdown]
# ## 2 · Outcomes, latency, and token consumption
#
# The outcome counts retain runtime errors and ungraded answers. A concentration
# of truncated responses at the token cap is a completion/coverage limitation,
# rather than evidence of a server exception. The latency curves use live rows
# only and include the work consumed by failed or truncated attempts.

# %%
if full and full["rows"]:
    show_figure(plot_overview(full), "evaluation_overview")
else:
    display(Markdown("**Pending:** these figures will be populated from saved evaluation generations."))

# %% [markdown]
# ## 3 · Difficulty and dataset audit
#
# Gold difficulty and diagram flags are used only for analysis. They are never
# solver inputs or router features. Subject labels are retained when supplied
# by the selected source; missing labels are never invented.

# %%
dataset_counts = Counter("Unknown" if p.get("difficulty") is None else f"{float(p['difficulty']):g}"
                         for p in selected_questions)
table([{"Gold difficulty": key, "Questions in selected evaluation": value}
       for key, value in sorted(dataset_counts.items())])
print("Selected examples flagged as diagram-dependent:",
      sum(bool(p.get("metadata", {}).get("diagram_dependent")) for p in selected_questions))
if full and full["rows"]:
    table(difficulty_summary(full), formats={"accuracy_among_graded": lambda v: f"{v:.1%}",
                                           "coverage": lambda v: f"{v:.1%}",
                                           "median_latency_s": lambda v: f"{v:.2f}",
                                           "mean_llm_tokens": lambda v: f"{v:,.1f}"})
    show_figure(plot_difficulty(full), "evaluation_difficulty")

# %% [markdown]
# ## 4 · Failure inspection
#
# Open the examples below to inspect the question, final-answer extraction,
# recorded gold, stop reason, and the tail of the raw generation. Their labels
# come from saved output records. An unfinished response is not repaired or
# silently turned into a negative router training label here.

# %%
if full:
    failures = [row for row in full["rows"] if row["outcome"] != "Correct"]
    table([{key: row.get(key) for key in ("example_id", "outcome", "difficulty", "finish_reason",
                                         "llm_output_tokens", "parsed_answer", "gold_answer", "scoring_error")}
           for row in failures[:30]])
    for row in failures[:8]:
        details = ("QUESTION\n" + row["question"] + "\n\nPARSED ANSWER\n" + str(row["parsed_answer"])
                   + "\n\nRECORDED GOLD\n" + str(row["gold_answer"])
                   + "\n\nRAW GENERATION TAIL\n" + (row.get("raw_answer") or "")[-2200:])
        display(HTML('<details style="margin:12px 0;border:1px solid #dce4ec;padding:12px;border-radius:8px;">'
                     + '<summary>' + html.escape(row["outcome"] + " · " + row["example_id"]) + '</summary>'
                     + '<pre style="white-space:pre-wrap;font-size:12px;">' + html.escape(details) + '</pre></details>'))
else:
    display(Markdown("No evaluation failure cases are available yet."))

# %% [markdown]
# ## 5 · Recorded protocol and hardware
#
# The declared configuration selects all questions from the displayed dataset,
# Qwen Q4_K_M, temperature zero, seed 592, disabled Qwen thinking, and live
# execution. The table shows the actual output cap and context window.
# Checkpoint, backend,
# data, and configuration hashes make changes visible. Keep this condition fixed
# when comparing it with future Always-RAG or Adaptive-RAG results.

# %%
protocol = full["manifest"]["config"] if full else planned
table([
    {"Setting": "Model", "Value": protocol["model"]["name"]},
    {"Setting": "Dataset file", "Value": protocol["data"]["records"]},
    {"Setting": "Dataset file SHA-256", "Value": file_hash(selected_path)},
    {"Setting": "Selected question count", "Value": expected_count},
    {"Setting": "Max output tokens", "Value": protocol["generation"]["max_tokens"]},
    {"Setting": "Context size", "Value": protocol["model"]["context_size"]},
    {"Setting": "Generation settings", "Value": json.dumps(protocol["generation"], sort_keys=True)},
    {"Setting": "Seed", "Value": protocol["seed"]},
    {"Setting": "Qwen thinking", "Value": protocol["model"]["qwen_thinking"]},
    {"Setting": "Cache replay", "Value": "disabled for this live condition"},
])
if full:
    table([{"Session": i, "Model revision": b["identity"]["revision"],
            "Checkpoint SHA-256": b["identity"]["checkpoint_sha256"],
            "Backend SHA-256": b["identity"]["executable_sha256"],
            "Offloaded layers": str(b["identity"].get("gpu_offload_evidence")),
            "Load seconds": b["model_load_ms"] / 1000,
            "Warmup seconds": b["warmup_ms"] / 1000}
           for i, b in enumerate(full["backends"], 1)])
    display(HTML('<details><summary>Recorded inference environment</summary><pre>'
                 + html.escape(json.dumps(full["manifest"]["environment"], indent=2)) + '</pre></details>'))
    if full["rows"]:
        assert all(not row["retrieved_chunk_ids"] and row["retrieval_index_hash"] is None
                   and row["embedding_ms"] == row["search_ms"] == 0 for row in full["rows"])
        print("Saved No-RAG records show zero retrieval work.")

# %% [markdown]
# ## 6 · Development diagnostics — separate from evaluation
#
# These are the two already completed **10-question training-pilot** runs.
# They test infrastructure and output-budget behavior; they are not independent
# samples and are not final benchmark estimates. Both use the same questions,
# checkpoint, prompts, and generation settings except the token budget.

# %%
development = []
for label, name in (("2,048-token pilot", "qwen-s0-smoke"), ("4,096-token pilot", "qwen-s0-smoke-4096")):
    report = load_no_rag_run(PROJECT / "artifacts/runs" / name, PROJECT)
    if report is not None:
        assert all(row["split"] == "train" for row in report["rows"])
        development.append((label, report))
table([{
    "Development condition": label, "Attempted": r["summary"]["attempted_questions"],
    "Correct": r["summary"]["correct_questions"], "Incorrect": r["summary"]["incorrect_questions"],
    "Ungraded": r["summary"]["ungraded_questions"], "Truncated": r["summary"]["truncated_questions"],
    "Grading coverage": r["summary"]["grading_coverage"],
    "Accuracy among graded": r["summary"]["accuracy_among_graded"],
    "Generated tokens": r["summary"]["output_tokens"]["total"],
    "Mean live latency (s)": r["summary"]["live_latency_seconds"]["mean"],
    "p95 live latency (s)": r["summary"]["live_latency_seconds"]["p95"],
} for label, r in development], formats={
    "Grading coverage": lambda v: f"{v:.1%}", "Accuracy among graded": lambda v: f"{v:.1%}",
    "Generated tokens": lambda v: f"{v:,.0f}",
    "Mean live latency (s)": lambda v: f"{v:.2f}", "p95 live latency (s)": lambda v: f"{v:.2f}"})

if len(development) == 2:
    paired = compare_development_runs(development[0][1], development[1][1])
    extra = sum(r["extra_output_tokens"] for r in paired)
    additional_graded = sum(r["before_outcome"] not in ("Correct", "Incorrect")
                            and r["after_outcome"] in ("Correct", "Incorrect") for r in paired)
    display(Markdown(
        f"**Observed development result:** the larger budget used **{extra:,} additional generated tokens** "
        f"and produced **{additional_graded} additional graded final answers** on these same {len(paired)} questions. "
        "This motivates retaining the original 2,048-token condition for the declared internal test. "
        "It does not establish that every longer-output configuration is ineffective."))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    labels = [label for label, _ in development]
    bottom = [0, 0]
    for outcome in ("Correct", "Incorrect", "Truncated", "Ungraded", "Runtime error"):
        values = [r["summary"]["outcomes"].get(outcome, 0) for _, r in development]
        if any(values):
            axes[0].bar(labels, values, bottom=bottom, label=outcome, color=OUTCOME_COLORS[outcome])
            bottom = [a + b for a, b in zip(bottom, values)]
    axes[0].set(title="Development outcomes · same ten questions", ylabel="Questions")
    axes[0].legend(fontsize=8)
    counts = [r["summary"]["output_tokens"]["total"] for _, r in development]
    axes[1].bar(labels, counts, color=["#2877aa", "#e0a33d"])
    for i, value in enumerate(counts):
        axes[1].text(i, value, f"{value:,.0f}", ha="center", va="bottom")
    axes[1].set(title="Actual generated tokens", ylabel="Output tokens across ten questions")
    show_figure(fig, "development_budget_comparison")
    table(paired)
    overview = plot_overview(development[0][1])
    overview.suptitle("Development training pilot · Qwen No-RAG · 2,048-token budget",
                      fontsize=15, fontweight="bold")
    show_figure(overview, "development_2048_overview")
    difficulty_figure = plot_difficulty(development[0][1])
    difficulty_figure.suptitle("Development training pilot · difficulty diagnostics only",
                              fontsize=14, fontweight="bold")
    show_figure(difficulty_figure, "development_2048_difficulty")
elif not development:
    display(Markdown("No saved development runs were found; no diagnostic results are fabricated."))

# %% [markdown]
# ## 7 · Conclusions and exports
#
# The paragraph below is derived from the selected full-run records. Pending and
# partial runs are identified explicitly. PNG/SVG figures and CSV/JSON analysis
# artifacts are saved under the selected analysis directory printed below.
# The full raw generations,
# backend responses, and original evaluation records remain untouched.

# %%
display(Markdown(narrative(full)))
if full is not None:
    exported = export_analysis(full, ANALYSIS / planned["data"]["split"])
    print("Full-run analysis exports:", exported)
else:
    print("Evaluation exports pending; no test measurements have been invented.")
for label, report in development:
    export_analysis(report, ANALYSIS / "development" / Path(report["directory"]).name)
provenance = {
    "analysis_environment": analysis_environment,
    "selected_data_sha256": file_hash(selected_path),
    "declared_configuration": planned,
    "full_run_present": full is not None,
    "full_run_status": None if full is None else full["manifest"]["status"],
    "input_files": {},
}
for report in ([full] if full else []) + [r for _, r in development]:
    directory = Path(report["directory"])
    for name in ("manifest.json", "runtime.jsonl", "evaluation.jsonl", "backend.json"):
        path = directory / name
        if path.exists():
            provenance["input_files"][str(path.relative_to(PROJECT))] = file_hash(path)
write_json(ANALYSIS / "analysis_provenance.json", provenance)
print("Figures:", FIGURES)
print("This notebook did not execute any inference, retrieval, downloads, or training.")

# %% [markdown]
# ### Refresh after execution
#
# In the same terminal, with `finalProject` activated, use the command below.
# This executes the analysis cells and writes a rendered notebook. It does not
# launch the baseline. Alternatively, open the `.ipynb`
# in your notebook editor, select your `finalProject` kernel, and run all cells.
# Review coverage/failure cases before reporting an accuracy denominator. Do not
# change the evaluation protocol in response to internal-test performance.

# %%
report_args = " --math500" if IS_MATH500 else ""
report_args += LAUNCH_ARGS
display(Markdown(f"```bash\nmath-rag notebook{report_args} --execute\n```"))
