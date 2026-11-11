# %% [markdown]
# # Qwen · No-RAG baseline comparisons
#
# **CSE 592 — When does retrieval help?**
#
# This notebook analyzes saved No-RAG results for the internal-test and MATH-500
# runs, including capped and uncapped conditions. It reads saved generations and
# recorded grading decisions only. Evaluation datasets and training smoke pilots
# are shown separately, with every table retaining its own run and denominator.
#
# Difficulty labels are used only for analysis. Partial runs keep their remaining
# questions visible; missing measurements appear as **—**.

# %%
"""Source template for the saved-results No-RAG notebook and HTML report.

Percent-cell markers divide narrative and executable analysis. Read the full
internal-test run separately from training smoke runs, show pending/partial
status honestly, and export derived tables and figures without model inference.
"""
from pathlib import Path
from collections import Counter
from io import BytesIO
import html
import importlib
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
# Notebook kernels retain imports between runs. Refresh the saved-results helper
# before binding its functions so new columns are available after an update.
import math_rag.no_rag_analysis as no_rag_analysis
importlib.reload(no_rag_analysis)
from math_rag.no_rag_analysis import (
    OUTCOME_COLORS, compare_development_runs, difficulty_summary, export_analysis,
    load_no_rag_run, metric_cards, narrative, plot_difficulty, plot_overview,
)

FULL_RUN = PROJECT / "artifacts/runs/qwen-s0-internal-test"
ANALYSIS = PROJECT / "artifacts/analysis/no_rag"
FIGURES = ANALYSIS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
planned = load_config(PROJECT / "configs/no_rag_internal_test.yaml")
selected_path = PROJECT / planned["data"]["records"]
selected_questions = read_jsonl(selected_path)
expected_count = len(selected_questions)
assert planned["model"]["name"] == "qwen" and planned["model"]["backend"] == "llama_cpp"
assert planned["experiment"]["limit"] is None
assert all(p["split"] == "internal_test" for p in selected_questions)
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

TABLE_STYLE = """<style>
.nr-table-wrap {max-width:100%;overflow-x:auto;margin:6px 0 14px;}
.nr-table-wrap table.nr-table {width:auto!important;table-layout:auto;border-collapse:collapse;
    margin:0!important;font:12px/1.35 system-ui,sans-serif;color:#243447;background:#fff;}
.nr-table-wrap .nr-table th,.nr-table-wrap .nr-table td {padding:5px 9px!important;
    border:0;border-bottom:1px solid #e2e8f0;white-space:nowrap;text-align:right!important;}
.nr-table-wrap .nr-table th {background:#edf2f7;color:#334155;font-size:11px;
    font-weight:600;vertical-align:bottom;border-bottom:2px solid #cbd5e1;}
.nr-table-wrap .nr-table td {font-variant-numeric:tabular-nums;}
.nr-table-wrap .nr-table th:first-child,.nr-table-wrap .nr-table td:first-child {text-align:left!important;}
.nr-table-wrap .nr-table tbody tr:nth-child(even) {background:#f6f8fb;}
.nr-table-wrap .nr-table tbody tr:hover {background:#eaf4fb;}
.nr-run {font:12px/1.5 system-ui,sans-serif;color:#64748b;margin:4px 0;}
.nr-run strong {color:#334155;}
.nr-extra {margin:6px 0 16px;}
.nr-extra summary {cursor:pointer;font-size:12px;font-weight:600;}
.nr-extra h4 {font:600 12px system-ui,sans-serif;margin:12px 0 4px;}
</style>"""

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
    # Keep styling in each output so it survives notebook renderers that isolate cells.
    markup = shown.to_html(index=False, escape=True, na_rep="—", border=0, classes="nr-table")
    for column in shown.columns:
        markup = markup.replace(f"<th>{html.escape(str(column))}</th>",
                                "<th>" + html.escape(str(column)).replace("\n", "<br>") + "</th>")
    return HTML(TABLE_STYLE + '<div class="nr-table-wrap">' + markup + '</div>')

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
# ## 1 · Cross-run baseline comparison
#
# Summaries below cover saved No-RAG runs under `artifacts/runs/`. Internal-test,
# MATH-500, and development pilots are shown separately. Each row describes one
# run; results are never pooled across runs or datasets.
#
# **Confirmed attempted (%)** = correct / all attempted questions.
# **Accuracy graded (%)** = correct / successfully graded questions.
# **Grading coverage (%)** = successfully graded / attempted questions.
# Ungraded attempts retain unknown mathematical correctness. Latency uses live,
# nonreplayed measurements; token summaries use rows with complete backend counters.

# %%
run_dirs = sorted((PROJECT / "artifacts/runs").glob("qwen-s0-*"))
all_runs = []
for run_dir in run_dirs:
    if not run_dir.is_dir():
        continue
    report = load_no_rag_run(run_dir, PROJECT)
    if report is None:
        continue
    name = run_dir.name
    split = report["manifest"]["config"]["data"].get("split", "unknown")
    budget = report["manifest"]["config"]["generation"].get("max_tokens")
    family = "development" if "smoke" in name else "evaluation"
    all_runs.append({
        "run": name,
        "family": family,
        "split": split,
        "status": report["manifest"].get("status"),
        "budget": "uncapped" if budget is None else str(budget),
        "report": report,
    })

def as_row(entry):
    s = entry["report"]["summary"]
    return {
        "Run": entry["run"],
        "Status": entry["status"],
        "Budget": entry["budget"],
        "Attempted / Expected": f"{s['attempted_questions']} / {s['expected_questions']}",
        "Correct / Incorrect / Ungraded": f"{s['correct_questions']} / {s['incorrect_questions']} / {s['ungraded_questions']}",
        "Grading Coverage (%)": None if s["grading_coverage"] is None else round(100 * s["grading_coverage"], 1),
        "Accuracy Graded (%)": None if s["accuracy_among_graded"] is None else round(100 * s["accuracy_among_graded"], 1),
        "Confirmed Attempted (%)": None if s["confirmed_correct_share_of_attempted"] is None else round(100 * s["confirmed_correct_share_of_attempted"], 1),
        "Median Latency (s)": s["live_latency_seconds"]["median"],
        "Mean Total Tokens": s["total_tokens"]["mean"],
        "Truncated": s["truncated_questions"],
        "split": entry["split"],
        "family": entry["family"],
    }

comparison_rows = sorted([as_row(r) for r in all_runs], key=lambda row: row["Run"])

def show_basic_table(title, rows):
    display(Markdown(f"### {title}"))
    if not rows:
        display(Markdown("No saved runs found."))
        return
    shown = [{
        "Output\nbudget": "Uncapped" if row["Budget"] == "uncapped" else f"{int(row['Budget']):,}",
        "Status": row["Status"], "Saved /\nselected": row["Attempted / Expected"],
        "Correct / wrong /\nungraded": row["Correct / Incorrect / Ungraded"],
        "Confirmed /\nattempted": row["Confirmed Attempted (%)"],
        "Accuracy /\ngraded": row["Accuracy Graded (%)"],
        "Grading\ncoverage": row["Grading Coverage (%)"],
        "Median\nlatency (s)": row["Median Latency (s)"],
        "Mean\ntokens": row["Mean Total Tokens"],
    } for row in rows]
    formats = {key: lambda value: f"{value:.1f}%" for key in
               ("Confirmed /\nattempted", "Accuracy /\ngraded", "Grading\ncoverage")}
    formats.update({"Median\nlatency (s)": lambda value: f"{value:,.2f}",
                    "Mean\ntokens": lambda value: f"{value:,.0f}"})
    display(table(shown, formats=formats))

internal_rows = [row for row in comparison_rows if row["family"] == "evaluation" and row["split"] == "internal_test"]
math500_rows = [row for row in comparison_rows if row["family"] == "evaluation" and row["split"] == "math500"]
smoke_rows = [row for row in comparison_rows if row["family"] == "development"]

show_basic_table("Internal-test baseline", internal_rows)
show_basic_table("MATH-500 baseline", math500_rows)
show_basic_table("Smoke pilots", smoke_rows)

evaluation_rows = internal_rows + math500_rows
development_rows = smoke_rows

# %% [markdown]
# ## 2 · Difficulty plots by dataset
#
# **Left: internal-test. Right: MATH-500.** Colors identify the output budget
# consistently across panels. The legend gives saved / selected question counts;
# unfinished runs are labeled partial. Each point summarizes attempted questions
# at that difficulty level, so partial runs may cover a different subset.
#
# The first figure shows confirmed correct / all attempted and grading coverage.
# The second shows median live latency and mean total tokens. Panels in each row
# share a y-axis scale. Missing measurements leave gaps rather than becoming zero.

# %%
difficulty_rows = []
for entry in all_runs:
    for group in difficulty_summary(entry["report"]):
        difficulty_rows.append({"Run": entry["run"], "Status": entry["status"],
                                "Budget": entry["budget"], "split": entry["split"],
                                "family": entry["family"], **group})

from matplotlib.ticker import PercentFormatter, FuncFormatter


def plot_datasets_by_level(metrics, title):
    """Compare saved evaluation runs with one dataset per column and one metric per row."""
    rows = [row for row in difficulty_rows if row["family"] == "evaluation"
            and row["split"] in ("internal_test", "math500")]
    levels = sorted({row["difficulty"] for row in rows},
                    key=lambda value: (value == "Unknown", float(value) if value != "Unknown" else 0))
    budgets = sorted({row["Budget"] for row in rows},
                     key=lambda value: (value == "uncapped", int(value) if value != "uncapped" else 0))
    palette = ["#168a83", "#d07928", "#536ab3", "#a04e84"]
    colors = {budget: palette[index % len(palette)] for index, budget in enumerate(budgets)}
    fig, axes = plt.subplots(len(metrics), 2, figsize=(11.6, 3.3 * len(metrics)),
                             sharex=True, sharey="row", squeeze=False, layout="constrained")
    fig.suptitle(title, fontsize=15, fontweight="bold")
    for column, (split, dataset) in enumerate((("internal_test", "Internal-test"),
                                              ("math500", "MATH-500"))):
        dataset_rows = [row for row in rows if row["split"] == split]
        axes[0, column].set_title(dataset, fontsize=12, pad=12)
        for run in dict.fromkeys(row["Run"] for row in dataset_rows):
            run_rows = [row for row in dataset_rows if row["Run"] == run]
            by_level = {row["difficulty"]: row for row in run_rows}
            first = run_rows[0]
            budget = first["Budget"]
            label = "Uncapped" if budget == "uncapped" else f"{int(budget):,}-token cap"
            saved = sum(row["attempted"] for row in run_rows)
            expected = sum(row["expected"] for row in run_rows)
            unfinished = first["Status"] != "completed"
            label += f" · {saved:,}/{expected:,}" + (" · partial" if unfinished else "")
            for index, (key, ylabel, percent) in enumerate(metrics):
                values = [by_level.get(level, {}).get(key) for level in levels]
                values = [float("nan") if value is None else value * (100 if percent else 1)
                          for value in values]
                axes[index, column].plot(range(len(levels)), values, label=label,
                                         color=colors[budget], marker="o", markersize=5,
                                         linewidth=2, linestyle="--" if budget == "uncapped" else "-")
        for index, (key, ylabel, percent) in enumerate(metrics):
            ax = axes[index, column]
            ax.set_xticks(range(len(levels)), levels)
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", color="#dce4ec", linewidth=.7)
            ax.set_axisbelow(True)
            ax.margins(x=.08)
            if percent:
                ax.set_ylim(0, 105)
                ax.set_yticks([0, 25, 50, 75, 100])
                ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            else:
                ax.set_ylim(bottom=0)
                ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
            if not dataset_rows:
                ax.text(.5, .5, "No saved evaluation run", transform=ax.transAxes,
                        ha="center", va="center", color="#64748b")
        axes[-1, column].set_xlabel("Difficulty level")
        if dataset_rows:
            axes[0, column].legend(loc="lower left" if metrics[0][2] else "upper left",
                                   fontsize=8, frameon=True,
                                   facecolor="white", framealpha=.95)
    return fig

show_figure(plot_datasets_by_level([
    ("confirmed_correct_share_of_attempted", "Confirmed correct / attempted", True),
    ("coverage", "Grading coverage", True),
], "Results by difficulty level"), "datasets_by_level_results")

show_figure(plot_datasets_by_level([
    ("median_latency_s", "Median live latency (seconds)", False),
    ("mean_llm_tokens", "Mean total LLM tokens", False),
], "Cost by difficulty level"), "datasets_by_level_costs")

# %% [markdown]
# ### Latency by difficulty level
#
# Median live latency in seconds, with **internal-test on the left** and
# **MATH-500 on the right**. Both panels share a scale and compare the capped
# and uncapped runs. Cache replay timings are excluded.

# %%
show_figure(plot_datasets_by_level([
    ("median_latency_s", "Median live latency (seconds)", False),
], "Latency by difficulty level"), "datasets_by_level_latency")

# %% [markdown]
# ## 3 · Results and cost by difficulty
#
# For each run, **Expected** counts the selected questions at that difficulty,
# including questions not yet attempted. **Attempted (%)** is attempted / expected;
# **Grading coverage (%)** is graded / attempted. Correct + incorrect + ungraded
# always equals attempted. Difficulty levels are sorted numerically, with missing
# labels shown as **Unknown**.
#
# The reliability tables show truncation, runtime errors, awaiting grading, and
# parse failures. These diagnostics can overlap and must not be added together.
# Latency and token tables include their measurement counts so missing costs are
# visible. A difficulty with no attempts has no measured accuracy or cost.
#
# Each run has a compact main table. Expand **Reliability, timing and tokens**
# below it for the remaining measurements. **Saved / selected** gives attempted
# and expected counts; the first success percentage uses all attempted questions.

# %%
identity_columns = {"Run": "Run", "Status": "Status", "Budget": "Budget", "difficulty": "Difficulty"}
outcome_columns = {
    **identity_columns,
    "expected": "Expected", "attempted": "Attempted", "remaining": "Remaining",
    "completion_fraction": "Attempted (%)", "graded": "Graded",
    "correct": "Correct", "incorrect": "Incorrect", "ungraded": "Ungraded",
    "confirmed_correct_share_of_attempted": "Confirmed attempted (%)",
    "accuracy_among_graded": "Accuracy graded (%)", "coverage": "Grading coverage (%)",
}
reliability_columns = {
    **identity_columns, "attempted": "Attempted", "truncated": "Truncated",
    "runtime_errors": "Runtime errors", "awaiting_grading": "Awaiting grading",
    "parse_failures": "Parse failures", "cache_replays": "Cache replays",
}
cost_columns = {
    **identity_columns, "live_latency_rows": "Live latency rows",
    "mean_latency_s": "Mean latency (s)", "median_latency_s": "Median latency (s)",
    "p95_latency_s": "p95 latency (s)", "usage_rows": "Token usage rows",
    "missing_usage_rows": "Missing token usage rows",
    "mean_input_tokens": "Mean input tokens", "mean_output_tokens": "Mean output tokens",
    "mean_llm_tokens": "Mean total tokens", "total_llm_tokens": "Observed total tokens",
}

def difficulty_table(rows, columns):
    shown = [{label: row[key] for key, label in columns.items()} for row in rows]
    formats = {}
    for key, label in columns.items():
        if key in ("completion_fraction", "confirmed_correct_share_of_attempted",
                   "accuracy_among_graded", "coverage"):
            formats[label] = lambda value: f"{100 * value:.1f}%"
        elif "latency_s" in key:
            formats[label] = lambda value: f"{value:,.2f}"
        elif key.startswith("mean_") or key == "total_llm_tokens":
            formats[label] = lambda value: f"{value:,.1f}"
    return table(shown, formats=formats)

# Display labels are compact; CSV exports retain their full names and run identities.
compact_outcomes = {
    "difficulty": "Level", "saved": "Saved /\nselected",
    "correct": "Correct", "incorrect": "Wrong", "ungraded": "Ungraded",
    "confirmed_correct_share_of_attempted": "Confirmed /\nattempted",
    "accuracy_among_graded": "Accuracy /\ngraded", "coverage": "Grading\ncoverage",
}
compact_reliability = {
    "difficulty": "Level", "remaining": "Remaining", "truncated": "Truncated",
    "runtime_errors": "Runtime\nerrors", "awaiting_grading": "Awaiting\ngrading",
    "parse_failures": "Parse\nfailures", "cache_replays": "Cache\nreplays",
}
compact_latency = {
    "difficulty": "Level", "live_latency_rows": "Live\nrows",
    "mean_latency_s": "Mean (s)", "median_latency_s": "Median (s)",
    "p95_latency_s": "p95 (s)",
}
compact_tokens = {
    "difficulty": "Level", "usage_rows": "Measured\nrows",
    "missing_usage_rows": "Missing\nrows", "mean_input_tokens": "Mean\ninput",
    "mean_output_tokens": "Mean\noutput", "mean_llm_tokens": "Mean\ntotal",
    "total_llm_tokens": "Observed\ntotal",
}

for title, family, split in (
    ("Internal-test evaluation", "evaluation", "internal_test"),
    ("MATH-500 evaluation", "evaluation", "math500"),
    ("Development smoke pilots", "development", None),
):
    rows = [row for row in difficulty_rows
            if row["family"] == family and (split is None or row["split"] == split)]
    display(Markdown(f"### {title}"))
    if not rows:
        display(Markdown("No saved runs found for this section."))
        continue
    for run in dict.fromkeys(row["Run"] for row in rows):
        run_rows = [dict(row, saved=f"{row['attempted']:,} / {row['expected']:,}")
                    for row in rows if row["Run"] == run]
        first = run_rows[0]
        budget = "Uncapped" if first["Budget"] == "uncapped" else f"{int(first['Budget']):,}-token cap"
        display(HTML('<div class="nr-run"><strong>' + html.escape(budget)
                     + '</strong> · ' + html.escape(first["Status"]) + ' · '
                     + html.escape(run) + '</div>'))
        display(difficulty_table(run_rows, compact_outcomes))
        details = []
        for label, columns in (("Reliability", compact_reliability),
                               ("Live latency", compact_latency), ("Token usage", compact_tokens)):
            details.append(f"<h4>{label}</h4>" + difficulty_table(run_rows, columns).data)
        display(HTML(TABLE_STYLE + '<details class="nr-extra"><summary>Reliability, timing and tokens</summary>'
                     + ''.join(details) + '</details>'))

# %% [markdown]
# ## 4 · Conclusions and exports
#
# Combined summaries and the three difficulty tables are exported as CSV/JSON
# under `artifacts/analysis/no_rag/`, with provenance for the saved inputs.
# Side-by-side figures are also saved as PNG and SVG in its `figures/` directory.

# %%
display(Markdown("### Quick takeaway"))
for title, rows in (("Internal-test", internal_rows), ("MATH-500", math500_rows)):
    complete = [row for row in rows if row["Status"] == "completed"
                and row["Confirmed Attempted (%)"] is not None]
    if complete:
        display(Markdown(f"**{title} completed runs:** " + "; ".join(
            f"{row['Run']}: **{row['Confirmed Attempted (%)']:.1f}%** confirmed correct "
            f"over attempted questions ({row['Attempted / Expected']} saved)"
            for row in complete)))

analysis_summary = {
    "all_runs": comparison_rows,
    "by_difficulty": difficulty_rows,
    "evaluation_runs": evaluation_rows,
    "development_runs": development_rows,
    "analysis_environment": analysis_environment,
}
write_json(ANALYSIS / "all_runs_summary.json", analysis_summary)

pd.DataFrame(comparison_rows).to_csv(ANALYSIS / "all_runs_summary.csv", index=False)
for filename, columns in (("difficulty_outcomes.csv", outcome_columns),
                          ("difficulty_reliability.csv", reliability_columns),
                          ("difficulty_costs.csv", cost_columns)):
    export_columns = {"family": "Run family", "split": "Dataset split", **columns}
    pd.DataFrame([{label: row[key] for key, label in export_columns.items()}
                  for row in difficulty_rows], columns=list(export_columns.values())).to_csv(
                      ANALYSIS / filename, index=False)
    print("Saved:", ANALYSIS / filename)

provenance = {
    "analysis_environment": analysis_environment,
    "input_files": {},
}
for entry in all_runs:
    directory = Path(entry["report"]["directory"])
    for name in ("manifest.json", "runtime.jsonl", "evaluation.jsonl", "backend.json"):
        path = directory / name
        if path.exists():
            provenance["input_files"][str(path.relative_to(PROJECT))] = file_hash(path)
write_json(ANALYSIS / "analysis_provenance.json", provenance)

print("Saved:", ANALYSIS / "all_runs_summary.json")
print("Saved:", ANALYSIS / "analysis_provenance.json")
print("Figures:", FIGURES)
print("This notebook did not execute any inference, retrieval, downloads, or training.")

# %% [markdown]
# ### Refresh saved results
#
# Run `math-rag notebook --execute` from the project directory
# with the `finalProject` environment active to rebuild these tables from saved records.
# CSV percentages are stored as fractions (0–1); displayed tables show percentages.
