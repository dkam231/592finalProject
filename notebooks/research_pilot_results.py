# %% [markdown]
# # Qwen retrieval on Hendrycks-Math and MATH-500
#
# The uncapped research experiment compares topic-filtered ProofWiki retrieval
# with the original no-retrieval and dense-retrieval baselines. The held-out
# benchmarks are 1,118 Hendrycks internal-test questions and 500 MATH-500
# questions. The earlier capped validation pilot follows the benchmark results.
#
# Run the cells from the project root or `notebooks/` with the project's
# analysis dependencies installed. `LLM_PROJECT` can point to the checkout
# from another working directory. The cells read saved reports and grades.
#
# [Uncapped validation](../artifacts/research/validation-uncapped-relevance/runs.json) ·
# [Hendrycks internal test](../artifacts/research/internal-test-uncapped-relevance/runs.json) ·
# [MATH-500](../artifacts/research/math500-uncapped-relevance/runs.json) ·
# [Validation workflow](../docs/research_workflow.md)

# %%
from io import BytesIO
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display
import pandas as pd

PROJECT = Path(os.environ.get("LLM_PROJECT", Path.cwd())).expanduser().resolve()
if PROJECT.name == "notebooks" and (PROJECT.parent / "src/math_rag").is_dir():
    PROJECT = PROJECT.parent
if not (PROJECT / "src/math_rag").is_dir():
    raise FileNotFoundError("Set LLM_PROJECT to the project directory.")
sys.path.insert(0, str(PROJECT / "src"))

from math_rag.data import load_problems
from math_rag.io import file_hash, read_json
from math_rag.research_data import comparable, load_attempts
from math_rag.research_report import paired_interval, transition_metrics

REPORT = PROJECT / "artifacts/research/pilot-r0-r3-r4"
report = read_json(REPORT / "runs.json")
runs = report["runs"]
records = PROJECT / runs["R0"]["config"]["data"]["records"]
if file_hash(records) != report["records_sha256"]:
    raise ValueError("The validation records differ from the saved report.")

methods = {"R0": "No retrieval", "R3": "Hybrid retrieval", "R4": "Hybrid + reranking"}
manifests, attempts = {}, {}
for method in methods:
    directory = PROJECT / "artifacts/runs" / f"research-pilot-{method.lower()}"
    system = "S0" if method == "R0" else "S1"
    if file_hash(directory / "manifest.json") != runs[method]["run_manifest_sha256"]:
        raise ValueError(f"The {method} manifest differs from the saved report.")
    manifests[method], attempts[method] = load_attempts(directory, system)

keys = sorted(attempts["R0"])
for method, rows in attempts.items():
    if rows.keys() != attempts["R0"].keys() or len(rows) != runs[method]["gold_available"]:
        raise ValueError(f"The {method} results do not cover the same scored sample.")
    for key in keys:
        comparable(attempts["R0"][key][0], rows[key][0])

grades = {method: [rows[key][1]["correct"] for key in keys] for method, rows in attempts.items()}
scores = {method: [grade is True for grade in values] for method, values in grades.items()}
for method, values in scores.items():
    if sum(values) / len(keys) != runs[method]["accuracy"]:
        raise ValueError(f"The saved {method} grades disagree with the report.")

# %% [markdown]
# ## Uncapped validation and held-out benchmark results
#
# Each row compares the same questions with and without retrieval. The original
# dense runs used either a 2,048-token output cap or uncapped generation with a
# 32,768-token context window. The uncapped topic-filtered validation result
# uses the same 150 questions as the capped validation pilot below.

# %%
def benchmark_row(dataset, method, before, after, count, interval, helpful, harmful):
    return {"Benchmark": dataset, "Retrieval": method, "Questions": count,
            "No retrieval": f"{before / count:.1%} ({before})",
            "With retrieval": f"{after / count:.1%} ({after})",
            "Became correct": helpful, "Lost confirmed correct": harmful,
            "Change (pp)": f"{100 * (after - before) / count:+.1f}",
            "95% interval (pp)": f"[{100 * interval[0]:+.1f}, {100 * interval[1]:+.1f}]"}


def saved_comparison(dataset, method, run):
    transitions = run["transitions"]
    retained = transitions["retained_correct"]
    helpful, harmful = transitions["helpful"], transitions["harmful"]
    return benchmark_row(dataset, method, retained + harmful, retained + helpful,
                         run["gold_available"], run["accuracy_difference_ci95"], helpful, harmful)


benchmarks, examples, latest_reports = [], [], {}
validation_path = PROJECT / "artifacts/research/validation-uncapped-relevance/runs.json"
if validation_path.is_file():
    uncapped_validation = read_json(validation_path)
    if uncapped_validation["records_sha256"] != report["records_sha256"]:
        raise ValueError("The uncapped and capped pilots use different validation questions.")
    benchmarks.append(saved_comparison("Hendrycks validation", "R4-relevant · uncapped",
                                       uncapped_validation["runs"]["R4-relevant"]))
    latest_reports["Hendrycks validation"] = uncapped_validation["runs"]

for slug, filename, label in (("internal-test", "internal_test", "Hendrycks internal test"),
                              ("math500", "math500", "MATH-500")):
    benchmark_records = PROJECT / f"data/splits/{filename}.jsonl"
    questions = {row["example_id"]: row for row in load_problems(benchmark_records)}
    scored_keys = [key for key in sorted(questions) if questions[key]["gold_answer"] is not None]
    for suffix, method_name in (("", "Original dense · capped"), ("-uncapped", "Original dense · uncapped")):
        _, base = load_attempts(PROJECT / f"artifacts/runs/qwen-s0-{slug}{suffix}", "S0")
        _, dense = load_attempts(PROJECT / f"artifacts/runs/qwen-s1-{slug}{suffix}", "S1")
        if base.keys() != questions.keys() or dense.keys() != questions.keys():
            raise ValueError(f"The saved runs do not cover all {label} questions.")
        for key, question in questions.items():
            comparable(base[key][0], dense[key][0])
            if (base[key][0]["question_hash"] != question["question_hash"] or
                    base[key][1]["gold_answer"] != question["gold_answer"] or
                    dense[key][1]["gold_answer"] != question["gold_answer"]):
                raise ValueError(f"Benchmark question or gold answer differs for {key}.")
        before = [base[key][1]["correct"] is True for key in scored_keys]
        after = [dense[key][1]["correct"] is True for key in scored_keys]
        transition = transition_metrics(before, after)
        benchmarks.append(benchmark_row(label, method_name, sum(before), sum(after), len(scored_keys),
                                        paired_interval(before, after, 592), transition["helpful"], transition["harmful"]))
        if suffix == "-uncapped":
            uncapped_base, uncapped_dense = base, dense

    example_methods = [("Original dense · uncapped", uncapped_dense)]
    for suffix, labels in (("r0-r3-r4", ("R3", "R4")), ("uncapped-relevance", ("R4-relevant",))):
        report_path = PROJECT / "artifacts/research" / f"{slug}-{suffix}/runs.json"
        if not report_path.is_file():
            continue
        heldout = read_json(report_path)
        if heldout["records_sha256"] != file_hash(benchmark_records):
            raise ValueError(f"The saved report uses different {label} records.")
        if suffix == "uncapped-relevance":
            latest_reports[label] = heldout["runs"]
        for method in labels:
            run = heldout["runs"][method]
            method_name = "R4-relevant · uncapped" if method == "R4-relevant" else f"{method} · {methods[method]}"
            benchmarks.append(saved_comparison(label, method_name, run))
            if method == "R4-relevant":
                directory = PROJECT / f"artifacts/runs/research-{slug}-r4-relevant-uncapped"
                if file_hash(directory / "manifest.json") != run["run_manifest_sha256"]:
                    raise ValueError(f"The topic-filtered run does not match the saved report for {label}.")
                _, filtered = load_attempts(directory, "S1")
                example_methods.append((method_name, filtered))

    for method_name, retrieved in example_methods:
        candidates = [key for key in scored_keys if uncapped_base[key][1]["correct"] is False
                      and retrieved[key][1]["correct"] is True and retrieved[key][0]["selected_route"] == "RAG"
                      and "[asy]" not in questions[key]["question"]]
        if candidates:
            key = min(candidates, key=lambda key: (len(questions[key]["question"]), key))
            comparable(uncapped_base[key][0], retrieved[key][0])
            examples.append({"Benchmark": label, "Retrieval": method_name, "Question": questions[key]["question"],
                             "No retrieval": uncapped_base[key][0]["parsed_answer"],
                             "With retrieval": retrieved[key][0]["parsed_answer"],
                             "Gold": questions[key]["gold_answer"]})
display(pd.DataFrame(benchmarks).set_index(["Benchmark", "Retrieval"]))

# %% [markdown]
# ### Evidence use and solver tokens in the uncapped runs
#
# Evidence use counts final answers that kept the retrieval route. Mean solver
# tokens include input and output tokens, including both attempts when retried.

# %%
usage = [
    {"Benchmark": dataset, "Run": name, "Used evidence": f"{run['retrieval_rate']:.1%}",
     "Mean solver tokens": round(run["tokens"]["llm_total_tokens"])}
    for dataset, complete_runs in latest_reports.items() for name, run in complete_runs.items()
]
if usage:
    display(pd.DataFrame(usage).set_index(["Benchmark", "Run"]))

# %% [markdown]
# ### Example answers from completed uncapped runs
#
# Each example is the shortest text-only question with a graded baseline miss
# and a confirmed correct retrieval answer for that comparison.

# %%
if examples:
    with pd.option_context("display.max_colwidth", None):
        display(pd.DataFrame(examples).set_index(["Benchmark", "Retrieval"]))

# %% [markdown]
# ## Earlier capped validation pilot
#
# All three runs shared a 2,048-token output cap. R0 used the standard answer
# prompt. R3 combined dense and BM25 search with a compact evidence prompt.
# R4 used the same prompt and reranked the top 20 fused candidates with BGE.
#
# Accuracy is the share of all 150 questions with a confirmed correct answer.
# An ungraded attempt counts as unconfirmed in that denominator. The transition
# table counts changes in confirmed correctness on the same question. Intervals
# come from resampling paired questions 2,000 times with seed 592.

# %%
overview = pd.DataFrame([
    {"Run": method, "Method": name, "Correct": sum(scores[method]),
     "Incorrect": sum(grade is False for grade in grades[method]),
     "Ungraded": sum(grade is None for grade in grades[method]),
     "Hit output cap": manifests[method]["truncated_generations"],
     "Accuracy": f"{runs[method]['accuracy']:.1%}"}
    for method, name in methods.items()
]).set_index("Run")
display(overview)

comparisons = []
for before, after in (("R0", "R3"), ("R0", "R4"), ("R3", "R4")):
    transition = transition_metrics(scores[before], scores[after])
    if before == report["baseline"]:
        low, high = runs[after]["accuracy_difference_ci95"]
    else:
        low, high = paired_interval(scores[before], scores[after], manifests[after]["config"]["seed"])
    comparisons.append({
        "Comparison": f"{before} → {after}", "Became correct": transition["helpful"],
        "Lost confirmed correct": transition["harmful"],
        "Change (pp)": f"{100 * transition['net_accuracy_gain']:+.1f}",
        "95% interval (pp)": f"[{100 * low:+.1f}, {100 * high:+.1f}]",
    })
display(pd.DataFrame(comparisons).set_index("Comparison"))

# %% [markdown]
# The reranked run scored 4.0 percentage points below hybrid retrieval. The
# paired 95% interval spans zero. The ungraded counts include 14, 11, and 14
# truncated generations for R0, R3, and R4 respectively. R4 also had two
# unsupported or unparseable answers.

# %% [markdown]
# ## Why did accuracy fall in the validation pilot?
#
# The evidence prompt introduced `UNDERSPECIFIED` and `CONTRADICTION` as
# possible final answers. Among the answers R0 got right, R3 returned
# `UNDERSPECIFIED` 33 times and R4 returned it 36 times. For a question asking
# how many perfect squares lie between 50 and 250, R3 calculated the square-root
# bounds and then answered `UNDERSPECIFIED` because the references omitted the
# calculation. R0 and R4 both gave the correct answer of 8. The example shows
# how the model sometimes treated the references as a requirement for solving
# the problem. Measuring the prompt's effect separately requires an ablation.

# %% [markdown]
# ## Accuracy by difficulty
#
# R0 had the highest observed accuracy at every difficulty. The groups range
# from 12 to 44 questions, so individual levels provide a descriptive breakdown.

# %%
groups = pd.read_csv(REPORT / "table_e_groups.csv")
difficulty = groups.loc[groups["dimension"] == "difficulty"].copy()
difficulty["level"] = pd.to_numeric(difficulty["value"]).astype(int)
by_level = difficulty.pivot(index="level", columns="system", values="system_accuracy")
counts = difficulty.loc[difficulty["system"] == "R0"].set_index("level")["n"]

fig, ax = plt.subplots(figsize=(8.4, 4.3), layout="constrained")
colors = {"R0": "#17624a", "R3": "#236594", "R4": "#ac4d18"}
for method, name in methods.items():
    ax.plot(by_level.index, 100 * by_level[method], marker="o", linewidth=2,
            label=f"{method} · {name}", color=colors[method])
ax.set_xticks(counts.index, [f"{level}\nn={n}" for level, n in counts.items()])
ax.set(xlabel="Difficulty", ylabel="Confirmed correct (%)", ylim=(0, 100))
ax.grid(axis="y", color="#dce2e8")
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower left", frameon=False)
with BytesIO() as buffer:
    fig.savefig(buffer, format="png", dpi=145)
    display(Image(data=buffer.getvalue(), alt="Accuracy by difficulty. R0 leads at all five levels."))
plt.close(fig)

# %% [markdown]
# ## Token use and measured latency
#
# Total tokens include solver inputs and outputs. Live end-to-end latency uses
# requests with neither generation nor retrieval cache hits. R4 reused the dense,
# sparse, and fusion results for all 150 questions, so the report has zero live
# end-to-end samples for R4. Its reranker stage was timed directly.

# %%
def milliseconds_as_seconds(value):
    return "—" if value is None else f"{value / 1_000:.2f}"


costs = []
for method, run in runs.items():
    timing, tokens = run["latency_ms"], run["tokens"]
    end_to_end = timing["total_end_to_end_ms"]
    costs.append({
        "Run": method, "Mean total solver tokens": f"{tokens['llm_total_tokens']:,.0f}",
        "Mean retrieved context tokens": f"{tokens['retrieved_context_tokens']:,.0f}",
        "Live end-to-end samples": end_to_end["n"],
        "Median end-to-end (s)": milliseconds_as_seconds(end_to_end["median"]),
        "P95 end-to-end (s)": milliseconds_as_seconds(end_to_end["p95"]),
        "Mean reranker (s)": milliseconds_as_seconds(timing["reranker_ms"]["mean"]),
    })
display(pd.DataFrame(costs).set_index("Run"))

# %% [markdown]
# ## Interpretation
#
# On this validation sample, both retrieval configurations had lower accuracy
# and used about twice the solver tokens of R0. The R0 comparison changes both
# prompt format and retrieval, so the observed drop applies to the combined
# configurations. The held-out table shows the available measurements for each
# retrieval configuration.
