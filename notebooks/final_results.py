# %% [markdown]
# # Know, Search or Ask: final results
#
# Does retrieving ProofWiki evidence help a frozen Qwen3.5-4B (Q4_K_M) solve
# competition math? We compare individual retrieval methods, an early-stopping
# vote, and question-only routers that choose whether to search at all.
#
# This notebook gathers every reported metric in one place. It reads saved
# result files only: it never runs a model, regrades an answer or tunes a
# setting. Rebuild it with outputs from the project root:
#
# ```bash
# python -m math_rag notebook --execute
# ```
#
# **Accuracy** is confirmed-correct answers divided by all questions in the split,
# so ungraded and truncated attempts count as wrong. Answers are graded by
# normalized exact match or mathematical equivalence through Math-Verify.
#
# | Section | What it answers |
# | --- | --- |
# | 1. Run status | Which saved runs are complete. |
# | 2. Headline results | R0 against the best single method, the vote replay and the live vote. |
# | 3. Retrieval sweep R0–R6 | Accuracy, gains and losses against R0, evidence use, tokens and latency per method. |
# | 4. Vote replays | Majority votes over saved answers, in three orders, with agreement levels. |
# | 5. Live adaptive vote | The early-stopping vote run live, with paired statistics and cost. |
# | 6. Accuracy by difficulty | Where the live vote's gains come from. |
# | 7. Generation budgets and topic-filtered retrieval | The earlier S0/S1 capped and uncapped runs, and R4-relevant. |
# | 8. Pilots | The early 150-question validation pilots. |
# | 9. Latency | Seconds per question for R0, each retrieval method and the live vote. |
# | 10. Ablation: the vote without R1 | Whether dropping the always-called second voter saves cost. |
# | 11. Follow-ups after the vote | A verifier, a symbolic fallback and self-consistency, tested on MATH-500. |
# | 12. Error analysis on MATH-500 misses | Exact answer checks and a small prompt pilot; diagnostics only. |
# | 13. Router features: BGE vs TF-IDF | Whether BGE question embeddings predict when a strategy helps better than TF-IDF. |
# | 14. When to search on MATH-500 | The original live S2 run, reuse of its classifier, and seven strategy-specific routers. |
# | 15. Caveats | What each number supports. |
#
# Tables and figures are also saved under `artifacts/analysis/final/`.

# %%
import json
import os
from collections import Counter
from io import BytesIO
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Image, Markdown, display

project = Path(os.environ.get("LLM_PROJECT", Path.cwd())).expanduser().resolve()
if project.name == "notebooks" and (project.parent / "src/math_rag").is_dir():
    project = project.parent
if not (project / "src/math_rag").is_dir():
    raise FileNotFoundError("Set LLM_PROJECT to the project checkout.")
if str(project / "src") not in sys.path:
    sys.path.insert(0, str(project / "src"))

from math_rag.research_data import load_attempts
from math_rag.research_report import _score, paired_interval
from math_rag.voting import mcnemar_exact

RESEARCH = project / "artifacts/research"
SWEEP = RESEARCH / "r1-r6-sample150"
RUNS = project / "artifacts/runs"
EXPORT = project / "artifacts/analysis/final"
(EXPORT / "figures").mkdir(parents=True, exist_ok=True)

SPLITS = {"validation": ("Hendrycks validation", 150), "internal-test": ("Hendrycks internal test", 1118),
          "math500": ("MATH-500", 500)}
HELD_OUT = ("internal-test", "math500")
METHODS = ("R0", "R1", "R2", "R3", "R4", "R5", "R6")
VOTERS = METHODS[1:]
METHOD_LABELS = {"R0": "R0 · No retrieval", "R1": "R1 · Dense, compact evidence prompt", "R2": "R2 · BM25",
                 "R3": "R3 · Dense and BM25 with reciprocal rank fusion",
                 "R4": "R4 · R3 with cross-encoder reranking", "R5": "R5 · Whole-theorem hybrid retrieval",
                 "R6": "R6 · R5 with query expansion"}
REPLAYS = {"r1-r2-r3-r4-r5-r6": "Six-method replay, R1–R6 order",
           "r5-r1-r6-r2-r3-r4": "Six-method replay, validation-ranked order",
           "r0-r1-r2-r3-r4-r5-r6": "Seven-method replay, including R0"}
RANKED = "r5-r1-r6-r2-r3-r4"
SEED = 592  # Same bootstrap seed as the saved summaries.

pd.set_option("display.max_colwidth", None)


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def read_jsonl(path):
    """Read complete lines only: a live job may be part-way through writing the last one."""
    path, rows = Path(path), []
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.endswith("\n") and line.strip()]
    return rows


def saved_attempts(directory, system):
    manifest = read_json(directory / "manifest.json") or {}
    if manifest.get("status") != "completed":
        return {}
    if not all((directory / name).is_file() for name in ("runtime.jsonl", "evaluation.jsonl")):
        return {}
    return load_attempts(directory, system)[1]


def pct(value, digits=2):
    return "—" if value is None else f"{100 * value:.{digits}f}%"


def points(value):
    return "—" if value is None else f"{100 * value:+.1f}"


def interval(ci):
    return "—" if not ci else f"[{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]"


def p_value(p):
    return "—" if p is None else (f"{p:.2e}" if p < 1e-3 else f"{p:.3f}")


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def show_table(frame, name, index):
    if frame.empty:
        display(Markdown("_Awaiting saved results._"))
        return
    frame.to_csv(EXPORT / f"{name}.csv", index=False)
    display(frame.set_index(index))


# Chart style: one axis per chart, light grid, the reference palette's first two
# categorical slots (validated for colour-vision deficiency) and a neutral grey baseline.
BLUE, ORANGE, GREY, INK, MUTED, GRID = "#257de0", "#f47230", "#7a7a7a", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK, "axes.titlesize": 10.5,
                     "axes.titleweight": "bold", "xtick.color": MUTED, "ytick.color": INK, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def show_figure(fig, name):
    for suffix in ("png", "svg"):
        fig.savefig(EXPORT / "figures" / f"{name}.{suffix}", bbox_inches="tight", dpi=160)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    display(Image(data=buffer.getvalue()))


def label_points(ax, items, size=8.5):
    """Name each (label, x, y) point, trying right, left, above, then below so labels never collide."""
    fig = ax.figure
    fig.canvas.draw()
    marks = [ax.transData.transform((x, y)) for _, x, y in items]
    scale, boxes = fig.dpi / 72, []
    width_per_char, height, gap = 0.6 * size * scale, 1.25 * size * scale, 6 * scale
    for index, ((name, x, y), (px, py)) in enumerate(zip(items, marks)):
        width = width_per_char * len(name)
        for (dx, dy), ha, va in (((gap, 0), "left", "center"), ((-gap, 0), "right", "center"),
                                 ((0, gap), "center", "bottom"), ((0, -gap), "center", "top")):
            left = px + dx - {"left": 0, "right": width, "center": width / 2}[ha]
            bottom = py + dy - {"bottom": 0, "top": height, "center": height / 2}[va]
            box = (left, bottom, left + width, bottom + height)
            hits_label = any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in boxes)
            hits_mark = any(box[0] - 5 * scale < mx < box[2] + 5 * scale and box[1] - 5 * scale < my < box[3] + 5 * scale
                            for other, (mx, my) in enumerate(marks) if other != index)
            if not (hits_label or hits_mark):
                break
        boxes.append(box)
        ax.annotate(name, (x, y), xytext=(dx / scale, dy / scale), textcoords="offset points", ha=ha, va=va,
                    fontsize=size, color=INK)


reports = {split: (read_json(SWEEP / "reports" / split / "runs.json") or {}).get("runs", {}) for split in SPLITS}
replays = {(order, split): read_json(SWEEP / "vote" / order / split / "summary.json") or {}
           for order in REPLAYS for split in SPLITS}
replay_rows = {split: {row["example_id"]: row for row in read_jsonl(SWEEP / "vote" / RANKED / split / "votes.jsonl")}
               for split in HELD_OUT}
policy = read_json(SWEEP / "adaptive-vote/policy.json") or {}
r0_attempts = {split: saved_attempts(SWEEP / "runs" / split / "r0", "S0") for split in HELD_OUT}

# %% [markdown]
# ## 1. Run status
#
# Every sweep method must be complete on a split before its scores are reported.
# The live-vote rows say how many questions each live run saved; a run that is not
# complete is reported as partial wherever it appears.

# %%
status = []
for split, (label, expected) in SPLITS.items():
    for method in METHODS:
        folder = SWEEP / "runs" / split / method.lower()
        manifest = read_json(folder / "manifest.json") or {}
        saved = len(read_jsonl(folder / "evaluation.jsonl"))
        status.append({"Run": f"Sweep {method}", "Split": label, "Saved": f"{saved:,}/{expected:,}",
                       "Status": manifest.get("status", "missing")})
for split in HELD_OUT:
    label, expected = SPLITS[split]
    folder = SWEEP / "adaptive-vote" / split
    manifest = read_json(folder / "manifest.json") or {}
    saved = len(read_jsonl(folder / "votes.jsonl"))
    status.append({"Run": "Live adaptive vote", "Split": label, "Saved": f"{saved:,}/{expected:,}",
                   "Status": manifest.get("status", "missing")})
status = pd.DataFrame(status)
incomplete = status[status["Status"] != "completed"]
display(Markdown(f"**{(status['Status'] == 'completed').sum()} of {len(status)} runs are complete.**"
                 + ("" if incomplete.empty else " Not complete: "
                    + "; ".join(f"{r.Run} on {r.Split} ({r.Saved}, {r.Status})" for r in incomplete.itertuples())
                    + ".")))
show_table(status.pivot(index="Run", columns="Split", values="Saved").fillna("—").reset_index(), "run_status", "Run")

# %%
# Live-vote metrics, recomputed from the saved per-question decisions so a partial run
# can be compared with R0 and the replay on exactly the questions it has finished.
def live_vote(split):
    folder = SWEEP / "adaptive-vote" / split
    manifest, votes = read_json(folder / "manifest.json") or {}, read_jsonl(folder / "votes.jsonl")
    if not votes:
        return None
    base, replay = r0_attempts[split], replay_rows[split]
    ids = {v["example_id"] for v in votes}
    if not ids <= base.keys() or not ids <= replay.keys():
        return None
    r0 = [_score(base[v["example_id"]]) for v in votes]
    voted = [v["correct"] is True for v in votes]
    gains = sum(v and not b for b, v in zip(r0, voted))
    losses = sum(b and not v for b, v in zip(r0, voted))
    n, expected = len(votes), SPLITS[split][1]
    return {
        "split": split, "questions": n, "expected": expected,
        "complete": manifest.get("status") == "completed" and n == expected,
        "votes": votes, "r0": r0, "voted": voted,
        "vote_correct": sum(voted), "r0_correct": sum(r0),
        "replay_correct": sum(replay[v["example_id"]]["correct"] for v in votes),
        "gains": gains, "losses": losses, "delta": (sum(voted) - sum(r0)) / n,
        "ci": paired_interval(r0, voted, SEED), "p": mcnemar_exact(gains, losses),
        "mean_passes": mean(len(v["calls"]) for v in votes),
        "passes": dict(sorted(Counter(len(v["calls"]) for v in votes).items())),
        "tokens_vote": mean(v["llm_total_tokens"] for v in votes),
        "tokens_r0": mean(base[v["example_id"]][0]["llm_total_tokens"] or 0 for v in votes),
        "tokens_replay": mean(replay[v["example_id"]]["tokens"] for v in votes),
        "seconds_vote": mean(v["elapsed_ms"] for v in votes) / 1000,
        "seconds_r0": mean(base[v["example_id"]][0]["total_end_to_end_ms"] or 0 for v in votes) / 1000,
        "chosen": Counter(v["chosen_method"] for v in votes),
    }


live = {split: live_vote(split) for split in HELD_OUT}

# %% [markdown]
# ## 2. Headline results
#
# The best single method is the most accurate of R1–R6 on that split, which is
# chosen after seeing the held-out results, so it is an optimistic reference. The
# replay votes over answers saved by the sweep; the live vote generated its
# answers afresh with the same frozen settings.

# %%
def best_single_cell(split):
    runs = reports[split]
    candidates = (m for m in VOTERS if m in runs)
    method = max(candidates, key=lambda m: runs[m]["accuracy"], default=None)
    return f"{pct(runs[method]['accuracy'])} ({method})" if method else "—"


def live_cell(split):
    result = live[split]
    if result is None:
        return "awaiting paired records"
    accuracy = pct(result["vote_correct"] / result["questions"])
    if result["complete"]:
        return accuracy
    return f"{accuracy} on {result['questions']:,}/{result['expected']:,} so far (R0: {pct(result['r0_correct'] / result['questions'])})"


headline = [{"Condition": "R0 no retrieval",
             **{SPLITS[s][0]: pct(reports[s].get("R0", {}).get("accuracy")) for s in HELD_OUT}},
            {"Condition": "Best single retrieval method",
             **{SPLITS[s][0]: best_single_cell(s) for s in HELD_OUT}},
            {"Condition": "Full six-method vote, validation-ranked replay",
             **{SPLITS[s][0]: pct(replays[(RANKED, s)].get("vote_accuracy")) for s in HELD_OUT}},
            {"Condition": "Live adaptive vote", **{SPLITS[s][0]: live_cell(s) for s in HELD_OUT}}]
show_table(pd.DataFrame(headline), "headline", "Condition")

for split in HELD_OUT:
    result = live[split]
    if result is None:
        continue
    scope = "" if result["complete"] else f" (partial: {result['questions']:,} of {result['expected']:,} questions)"
    saving = 1 - result["tokens_vote"] / result["tokens_replay"]
    display(Markdown(
        f"**{SPLITS[split][0]}{scope}:** the live vote solved **{result['vote_correct']:,}/{result['questions']:,}**, "
        f"against **{result['r0_correct']:,}** for R0 (**{points(result['delta'])} points**, paired 95% bootstrap "
        f"interval {interval(result['ci'])}, exact McNemar p = {p_value(result['p'])}). It averaged "
        f"**{result['mean_passes']:.2f} voter passes** and **{result['tokens_vote']:,.0f} tokens** per question, "
        f"**{saving:.1%} fewer tokens** than the six-method replay on the same questions."))

# %% [markdown]
# ## 3. Retrieval sweep R0–R6
#
# All seven methods ran on the same questions with a 32,768-token context and no
# separate output cap. R1–R6 share an answer-first prompt with up to four pieces of
# evidence within 1,200 tokens; when no evidence fits, Qwen gets the R0 prompt.
# R6's parent (R5) was chosen on validation, so R6's validation score is
# exploratory. The vote rows combine saved answers by exact or symbolic
# equivalence; when clusters tie, the earliest method in the order wins.

# %%
parent = read_json(SWEEP / "r6_parent.json")
if parent:
    display(Markdown(f"R6 uses **{parent['method']}** as its parent "
                     f"({parent['validation_accuracy']:.2%} validation accuracy before query expansion)."))
sweep_table = [{"Method": METHOD_LABELS[m], **{f"{SPLITS[s][0]} ({SPLITS[s][1]:,})": pct(reports[s].get(m, {}).get("accuracy"))
                                                for s in SPLITS}} for m in METHODS]
sweep_table += [{"Method": name, **{f"{SPLITS[s][0]} ({SPLITS[s][1]:,})": pct(replays[(order, s)].get("vote_accuracy"))
                                    for s in SPLITS}} for order, name in REPLAYS.items()]
show_table(pd.DataFrame(sweep_table), "sweep_accuracy", "Method")

# %% [markdown]
# Per-split detail. *Gained* and *lost* count questions a method got right where R0
# was wrong, and the reverse. The 95% interval resamples matched questions.
# *Used evidence* is the share of questions where at least one piece of evidence
# fit the prompt. Tokens include input, output and R6's expansion call. Latency is
# mean model-generation time from uncached calls.

# %%
for split, (label, _) in SPLITS.items():
    rows = []
    for method, run in reports[split].items():
        change = run["transitions"]
        generation = (run.get("latency_ms") or {}).get("llm_generation_ms") or {}
        rows.append({
            "Method": method, "Correct": f"{change['retained_correct'] + change['helpful']}/{run['gold_available']}",
            "Accuracy": pct(run["accuracy"]), "Gained": change["helpful"], "Lost": change["harmful"],
            "Change vs R0 (pp)": points(change["net_accuracy_gain"]) if method != "R0" else "—",
            "95% interval (pp)": interval(run["accuracy_difference_ci95"]) if method != "R0" else "—",
            "Used evidence": pct(run["retrieval_rate"], 1),
            "Mean evidence tokens": round(run["tokens"]["retrieved_context_tokens"]),
            "Mean total tokens": round(run["tokens"]["llm_total_tokens"]),
            "Mean generation s": "—" if generation.get("mean") is None else round(generation["mean"] / 1000, 1),
            "Parse failures": pct(run["parse_failure_rate"], 1)})
    display(Markdown(f"**{label}**"))
    show_table(pd.DataFrame(rows), f"sweep_detail_{split}", "Method")

# %%
sweep_splits = [split for split in SPLITS if "R0" in reports[split]]
columns = max(1, len(sweep_splits))
fig, (axes,) = plt.subplots(1, columns, figsize=(4 * columns, 3.8), sharey=True, squeeze=False)
order = list(METHODS) + ["Replay", "Live vote"]
for ax, split in zip(axes, sweep_splits):
    label, n = SPLITS[split]
    values = {method: run["accuracy"] for method, run in reports[split].items()}
    if replay := replays[(RANKED, split)]:
        values["Replay"] = replay["vote_accuracy"]
    result = live.get(split)
    if result and result["complete"]:
        values["Live vote"] = result["vote_correct"] / result["questions"]
    best = max((m for m in VOTERS if m in values), key=values.get, default=None)
    ax.axvline(values["R0"], color=GREY, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    for y, key in enumerate(order):
        if key not in values:
            continue
        colour, marker = ((GREY, "o") if key == "R0" else (BLUE, "o") if key in VOTERS
                          else (ORANGE, "s") if key == "Replay" else (ORANGE, "D"))
        ax.scatter(values[key], y, s=58, color=colour, marker=marker, edgecolor="white", linewidth=1.5, zorder=3)
        if key in ("R0", best, "Replay", "Live vote"):
            ax.annotate(pct(values[key], 1), (values[key], y), xytext=(7, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK)
    ax.set_title(f"{label} ({n:,})", loc="left")
    ax.set_xlabel("Accuracy")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlim(min(values.values()) - 0.015, max(values.values()) + 0.03)
axes[0].set_yticks(range(len(order)), ["R0 no retrieval", *VOTERS, "Vote replay", "Live vote"])
axes[0].invert_yaxis()
handles = [plt.Line2D([], [], color=c, marker=m, linestyle="", markersize=7) for c, m in
           ((GREY, "o"), (BLUE, "o"), (ORANGE, "s"), (ORANGE, "D"))]
fig.legend(handles, ["R0 baseline (dashed line)", "Single retrieval method", "Six-method replay, validation-ranked",
                     "Live adaptive vote (complete splits)"], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
fig.suptitle("Accuracy by retrieval and voting method", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
if sweep_splits:
    show_figure(fig, "accuracy_by_method")
else:
    plt.close(fig)

# %% [markdown]
# ## 4. Vote replays
#
# Each replay votes over the answers the sweep already saved, so it costs the sum
# of all its voters' tokens. The validation-ranked order was chosen on validation,
# so its validation score is in-sample. *Oracle* is the share of questions where
# at least one voter was right: the ceiling for any vote over these methods.

# %%
rows = []
for order, name in REPLAYS.items():
    for split, (label, _) in SPLITS.items():
        summary = replays[(order, split)]
        if not summary:
            continue
        # The seven-method replay saved its R0 comparison as "vote_vs_first" (R0 votes first there).
        base = summary.get("vote_vs_baseline") or summary["vote_vs_first"]
        best = summary["vote_vs_best_single"]
        rows.append({"Replay": name, "Split": label, "Accuracy": pct(summary["vote_accuracy"]),
                     "vs R0 (pp)": points(base["delta"]), "vs R0 95% interval": interval(base["ci95"]),
                     "vs R0 McNemar p": p_value(base["mcnemar_p"]),
                     "Best single": f"{summary['best_single_method']} {pct(summary['method_accuracy'][summary['best_single_method']])}",
                     "vs best single (pp)": points(best["delta"]), "vs best single p": p_value(best["mcnemar_p"]),
                     "Oracle": pct(summary["oracle_any_correct"]),
                     "Mean total tokens": round(summary["mean_tokens_vote"])})
show_table(pd.DataFrame(rows), "vote_replays", ["Replay", "Split"])

# %% [markdown]
# **Agreement as a confidence signal.** In the validation-ranked replay, the more
# voters agree on the winning answer, the more likely it is right. *Coverage* is
# the share of questions with at least that many agreeing votes, and *selective
# accuracy* is accuracy on that subset.

# %%
rows = []
for split in HELD_OUT:
    for level in replays[(RANKED, split)].get("agreement", []):
        rows.append({"Split": SPLITS[split][0], "Winning votes": level["winner_votes"],
                     "Questions": level["questions"], "Accuracy": pct(level["accuracy"], 1),
                     "Coverage at ≥ this level": pct(level["coverage_if_answer_at_least"], 1),
                     "Selective accuracy at ≥ this level": pct(level["selective_accuracy_at_least"], 1)})
show_table(pd.DataFrame(rows), "vote_agreement", ["Split", "Winning votes"])

# %% [markdown]
# ## 5. Live adaptive vote
#
# The policy was fitted on the 150 saved validation answers per method only. It
# ranks the voters by validation accuracy and picks the stopping rule with the
# highest validation accuracy, then the fewest tokens. The vote stops once that
# many answers agree, once the leader can no longer be beaten, or at the end of
# the list. Answers agree when they match exactly or are mathematically equivalent;
# if the list runs out with no majority, the earliest voter's answer wins. R0 is a
# paired baseline and does not vote. A *voter pass* is one
# retrieval-method attempt; R6 may add one extra call to expand the query.

# %%
if policy:
    display(Markdown(f"**Voting order:** {', '.join(policy['voters'])} · **stop at:** {policy['stop_at']} agreeing answers"))
rows = [{"Stop at": "no early stop" if c["stop_at"] is None else f"{c['stop_at']} agreeing",
         "Validation accuracy": pct(c["accuracy"]), "Mean voter passes": round(c["mean_calls"], 2),
         "Mean total tokens": round(c["mean_tokens"]), "Chosen": "✓" if c["stop_at"] == policy["stop_at"] else ""}
        for c in policy.get("candidates", [])]
show_table(pd.DataFrame(rows), "vote_policy_candidates", "Stop at")

# %%
for split in HELD_OUT:
    result = live[split]
    label = SPLITS[split][0]
    if result is None:
        display(Markdown(f"**{label}:** awaiting matched live, baseline, and replay records."))
        continue
    n = result["questions"]
    scope = ("all questions" if result["complete"]
             else f"**partial**: the {n:,} of {result['expected']:,} questions finished so far")
    display(Markdown(f"**{label}**, {scope}. Every row covers the same questions."))
    rows = [{"Condition": "R0 no retrieval", "Correct": f"{result['r0_correct']}/{n}",
             "Accuracy": pct(result["r0_correct"] / n), "Mean voter passes": "—",
             "Mean total tokens": round(result["tokens_r0"]), "Mean end-to-end s": round(result["seconds_r0"], 2)},
            {"Condition": "Six-method replay, validation-ranked", "Correct": f"{result['replay_correct']}/{n}",
             "Accuracy": pct(result["replay_correct"] / n), "Mean voter passes": 6,
             "Mean total tokens": round(result["tokens_replay"]), "Mean end-to-end s": "—"},
            {"Condition": "Live adaptive vote", "Correct": f"{result['vote_correct']}/{n}",
             "Accuracy": pct(result["vote_correct"] / n), "Mean voter passes": round(result["mean_passes"], 2),
             "Mean total tokens": round(result["tokens_vote"]), "Mean end-to-end s": round(result["seconds_vote"], 2)}]
    show_table(pd.DataFrame(rows), f"live_vote_{split}", "Condition")
    stopped = result["passes"].get(2, 0)
    display(Markdown(
        f"Against R0 the live vote gained **{result['gains']}** and lost **{result['losses']}** questions: "
        f"**{points(result['delta'])} points**, 95% bootstrap interval {interval(result['ci'])}, exact McNemar "
        f"p = {p_value(result['p'])}. It stopped after two passes on **{stopped:,} of {n:,}** questions and used "
        f"**{1 - result['tokens_vote'] / result['tokens_replay']:.1%} fewer tokens** than the replay "
        f"({result['tokens_vote'] / result['tokens_r0']:.1f}× R0's tokens). It took "
        f"{result['seconds_vote'] / result['seconds_r0']:.1f}× R0's end-to-end time on an NVIDIA A40."))
    passes = pd.DataFrame([{"Voter passes": k, "Questions": v, "Share": pct(v / n, 1)}
                           for k, v in result["passes"].items()])
    chosen = pd.DataFrame([{"Answer taken from": k, "Questions": v, "Share": pct(v / n, 1)}
                           for k, v in result["chosen"].most_common()])
    show_table(passes, f"live_vote_passes_{split}", "Voter passes")
    show_table(chosen, f"live_vote_chosen_method_{split}", "Answer taken from")

# %% [markdown]
# **Accuracy against cost.** Each point is one method's mean total tokens per
# question and its accuracy on the full split. A live-vote point appears once
# that split's live run is complete.

# %%
cost_splits = [split for split in HELD_OUT if split in sweep_splits]
columns = max(1, len(cost_splits))
fig, (axes,) = plt.subplots(1, columns, figsize=(5.5 * columns, 4.2), squeeze=False)
cost_labels = {}
for ax, split in zip(axes, cost_splits):
    label, n = SPLITS[split]
    runs = reports[split]
    points_ = [("R0", runs["R0"]["tokens"]["llm_total_tokens"], runs["R0"]["accuracy"], GREY, "o")]
    points_ += [(m, runs[m]["tokens"]["llm_total_tokens"], runs[m]["accuracy"], BLUE, "o") for m in VOTERS if m in runs]
    if replay := replays[(RANKED, split)]:
        points_.append(("Replay", replay["mean_tokens_vote"], replay["vote_accuracy"], ORANGE, "s"))
    result = live[split]
    if result and result["complete"]:
        points_.append(("Live vote", result["tokens_vote"], result["vote_correct"] / n, ORANGE, "D"))
    for name, tokens, accuracy, colour, marker in points_:
        ax.scatter(tokens, accuracy, s=64, color=colour, marker=marker, edgecolor="white", linewidth=1.5, zorder=3)
    ax.set_title(f"{label} ({n:,})", loc="left")
    ax.set_xlabel("Mean total tokens per question (log scale)")
    ax.set_xscale("log")
    ax.set_xlim(1000, 30000)
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1000, 2000, 5000, 10000, 20000]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    cost_labels[ax] = [(name, tokens, accuracy) for name, tokens, accuracy, _, _ in points_]
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
axes[0].set_ylabel("Accuracy")
handles = [plt.Line2D([], [], color=c, marker=m, linestyle="", markersize=7) for c, m in
           ((GREY, "o"), (BLUE, "o"), (ORANGE, "s"), (ORANGE, "D"))]
fig.legend(handles, ["R0 baseline", "Single retrieval method", "Six-method replay", "Live adaptive vote"],
           loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05))
fig.suptitle("Accuracy against mean tokens per question", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
for ax, items in cost_labels.items():
    label_points(ax, items)
if cost_splits:
    show_figure(fig, "accuracy_vs_tokens")
else:
    plt.close(fig)

# %% [markdown]
# ## 6. Accuracy by difficulty
#
# Difficulty is the dataset's level, 1 (easiest) to 5. Both conditions are scored
# on the same questions, so the change column is paired.

# %%
level_rows = {}
for split in HELD_OUT:
    result = live[split]
    if result is None:
        continue
    by_level = {}
    for vote, r0_ok, vote_ok in zip(result["votes"], result["r0"], result["voted"]):
        level = r0_attempts[split][vote["example_id"]][1].get("difficulty")
        if level is None:
            continue
        cell = by_level.setdefault(int(level), [0, 0, 0])
        cell[0] += 1
        cell[1] += r0_ok
        cell[2] += vote_ok
    rows = [{"Level": level, "Questions": q, "R0": pct(r0 / q, 1), "Live vote": pct(v / q, 1),
             "Change (pp)": points((v - r0) / q)} for level, (q, r0, v) in sorted(by_level.items())]
    if by_level:
        level_rows[split] = by_level
    scope = "" if result["complete"] else f" (partial: {result['questions']:,} of {result['expected']:,})"
    display(Markdown(f"**{SPLITS[split][0]}{scope}**"))
    show_table(pd.DataFrame(rows), f"difficulty_{split}", "Level")

# %%
shown = [s for s in HELD_OUT if s in level_rows]
columns = max(1, len(shown))
fig, axes = plt.subplots(1, columns, figsize=(5.5 * columns, 3.8), sharey=True, squeeze=False)
for ax, split in zip(axes[0], shown):
    levels = sorted(level_rows[split])
    r0 = [level_rows[split][k][1] / level_rows[split][k][0] for k in levels]
    vote = [level_rows[split][k][2] / level_rows[split][k][0] for k in levels]
    ax.plot(levels, r0, color=GREY, linewidth=2, marker="o", markersize=7, markeredgecolor="white")
    ax.plot(levels, vote, color=ORANGE, linewidth=2, marker="D", markersize=7, markeredgecolor="white")
    ax.annotate("Live vote", (levels[-1], vote[-1]), xytext=(6, 4), textcoords="offset points", fontsize=8.5)
    ax.annotate("R0", (levels[-1], r0[-1]), xytext=(6, -10), textcoords="offset points", fontsize=8.5)
    result = live[split]
    scope = "" if result["complete"] else f", partial {result['questions']:,}/{result['expected']:,}"
    ax.set_title(f"{SPLITS[split][0]}{scope}", loc="left")
    ax.set_xticks(levels)
    ax.set_xlabel("Difficulty level")
    ax.set_xlim(levels[0] - 0.3, levels[-1] + 0.8)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
axes[0][0].set_ylabel("Accuracy")
handles = [plt.Line2D([], [], color=GREY, marker="o"), plt.Line2D([], [], color=ORANGE, marker="D")]
fig.legend(handles, ["R0 no retrieval", "Live adaptive vote"], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
fig.suptitle("Accuracy by difficulty level, R0 against the live vote", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
if shown:
    show_figure(fig, "accuracy_by_difficulty")
else:
    plt.close(fig)

# %% [markdown]
# ## 7. Generation budgets and topic-filtered retrieval
#
# These earlier runs use their own prompts and settings, separate from the R0–R6
# sweep. The capped runs had a 2,048-token output cap and an 8,192-token context;
# the uncapped runs had a 32,768-token context and stopped when the model finished
# or filled it. The uncapped conditions were added after the capped runs showed
# heavy truncation, so report them as post-hoc variants, not replacements.
# R4-relevant is R4 restricted to topic-matched theorems.

# %%
BUDGET_RUNS = (("S0 no retrieval, capped", "qwen-s0-{}", "S0"), ("S1 dense, capped", "qwen-s1-{}", "S1"),
               ("S0 no retrieval, uncapped", "qwen-s0-{}-uncapped", "S0"),
               ("S1 dense, uncapped", "qwen-s1-{}-uncapped", "S1"),
               ("R4-relevant, uncapped", "research-{}-r4-relevant-uncapped", "S1"))
budget = []
for name, pattern, system in BUDGET_RUNS:
    for split in HELD_OUT:
        pairs = saved_attempts(RUNS / pattern.format(split), system)
        if not pairs:
            continue
        correct = sum(_score(pair) for pair in pairs.values())
        budget.append({"Condition": name, "Benchmark": SPLITS[split][0], "n": len(pairs), "correct": correct,
                       "accuracy": correct / len(pairs),
                       "truncations": sum(r.get("finish_reason") == "length" for r, _ in pairs.values()),
                       "tokens": mean(r.get("llm_total_tokens") for r, _ in pairs.values())})
rows = []
for name, _, _ in BUDGET_RUNS:
    runs = {b["Benchmark"]: b for b in budget if b["Condition"] == name}
    if not runs:
        continue
    cells = [runs.get(SPLITS[s][0]) for s in HELD_OUT]
    correct = [f"{b['correct']:,}/{b['n']:,} ({pct(b['accuracy'])})" if b else "—" for b in cells]
    rows.append({"Condition": name, "Hendrycks correct": correct[0], "MATH-500 correct": correct[1],
                 "Truncations, Hendrycks / MATH-500": " / ".join(str(b["truncations"]) if b else "—" for b in cells),
                 "Mean total tokens, Hendrycks / MATH-500": " / ".join(f"{b['tokens']:,.0f}" if b else "—" for b in cells)})
show_table(pd.DataFrame(rows), "generation_budgets", "Condition")

rows = []
for split in HELD_OUT:
    relevance = read_json(RESEARCH / f"{split}-uncapped-relevance/runs.json")
    if not relevance:
        continue
    for method in ("Dense", "R4-relevant"):
        run = relevance["runs"][method]
        retrieval = (run.get("latency_ms") or {}).get("retrieval_ms") or {}
        rows.append({"Benchmark": SPLITS[split][0], "Retrieval": method, "Accuracy": pct(run["accuracy"]),
                     "Mean evidence tokens": round(run["tokens"]["retrieved_context_tokens"]),
                     "Mean retrieval s": "—" if retrieval.get("mean") is None else round(retrieval["mean"] / 1000, 3)})
display(Markdown("**Evidence cost, dense against topic-filtered retrieval (uncapped).** Topic filtering cuts the "
                 "evidence Qwen reads by about 80% but makes retrieval itself slower because of the cross-encoder."))
show_table(pd.DataFrame(rows), "topic_filtered_retrieval_cost", ["Benchmark", "Retrieval"])

# %%
fig, ax = plt.subplots(figsize=(8.5, 3.6))
names = [name for name, _, _ in BUDGET_RUNS]
for offset, split, colour, marker in ((-0.12, "internal-test", BLUE, "o"), (0.12, "math500", ORANGE, "s")):
    label = SPLITS[split][0]
    accuracies = {b["Condition"]: b["accuracy"] for b in budget if b["Benchmark"] == label}
    values = [accuracies[name] for name in names if name in accuracies]
    ys = [i + offset for i, name in enumerate(names) if name in accuracies]
    if not values:
        continue
    ax.scatter(values, ys, s=58, color=colour, marker=marker, edgecolor="white", linewidth=1.5, zorder=3, label=label)
    for value, y in zip(values, ys):
        ax.annotate(pct(value, 1), (value, y), xytext=(7, 0), textcoords="offset points", va="center", fontsize=8.5)
ax.set_yticks(range(len(names)), names)
ax.invert_yaxis()
ax.set_xlabel("Accuracy")
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xlim(0.74, 0.95)
ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
if budget:
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.18))
    ax.set_title("Accuracy by generation budget and retrieval method", loc="left")
    fig.tight_layout()
    show_figure(fig, "generation_budgets")
else:
    plt.close(fig)

# %% [markdown]
# ## 8. Pilots
#
# Both pilots used 150 Hendrycks validation questions. The capped pilot preceded
# the uncapped relevance pilot. The runs use different retrieval conditions.

# %%
rows = []
for folder, name in (("pilot-r0-r3-r4", "Capped validation pilot"),
                     ("validation-uncapped-relevance", "Uncapped relevance pilot")):
    report = read_json(RESEARCH / folder / "runs.json")
    if not report:
        continue
    for method, run in report["runs"].items():
        rows.append({"Pilot": name, "Method": method,
                     "Correct": f"{round(run['accuracy'] * run['gold_available'])}/{run['gold_available']}",
                     "Accuracy": pct(run["accuracy"]), "Mean evidence tokens": round(run["tokens"]["retrieved_context_tokens"]),
                     "Mean total tokens": round(run["tokens"]["llm_total_tokens"])})
show_table(pd.DataFrame(rows), "pilots", ["Pilot", "Method"])

# %% [markdown]
# ## 9. Latency
#
# Latency is wall-clock seconds per question on one NVIDIA A40 GPU, from the
# saved timings. Answers replayed from the generation cache were never timed and
# are left out. *Generation* is time inside model calls only. *End-to-end* adds
# retrieval and prompt building; for the live vote it covers every voter pass on
# the question. Most retrieval runs saved generation time only, so their
# end-to-end cell is a dash. A few very long answers pull every mean up, so the
# median and 95th percentile sit beside it.

# %%
import numpy as np


def spread(values_ms):
    """Mean / median / 95th percentile in seconds, from per-question milliseconds."""
    values = [v for v in values_ms if v is not None]
    if not values:
        return "—"
    return " / ".join(f"{x / 1000:.1f}" for x in (np.mean(values), np.median(values), np.percentile(values, 95)))


def saved_spread(stats):
    """The same summary from a sweep report's saved latency statistics."""
    stats = stats or {}
    if not stats.get("n"):
        return "—"
    return " / ".join(f"{stats[key] / 1000:.1f}" for key in ("mean", "median", "p95"))


GENERATION_COLUMN, END_COLUMN = "Generation s (mean / median / p95)", "End-to-end s (mean / median / p95)"
rows = []
for split in HELD_OUT:
    label = SPLITS[split][0]
    for method in METHODS:
        run = reports[split].get(method)
        if not run:
            continue
        latency = run.get("latency_ms") or {}
        rows.append({"Benchmark": label, "Condition": METHOD_LABELS[method],
                     "Timed questions": (latency.get("llm_generation_ms") or {}).get("n", 0),
                     GENERATION_COLUMN: saved_spread(latency.get("llm_generation_ms")),
                     END_COLUMN: saved_spread(latency.get("total_end_to_end_ms"))})
    result = live[split]
    if result:
        rows.append({"Benchmark": label, "Condition": "Live adaptive vote" + ("" if result["complete"] else " (partial)"),
                     "Timed questions": len(result["votes"]),
                     GENERATION_COLUMN: spread(v.get("llm_generation_ms") for v in result["votes"]),
                     END_COLUMN: spread(v.get("elapsed_ms") for v in result["votes"])})
show_table(pd.DataFrame(rows), "latency", ["Benchmark", "Condition"])

for split in HELD_OUT:
    result = live[split]
    if result is None:
        continue
    votes = result["votes"]
    share = sum(v["llm_generation_ms"] for v in votes) / sum(v["elapsed_ms"] for v in votes)
    display(Markdown(
        f"**{SPLITS[split][0]}:** the live vote took **{result['seconds_vote']:.1f} s** per question on average, "
        f"against **{result['seconds_r0']:.1f} s** for R0 on the same questions "
        f"(**{result['seconds_vote'] / result['seconds_r0']:.1f}×**). Model generation was "
        f"**{share:.1%}** of the vote's time, so retrieval adds little; the extra time comes from extra voter passes."))

# %% [markdown]
# **Where the live vote's time goes.** Most questions stop after two agreeing
# passes; the few that need more passes take much longer.

# %%
rows = []
for split in HELD_OUT:
    result = live[split]
    if result is None:
        continue
    by_passes = {}
    for vote in result["votes"]:
        by_passes.setdefault(len(vote["calls"]), []).append(vote["elapsed_ms"])
    rows += [{"Benchmark": SPLITS[split][0], "Voter passes": passes, "Questions": len(times),
              "Share": pct(len(times) / result["questions"], 1), END_COLUMN: spread(times)}
             for passes, times in sorted(by_passes.items())]
show_table(pd.DataFrame(rows), "latency_by_passes", ["Benchmark", "Voter passes"])

# %% [markdown]
# ## 10. Ablation: the vote without R1
#
# R1 is the live vote's second voter, so every question pays for an R1 call. This
# replays the adaptive vote without R1 on the answers the sweep already saved; no
# model is run. The voting order and stop rule are refitted on validation with the
# same rule as the live vote, so R6 becomes the second voter.
#
# Qwen runs at temperature 0 and every live call reproduced the sweep's saved
# answer, so a replay predicts a live run exactly. As a check, the first row on each
# split replays the live vote's own policy and must match the live row below it.
# *Generation s* adds up the saved model-generation times of the calls each vote
# would make; generation is about 98% of the live vote's time (section 9). The
# change columns are paired against the replay of the live vote's policy.

# %%
from math_rag.adaptive_vote import CANDIDATE_STOPS, choose_stop
from math_rag.research_sweep import system_for, validation_order
from math_rag.voting import sequential_questions

sweep_attempts = {split: {m: saved_attempts(SWEEP / "runs" / split / m.lower(), system_for(m)) for m in VOTERS}
                  for split in SPLITS}


def fit_vote(voters):
    """The live vote's fitting rule: order by validation accuracy, then the best stop rule on validation."""
    order = list(validation_order(voters))
    candidates = []
    for stop_at in CANDIDATE_STOPS:
        rows = sequential_questions(sweep_attempts["validation"], order, stop_at)
        candidates.append({"stop_at": stop_at, "accuracy": mean(r["correct"] for r in rows),
                           "mean_tokens": mean(r["tokens"] for r in rows)})
    return order, choose_stop(candidates)["stop_at"]


def replay_seconds_ms(split, row):
    """Saved generation milliseconds summed over a replayed question's calls; None if any call was untimed."""
    times = [sweep_attempts[split][m][row["example_id"]][0].get("llm_generation_ms") for m in row["calls"]]
    return None if any(t is None for t in times) else sum(times)


WITH_R1, WITHOUT_R1 = "Live vote's policy (with R1), replayed", "Without R1, replayed"
fitted = {WITH_R1: fit_vote(VOTERS), WITHOUT_R1: fit_vote(tuple(m for m in VOTERS if m != "R1"))}
display(Markdown("  \n".join(f"**{name}:** {' → '.join(order)}; stop at {stop_at} agreeing answers"
                             for name, (order, stop_at) in fitted.items())))
if policy and (list(policy["voters"]), policy["stop_at"]) != (fitted[WITH_R1][0], fitted[WITH_R1][1]):
    display(Markdown("**Warning:** refitting did not reproduce the saved live-vote policy."))

ablation, rows = {}, []
for split in SPLITS:
    label, n = SPLITS[split]
    if not all(sweep_attempts[split].values()):
        continue
    replayed = {name: sequential_questions(sweep_attempts[split], order, stop_at)
                for name, (order, stop_at) in fitted.items()}
    reference = {r["example_id"]: r["correct"] for r in replayed[WITH_R1]}
    for name, replay_rows_ in replayed.items():
        keys = [r["example_id"] for r in replay_rows_]
        before, after = [reference[k] for k in keys], [r["correct"] for r in replay_rows_]
        gains = sum(a and not b for b, a in zip(before, after))
        losses = sum(b and not a for b, a in zip(before, after))
        compared = name != WITH_R1
        ablation[split, name] = {"correct": sum(after), "tokens": mean(r["tokens"] for r in replay_rows_),
                                 "seconds": mean(replay_seconds_ms(split, r) for r in replay_rows_) / 1000,
                                 "gains": gains, "losses": losses}
        rows.append({"Benchmark": label, "Vote": name, "Correct": f"{sum(after):,}/{len(after):,}",
                     "Accuracy": pct(sum(after) / len(after)),
                     "Mean voter passes": round(mean(len(r["calls"]) for r in replay_rows_), 2),
                     "Stopped after two": pct(mean(len(r["calls"]) == 2 for r in replay_rows_), 1),
                     "Mean total tokens": round(ablation[split, name]["tokens"]),
                     GENERATION_COLUMN: spread(replay_seconds_ms(split, r) for r in replay_rows_),
                     "Gained / lost": f"{gains} / {losses}" if compared else "—",
                     "Change (pp)": points((sum(after) - sum(before)) / len(after)) if compared else "—",
                     "95% interval (pp)": interval(paired_interval(before, after, SEED)) if compared else "—",
                     "McNemar p": p_value(mcnemar_exact(gains, losses)) if compared else "—"})
    result = live.get(split)
    if result:
        rows.append({"Benchmark": label, "Vote": "Live adaptive vote" + ("" if result["complete"] else " (partial)"),
                     "Correct": f"{result['vote_correct']:,}/{result['questions']:,}",
                     "Accuracy": pct(result["vote_correct"] / result["questions"]),
                     "Mean voter passes": round(result["mean_passes"], 2),
                     "Stopped after two": pct(result["passes"].get(2, 0) / result["questions"], 1),
                     "Mean total tokens": round(result["tokens_vote"]),
                     GENERATION_COLUMN: spread(v.get("llm_generation_ms") for v in result["votes"]),
                     "Gained / lost": "—", "Change (pp)": "—", "95% interval (pp)": "—", "McNemar p": "—"})
show_table(pd.DataFrame(rows), "ablation_without_r1", ["Benchmark", "Vote"])

for split in HELD_OUT:
    if (split, WITHOUT_R1) not in ablation:
        continue
    base, drop = ablation[split, WITH_R1], ablation[split, WITHOUT_R1]
    tokens, seconds_ = drop["tokens"] / base["tokens"] - 1, drop["seconds"] / base["seconds"] - 1
    change = drop["correct"] - base["correct"]
    solved = ("the same number of questions" if change == 0 else
              f"{abs(change)} {'more' if change > 0 else 'fewer'} question{'' if abs(change) == 1 else 's'}")
    display(Markdown(
        f"**{SPLITS[split][0]}:** without R1 the vote solves **{solved}** "
        f"({drop['gains']} gained, {drop['losses']} lost), uses **{abs(tokens):.0%} {'fewer' if tokens < 0 else 'more'} "
        f"tokens** and **{abs(seconds_):.0%} {'less' if seconds_ < 0 else 'more'} generation time**."))
rank = fitted[WITH_R1][0].index("R1") + 1
display(Markdown(
    "Without R1, R6 becomes the second voter that every question pays for, and R6 may add a query-expansion "
    f"call of its own. R1 ranks {rank} of {len(VOTERS)} on validation, so the fitting rule keeps it; dropping "
    "it is a choice made outside that rule. Report this as an ablation, not as a replacement for the live vote."))

# %% [markdown]
# ## 11. Follow-ups after the vote
#
# Three ways to fix the live vote's remaining mistakes, each using the same frozen
# Qwen settings:
#
# - **Verifier.** Qwen sees up to three of the most common distinct answers from
#   all six voters, each with one derivation, and picks one. If it picks none, the
#   vote's answer stands. Its cost includes the voters the live vote skipped,
#   because it needs all six answers.
# - **Symbolic fallback.** Qwen rewrites the problem as a small system of
#   polynomial equations and SymPy solves it. When the solver returns an answer,
#   that answer replaces the vote's.
# - **Self-consistency.** Three fresh no-retrieval answers at temperature 0.7,
#   combined by majority vote. Its answer replaces the vote's on every question.
#
# Whether the verifier and the symbolic fallback run on every question or only
# when the vote disagreed (it needed more than two passes, or ended with fewer than
# two agreeing answers) was chosen on the 150 validation questions: most correct,
# then fewest tokens. The validation rows are therefore in-sample, and their
# baseline is the vote replayed from saved sweep answers. On MATH-500 the baseline
# is the live vote's saved answers. *Change* is paired against that baseline.
# These runs saved no timings.

# %%
FOLLOWUP = SWEEP / "adaptive-vote/followup"
FOLLOWUP_LABELS = {"verifier": "Verifier", "symbolic": "Symbolic fallback",
                   "self_consistency": "Self-consistency, three samples"}
triggers = (read_json(FOLLOWUP / "policy.json") or {}).get("triggers", {})
if triggers:
    display(Markdown("**Chosen on validation:** " + "; ".join(
        f"{FOLLOWUP_LABELS[method]} runs {'on every question' if trigger == 'always' else 'only when the vote disagreed'}"
        for method, trigger in triggers.items()) + "."))
rows = []
for split in ("validation", "math500"):
    summary = read_json(FOLLOWUP / split / "summary.json")
    if not summary:
        continue
    label, n, base = SPLITS[split][0], summary["questions"], summary["baseline"]
    rows.append({"Benchmark": label, "Condition": "Adaptive vote, no follow-up", "Runs on": "—",
                 "Correct": f"{base['correct']}/{n}", "Accuracy": pct(base["accuracy"]), "Change (pp)": "—",
                 "95% interval (pp)": "—", "Gained / lost": "—", "McNemar p": "—",
                 "Questions with new calls": "—", "Mean total tokens": round(base["mean_total_tokens"])})
    for result in summary["methods"]:
        rows.append({"Benchmark": label, "Condition": FOLLOWUP_LABELS[result["method"]],
                     "Runs on": "every question" if result["trigger"] == "always" else "disagreements",
                     "Correct": f"{result['correct']}/{n}", "Accuracy": pct(result["accuracy"]),
                     "Change (pp)": points(result["delta"]), "95% interval (pp)": interval(result["paired_ci95"]),
                     "Gained / lost": f"{result['gains']} / {result['losses']}",
                     "McNemar p": p_value(mcnemar_exact(result["gains"], result["losses"])),
                     "Questions with new calls": result["questions_with_new_calls"],
                     "Mean total tokens": round(result["mean_total_tokens"])})
show_table(pd.DataFrame(rows), "vote_followups", ["Benchmark", "Condition"])

held_out = read_json(FOLLOWUP / "math500" / "summary.json")
if held_out:
    better = [FOLLOWUP_LABELS[r["method"]] for r in held_out["methods"] if r["gains"] > r["losses"]]
    display(Markdown(f"**On MATH-500, {len(better)} of {len(held_out['methods'])} follow-ups gained more questions "
                     "than they lost" + (f": {', '.join(better)}." if better else "; the live vote alone stays best.")))

# %% [markdown]
# ## 12. Error analysis on MATH-500 misses
#
# **Diagnostics, not results.** Both checks below were designed after reading the
# live vote's MATH-500 mistakes, so their MATH-500 numbers are not held-out results
# and say little about new questions.
#
# **Exact answer checks.** Five narrow question templates (binary to octal,
# repeating decimals as fractions, terminating decimals, a custom ★ operation, and
# odd reciprocals) are recognised by pattern and answered exactly in code. On a
# matched question the check's answer replaces the vote's.

# %%
checks = read_json(EXPORT / "error-audit-checks/summary.json") or {}
rows = [{"Benchmark": SPLITS[split][0], "Questions": c["questions"], "Matched a template": c["coverage"],
         "Live vote correct": f"{c['baseline_correct']:,}", "With checks": f"{c['correct_with_checks']:,}",
         "Gained / lost": f"{c['gains']} / {c['losses']}"} for split, c in checks.items()]
show_table(pd.DataFrame(rows), "answer_checks", "Benchmark")

# %% [markdown]
# **Prompt pilot.** A small paired test of two prompt changes. It ran on CPU with a
# 3,072-token output cap and its own prompt, so its accuracy is not comparable with
# the tables above.
#
# - *Retrieval misses*: four MATH-500 questions the live vote got wrong, solved with
#   R5's ProofWiki evidence, then with one worked example from the validation split
#   chosen by BM25 (*lexical*) or by question structure (*structure*).
# - *Retrieval controls*: four questions the live vote got right, matched on subject
#   and difficulty, run the same way to check that the swap does no harm.
# - *Diagram misses*: six diagram or table questions the live vote got wrong, first
#   with the raw Asymptote code, then with a hand-written description of the figure.
#
# *Gained / lost* compares each prompt with the first prompt in its group.

# %%
pilot = read_json(EXPORT / "error-audit-pilot/summary.json") or {}
GROUPS = {"retrieval_misses": "Retrieval misses", "retrieval_controls": "Retrieval controls",
          "diagram_misses": "Diagram misses"}
PROMPTS = {"proofwiki": "ProofWiki evidence (R5)", "lexical": "Worked example, lexical",
           "structure": "Worked example, structure", "raw_diagram": "Raw diagram code",
           "transcription": "Hand-written description"}
rows = []
for group, results in pilot.items():
    for position, (prompt, r) in enumerate(results.items()):
        rows.append({"Group": GROUPS[group], "Prompt": PROMPTS[prompt], "Correct": f"{r['correct']}/{r['questions']}",
                     "Gained / lost": "—" if position == 0 else f"{r['gains']} / {r['losses']}",
                     "Stopped at the output cap": r["length_stops"],
                     "Mean evidence tokens": round(r["mean_evidence_tokens"]),
                     "Mean total tokens": round(r["mean_total_tokens"])})
show_table(pd.DataFrame(rows), "error_audit_pilot", ["Group", "Prompt"])

# %% [markdown]
# ## 13. Router features: BGE vs TF-IDF
#
# A router reads only the question and decides whether to use a strategy's answer
# or the no-retrieval answer (R0). This section asks whether BGE question
# embeddings predict when a strategy helps better than TF-IDF does. It uses saved
# answers only.
#
# - **Label.** 1 when R0 was wrong and the strategy was right, otherwise 0. The
#   strategies are R1–R6 and the adaptive vote.
# - **Features.** *TF-IDF*: word 1–2-grams and character 3–5-grams. *BGE*: the
#   frozen bge-small-en-v1.5 vector for the question. *BGE word average*: the mean
#   of BGE's per-token vectors. *Counts*: the router's hand-made question counts
#   (length, numbers, symbols, topic words).
# - **Model.** The router's logistic regression with balanced class weights. C and
#   the decision threshold are chosen for accuracy inside each training fold.
# - **Evaluation.** Five-fold cross-validation, repeated five times, over all three
#   splits pooled. Every feature set uses the same folds, and each router is scored
#   only on questions it did not train on.
# - **Columns.** *Always* uses the strategy on every question; *Perfect router*
#   picks whichever of the two answers is right. *AUROC* measures how well the
#   router ranks the questions where the strategy helps: 0.5 is chance and 1.0 is
#   perfect. Intervals are 95% paired bootstrap intervals over questions.
#
# Questions that either answer could not grade are left out, so R0 and strategy
# accuracies here can differ by a few tenths from Sections 3 and 5. The vote's
# validation answers are replayed from saved sweep answers; its held-out answers
# come from the live run.

# %%
ROUTER_CV = read_json(RESEARCH / "router-cv-3sets-20261205/summary.json") or {}
STRATEGY_LABELS = {**{method: METHOD_LABELS[method] for method in VOTERS}, "vote": "Adaptive vote"}
FEATURES = {"tfidf": "TF-IDF", "bge": "BGE", "bge-words": "BGE word average", "counts": "Counts"}
strategies = ROUTER_CV.get("strategies", {})
rows = []
for name, s in strategies.items():
    r, gap = s["representations"], s["representations"]["bge"]["vs_tfidf"]
    rows.append({"Strategy": STRATEGY_LABELS[name], "Strategy helped": f"{s['positives']}/{s['questions']}",
                 "Never (R0)": pct(s["never"]), "Always": pct(s["always"]), "Perfect router": pct(s["perfect"]),
                 "TF-IDF router": pct(r["tfidf"]["accuracy"]), "BGE router": pct(r["bge"]["accuracy"]),
                 "BGE − TF-IDF (pp)": points(gap["accuracy_difference"]),
                 "95% interval (pp)": interval(gap["accuracy_difference_ci95"]),
                 "TF-IDF AUROC": f"{r['tfidf']['auroc']:.2f}", "BGE AUROC": f"{r['bge']['auroc']:.2f}"})
show_table(pd.DataFrame(rows), "router_bge_vs_tfidf", "Strategy")

if strategies:
    gaps = [s["representations"]["bge"]["vs_tfidf"] for s in strategies.values()]
    unclear = sum(g["accuracy_difference_ci95"][0] <= 0 <= g["accuracy_difference_ci95"][1] for g in gaps)
    unclear_auc = sum(g["auroc_difference_ci95"][0] <= 0 <= g["auroc_difference_ci95"][1] for g in gaps)
    aurocs = [s["representations"][f]["auroc"] for s in strategies.values() for f in FEATURES]
    display(Markdown(
        f"**BGE minus TF-IDF accuracy ranges from {points(min(g['accuracy_difference'] for g in gaps))} to "
        f"{points(max(g['accuracy_difference'] for g in gaps))} pp.** The 95% interval includes zero for "
        f"{unclear} of {len(gaps)} strategies on accuracy and {unclear_auc} of {len(gaps)} on AUROC. Across all "
        f"four feature sets, AUROC runs from {min(aurocs):.2f} to {max(aurocs):.2f}, where 0.5 is chance."))

# %% [markdown]
# **Hendrycks and MATH-500 separately.** The same cross-validated routers, scored
# on each dataset's questions. *Hendrycks* combines the validation and internal
# test splits. AUROC is computed within each dataset and averaged over the five
# repeats.

# %%
import numpy as np
from sklearn.metrics import roc_auc_score

ROUTER_GROUPS = {"Hendrycks (validation + internal test)": ("validation", "internal-test"), "MATH-500": ("math500",)}
SPLIT_SOURCES = {"validation": "Hendrycks-Math:", "internal-test": "Hendrycks-Math:", "math500": "MATH-500:"}
rows = []
for group, splits in ROUTER_GROUPS.items():
    for name, s in strategies.items():
        parts, r = [s["by_set"][split] for split in splits], s["representations"]
        count = sum(part["questions"] for part in parts)

        def combined(values):
            return sum(value * part["questions"] for value, part in zip(values, parts)) / count

        def auroc(feature):
            saved = np.load(RESEARCH / "router-cv-3sets-20261205" / f"{name.lower()}-out-of-fold.npz")
            inside = np.array([any(SPLIT_SOURCES[split] in key for split in splits) for key in saved["example_ids"]])
            return mean(roc_auc_score(saved["label"][inside], repeat[inside])
                        for repeat in saved[f"{feature}_probability"])

        tfidf, bge = (combined([r[f]["accuracy_by_set"][split] for split in splits]) for f in ("tfidf", "bge"))
        rows.append({"Dataset": group, "Strategy": STRATEGY_LABELS[name],
                     "Strategy helped": f"{sum(part['positives'] for part in parts)}/{count}",
                     "Never (R0)": pct(combined([part["never"] for part in parts])),
                     "Always": pct(combined([part["always"] for part in parts])),
                     "TF-IDF router": pct(tfidf), "BGE router": pct(bge), "BGE − TF-IDF (pp)": points(bge - tfidf),
                     "TF-IDF AUROC": f"{auroc('tfidf'):.2f}", "BGE AUROC": f"{auroc('bge'):.2f}"})
show_table(pd.DataFrame(rows), "router_bge_vs_tfidf_by_dataset", ["Dataset", "Strategy"])

# %% [markdown]
# **All four feature sets.** Each cell is cross-validated accuracy, then AUROC.

# %%
rows = [{"Strategy": STRATEGY_LABELS[name], "Always": pct(s["always"]),
         **{label: f"{pct(s['representations'][f]['accuracy'])} / {s['representations'][f]['auroc']:.2f}"
            for f, label in FEATURES.items()}} for name, s in strategies.items()]
show_table(pd.DataFrame(rows), "router_features", "Strategy")

# %% [markdown]
# ## 14. When to search on MATH-500
#
# **Original S2, run live.** S2 reads the question and chooses direct answering
# (S0) or dense retrieval (S1) before Qwen answers. It was trained on 981
# paired Hendrycks questions and tuned on 195 separate questions. The
# [S2 labels](https://github.com/dkam231/592finalProject/tree/s2-labels)
# record whether S0 and S1 each got the answer right. The live S2 archive
# contains one chosen answer per MATH-500 question and records the actual
# token counts. The S0 and S1 rows use the earlier uncapped run records
# from Section 7.
#
# Mean tokens are Qwen input plus output tokens per question. Totals sum the
# recorded counts across all 500 questions.

# %%
s2_results = pd.read_csv(project / "notebooks/s2_math500_results.csv").assign(
    accuracy=lambda rows: rows["correct"] / rows["questions"],
    search_rate=lambda rows: rows["searches"] / rows["questions"],
)
s2_original = s2_results[s2_results["experiment"] == "original"]
rows = [{"System": r.strategy, "Correct": f"{r.correct}/{r.questions}",
         "Accuracy": pct(r.accuracy), "Searches": f"{r.searches}/{r.questions}",
         "Mean tokens": round(r.mean_tokens),
         "Total tokens": r.total_tokens} for r in s2_original.itertuples(index=False)]
show_table(pd.DataFrame(rows), "s2_original_math500", "System")

# %% [markdown]
# **Reuse the original S2 classifier.** The fixed S2 cutoff makes the same
# initial search decision for every strategy. A second comparison keeps
# those trained weights and picks a separate cutoff for each of R1–R6 on
# 150 Hendrycks validation questions. Both variants choose between saved R0
# and strategy answers on MATH-500. The adaptive vote was evaluated with the
# fixed cutoff in this comparison.

# %%
s2_sweep = s2_results[s2_results["experiment"] == "sweep"]
s2_direct = s2_sweep[s2_sweep["policy"] == "direct"].iloc[0]
s2_always = s2_sweep[s2_sweep["policy"] == "always"].set_index("strategy")
s2_shared = s2_sweep[s2_sweep["policy"] == "shared"].set_index("strategy")
s2_tuned = s2_sweep[s2_sweep["policy"] == "shared_tuned"].set_index("strategy")
display(Markdown(f"**R0 direct baseline** scored {pct(s2_direct.accuracy)} "
                 f"({s2_direct.correct}/{s2_direct.questions}) at {s2_direct.mean_tokens:,.0f} mean tokens "
                 f"and {s2_direct.total_tokens:,} total tokens."))
rows = []
for strategy, fixed in s2_shared.iterrows():
    always = s2_always.loc[strategy]
    tuned = s2_tuned.loc[strategy] if strategy in s2_tuned.index else None
    rows.append({"Strategy": strategy, "Always run": pct(always.accuracy),
                 "Always mean tokens": round(always.mean_tokens),
                 "Fixed S2 accuracy": pct(fixed.accuracy), "Fixed S2 search": pct(fixed.search_rate, 1),
                 "Fixed S2 mean tokens": round(fixed.mean_tokens),
                 "Tuned S2 accuracy": "—" if tuned is None else pct(tuned.accuracy),
                 "Tuned S2 search": "—" if tuned is None else pct(tuned.search_rate, 1),
                 "Tuned S2 mean tokens": "—" if tuned is None else round(tuned.mean_tokens)})
show_table(pd.DataFrame(rows), "s2_shared_math500", "Strategy")

# %% [markdown]
# **Train a router for each strategy.** Fit seven separate class-balanced
# logistic regressions using question features. Each positive label means
# R0 got the question wrong and that strategy got it right. For this
# experiment, the 1,118-question Hendrycks internal-test split supplies
# training pairs. Each router uses 1,114 or 1,115 usable pairs after excluding
# uncertain grades. The 150 separate Hendrycks validation questions select
# the regularization and cutoff by accuracy, with ties favoring fewer
# searches. MATH-500 is the only test set for these routers.
#
# The adaptive-vote router chooses whether to start the vote. Once started,
# the vote follows its existing method order and stopping rule. Its training
# and MATH-500 outcomes come from saved live votes. Its cutoff is tuned on
# replayed votes on the 150 questions that also selected the vote policy.
#
# Every sweep comparison here replays the answer from the selected branch.
# Token costs use that branch's saved input and output counts, including
# R6 query expansion. Consequently the always-vote baseline here averages
# 5,868 tokens, while the vote's answer-generation count in Section 5
# averages 5,843. The source CSV includes mean and total tokens for every
# configuration in this section.

# %%
s2_separate = s2_sweep[s2_sweep["policy"] == "separate"].set_index("strategy")
rows = []
for strategy, r in s2_separate.iterrows():
    always = s2_always.loc[strategy]
    rows.append({"Strategy": strategy, "Training pairs": int(r.train_pairs),
                 "Always run": pct(always.accuracy),
                 "S2 correct": f"{r.correct}/{r.questions}", "S2 accuracy": pct(r.accuracy),
                 "S2 searches": f"{r.searches}/{r.questions} ({pct(r.search_rate, 1)})",
                 "Always mean tokens": round(always.mean_tokens), "S2 mean tokens": round(r.mean_tokens),
                 "Always total tokens": int(always.total_tokens), "S2 total tokens": int(r.total_tokens),
                 "Tokens saved": pct(1 - r.mean_tokens / always.mean_tokens, 1),
                 "Gained / lost vs always": f"{int(r.gained_vs_always)} / {int(r.lost_vs_always)}",
                 "Exact paired p": p_value(r.paired_p_value)})
show_table(pd.DataFrame(rows), "s2_separate_math500", "Strategy")

# %% [markdown]
# The R5 router had the highest accuracy among the six single-method routers.
# It gained four answers and lost two against always running R5. The R3 and
# R4 routers used substantially fewer tokens with small decreases in
# accuracy. The adaptive-vote router skipped 16 of 500 votes and lost two
# correct answers against always voting, with a 3% token reduction.
#
# The aggregate results for this section ship with the notebook source in
# [s2_math500_results.csv](s2_math500_results.csv). The original S2 counts
# and tokens come from the live S2 archive and uncapped S0/S1 run records.
# The sweep rows come from the saved cutoff comparison, the Hendrycks-trained
# R1–R6 routers, and the Hendrycks-trained adaptive-vote router.

# %% [markdown]
# ## 15. Caveats
#
# - **In-sample validation.** The validation-ranked replay and the vote policy
#   were both chosen on the 150 validation questions, so their validation scores
#   are in-sample. Only the held-out splits test them.
# - **Best single method is chosen after the fact.** It is the top R1–R6 score on
#   each held-out split, an optimistic reference rather than a method you could
#   have picked in advance.
# - **Replay cost is a sum.** A replay's token cost adds every voter's saved
#   attempt; it has no wall-clock time because it never ran as one system.
# - **Post-hoc budgets.** The uncapped S0/S1 runs were added after seeing
#   truncation in the capped runs.
# - **Live versus saved answers.** The live vote regenerates each answer, so it
#   can differ slightly from the replay even with the same order and settings.
# - **Partial runs.** Any split marked partial above reports only the questions
#   finished so far; rebuild this notebook when the run completes.
# - **Latency depends on the machine.** Times come from single-A40 jobs on a shared
#   cluster; compare them with each other, not with other hardware. The follow-ups
#   saved no timings, and the error-analysis pilot ran on CPU.
# - **Follow-ups and error analysis.** The follow-up triggers were chosen on
#   validation, so only their MATH-500 rows test them. The answer checks and the
#   prompt pilot were built from MATH-500 mistakes and are diagnostics, not results.
# - **The without-R1 ablation is a replay.** It was asked after seeing the live
#   results and drops a voter the validation rule keeps, so it is a comparison, not
#   a new system. Its times are saved sweep generation times, not a live run.
# - **Router cross-validation reuses the evaluation splits.** Section 13 trains
#   and scores routers on validation, internal test and MATH-500 questions, so it
#   compares question features fairly but is not a held-out router result. Each
#   strategy has only 92–115 questions where it helped.
# - **Held-out routing evaluation.** Section 14 uses MATH-500 only for testing
#   the fitted routers and their chosen cutoffs. The Hendrycks internal-test
#   questions serve as training data for the seven strategy-specific routers.
# - **One checkpoint.** The main sweep, live vote and routing experiments use
#   the frozen Qwen3.5-4B Q4_K_M checkpoint with temperature 0 and thinking
#   disabled. The three-sample self-consistency follow-up uses temperature 0.7.
