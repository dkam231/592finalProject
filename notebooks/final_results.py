# %% [markdown]
# # Know, Search or Ask: final results
#
# Does retrieving ProofWiki evidence help a frozen Qwen3.5-4B (Q4_K_M) solve
# competition math, and can an early-stopping vote over retrieval methods get
# most of the benefit of voting at a fraction of the cost?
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
# | 9. Caveats | What each number can and cannot support. |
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
# The live vote may still be running; its rows below say how many questions it has
# saved so far.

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
# the list. R0 is a paired baseline and does not vote. A *voter pass* is one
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
# ## 9. Caveats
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
# - **One checkpoint.** Every result uses one frozen Qwen3.5-4B Q4_K_M checkpoint
#   with temperature 0 and thinking disabled.
