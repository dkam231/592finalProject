"""Report saved runs, collect relevance judgments, and sample validation failures."""
from collections import Counter, defaultdict
import csv
import io
import math
from pathlib import Path

import numpy as np

from .data import load_problems
from .io import atomic_text, file_hash, read_json, read_jsonl, write_json, write_jsonl
from .research_data import HENDRYCKS, comparable, load_attempts, stratified_sample
from .research_router import feature_values, policy_decisions


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def transition_metrics(base, rag):
    counts = Counter(zip(base, rag))
    kept, helpful, harmful, unresolved = (counts[k] for k in ((True, True), (False, True),
                                                               (True, False), (False, False)))
    total = sum(counts.values())
    return {"retained_correct": kept, "helpful": helpful, "harmful": harmful, "unresolved": unresolved,
            "retained_correct_rate": ratio(kept, total), "helpful_rate": ratio(helpful, total),
            "harmful_rate": ratio(harmful, total), "unresolved_rate": ratio(unresolved, total),
            "net_accuracy_gain": ratio(helpful - harmful, total),
            "correction_rate": ratio(helpful, helpful + unresolved),
            "regression_rate": ratio(harmful, kept + harmful)}


def _confirmed_answer(runtime):
    return (runtime.get("action") == "ANSWER" if "action" in runtime
            else not runtime.get("error_type"))


def _ask_metrics(pairs, problems):
    counts, groups, clarifications = Counter(), defaultdict(Counter), Counter()
    for key, (runtime, _) in pairs.items():
        problem = problems[key]
        if runtime.get("error_type"):
            counts["errors"] += 1
            if problem.get("answerable") is False:
                counts["unanswerable_errors"] += 1
            else:
                counts["answerable_errors"] += 1
            continue
        ask = runtime.get("action") == "ASK"
        unanswerable = problem.get("answerable") is False
        label = ("tp" if ask else "fn") if unanswerable else ("fp" if ask else "tn")
        counts[label] += 1
        if unanswerable and problem.get("corruption_type"):
            groups[str(problem["corruption_type"])][label] += 1
        if unanswerable and runtime.get("selected_route") == "KNOW":
            counts["unanswerable_know"] += 1
        if ask and unanswerable and problem.get("missing_information"):
            expected = str(problem["missing_information"]).strip().casefold()
            clarifications["labeled"] += 1
            clarifications["literal_matches"] += int(expected in (runtime.get("ask_message") or "").casefold())
    tp, fn, fp, tn = (counts[key] for key in ("tp", "fn", "fp", "tn"))
    return {"ask_precision": ratio(tp, tp + fp), "ask_recall": ratio(tp, tp + fn),
            "ask_f1": ratio(2 * tp, 2 * tp + fp + fn),
            "false_answer_rate": ratio(fn, tp + fn + counts["unanswerable_errors"]),
            "incorrect_abstention_rate": ratio(fp, tn + fp + counts["answerable_errors"]),
            "confusion": {k: counts[k] for k in ("tp", "fp", "fn", "tn")},
            "by_corruption": {k: {"n": c["tp"] + c["fn"], "ask_recall": ratio(c["tp"], c["tp"] + c["fn"])}
                              for k, c in groups.items()},
            "clarification_literal_match": ratio(clarifications["literal_matches"], clarifications["labeled"]),
            "clarification_labeled": clarifications["labeled"],
            "routing_bypass_unanswerable": counts["unanswerable_know"], "runtime_errors": counts["errors"]}


def summarize(pairs, problems):
    answerable = [(r, e) for k, (r, e) in pairs.items() if problems[k].get("answerable", True)]
    scorable = [(r, e) for r, e in answerable if e["gold_answer"] is not None]
    answered = [(r, e) for r, e in scorable if _confirmed_answer(r)]
    matched = [e for _, e in answered if e["correct"] is True]
    exact = sum(e.get("scoring_mode") == "normalized_exact" for e in matched)
    coverage = ratio(sum(_confirmed_answer(r) for r, _ in answerable), len(answerable))
    rows = [r for r, _ in pairs.values()]
    retrieved = [row for row in rows if row["selected_route"] in {"RAG", "SEARCH"}
                 and not row.get("retrieval_fallback")]
    tokens = {}
    for field in ("llm_input_tokens", "llm_output_tokens", "llm_total_tokens", "retrieved_context_tokens"):
        samples = []
        for row in rows:
            value = row.get(field)
            if value is None:
                continue
            expansion = row.get("query_expansion")
            if expansion and "model_calls" not in row:
                if field in {"llm_input_tokens", "llm_total_tokens"}:
                    value += expansion["input_tokens"]
                if field in {"llm_output_tokens", "llm_total_tokens"}:
                    value += expansion["output_tokens"]
            samples.append(value)
        tokens[field] = ratio(sum(samples), len(samples))
    latency = {}
    for field in ("total_end_to_end_ms", "base_generation_ms", "rag_generation_ms", "reranker_ms",
                  "search_ms", "embedding_ms", "retrieval_ms", "classifier_ms", "llm_generation_ms"):
        samples = []
        for row in rows:
            if row.get("measurement_mode") == "fixture" or row.get("error_type"):
                continue
            value = row.get(field)
            is_search = row["selected_route"] in {"RAG", "SEARCH"}
            attempted_retrieval = row.get("retrieval_attempted", is_search)
            generation_hit = row.get("cache_hits", row.get("cache_hit"))
            retrieval_hit = row.get("retrieval_cache_hits") or ()
            if field == "total_end_to_end_ms" and (generation_hit or retrieval_hit):
                continue
            if field in {"embedding_ms", "search_ms", "retrieval_ms", "reranker_ms"} and not attempted_retrieval:
                continue
            if field in {"embedding_ms", "search_ms", "retrieval_ms"} and retrieval_hit:
                continue
            if field == "reranker_ms" and ("reranking" in retrieval_hit or
                                            not row.get("reranker_candidate_count")):
                continue
            if field == "llm_generation_ms" and generation_hit:
                continue
            if field in {"base_generation_ms", "rag_generation_ms"}:
                branch = "base" if field.startswith("base") else "rag"
                if "branch_attempts" in row:
                    attempt = row["branch_attempts"].get(branch)
                    value = attempt["llm_generation_ms"] if attempt and not attempt["cache_hit"] else None
                elif not generation_hit and is_search == (branch == "rag"):
                    value = row.get("llm_generation_ms")
            if field == "retrieval_ms" and value is None:
                value = row.get("embedding_ms", 0) + row.get("search_ms", 0)
            if value is not None:
                samples.append(value)
        latency[field] = {"n": len(samples), "mean": ratio(sum(samples), len(samples)),
                          "median": float(np.median(samples)) if samples else None,
                          "p95": float(np.percentile(samples, 95)) if samples else None}
    cache_loading = [r["generation_cache_load_ms"] for r in rows
                     if r.get("generation_cache_load_ms") is not None and r.get("cache_hit")]
    latency["generation_cache_load_ms"] = {"n": len(cache_loading),
                                            "mean": ratio(sum(cache_loading), len(cache_loading))}
    accuracy = ratio(len(matched), len(scorable))
    selective = ratio(len(matched), len(answered))
    return {"n": len(rows), "answerable": len(answerable), "gold_available": len(scorable),
            "accuracy": accuracy, "exact_match": ratio(exact, len(scorable)), "answer_match": accuracy,
            "coverage": coverage, "selective_accuracy": selective,
            "selective_risk": 1 - selective if selective is not None else None,
            "retrieval_rate": ratio(len(retrieved), len(rows)), "tokens": tokens, "latency_ms": latency,
            "parse_failure_rate": ratio(sum(not row["parse_success"] for row in rows), len(rows)),
            "mean_model_calls": ratio(sum(r.get("model_calls", 1 + int(bool(r.get("query_expansion"))))
                                          for r in rows), len(rows)),
            "ask": _ask_metrics(pairs, problems)}


def paired_interval(before, after, seed, draws=2000):
    if not before:
        return None
    delta = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, draws, 100):
        indices = rng.integers(len(delta), size=(min(100, draws - start), len(delta)))
        means.extend(delta[indices].mean(axis=1))
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def _score(attempt):
    runtime, evaluation = attempt
    return _confirmed_answer(runtime) and evaluation["correct"] is True


def _write_table(output, fields, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows({k: row.get(k) for k in fields} for row in rows)
    atomic_text(output, stream.getvalue())


def _read_runs(runs, problems):
    entries = {}
    for label, system, directory in runs:
        if label in entries:
            raise ValueError(f"Duplicate report label: {label}")
        manifest, attempts = load_attempts(directory, system)
        for key, (row, grade) in attempts.items():
            if key not in problems:
                raise ValueError(f"Unexpected saved example {key}")
            problem = problems[key]
            if any(row[field] != problem[field] for field in ("source", "source_revision", "question_hash", "split")) \
                    or grade["gold_answer"] != problem["gold_answer"]:
                raise ValueError(f"Saved run disagrees with supplied record: {key}")
        if attempts.keys() != problems.keys():
            raise ValueError(f"{label} does not cover the complete supplied records file")
        entries[label] = (manifest, attempts, directory)
    return entries


def report_runs(records, runs, baseline, output, seed, figures=False):
    """Write per-dataset report tables, paired intervals, and optional static plots."""
    problems = {r["example_id"]: r for r in load_problems(records)}
    entries = _read_runs(runs, problems)
    if baseline not in entries:
        raise ValueError("Provide a reference run under --baseline")
    base = entries[baseline][1]
    scorable = [key for key, p in problems.items() if p.get("answerable", True) and p["gold_answer"] is not None]
    before = [_score(base[key]) for key in scorable]
    coverage_keys = [key for key, p in problems.items() if p.get("answerable", True)]
    covered_before = [_confirmed_answer(base[k][0]) for k in coverage_keys]
    report, table_a, table_b, table_d, table_e = {}, [], [], [], []
    dataset = ", ".join(sorted({p["source"] for p in problems.values()}))
    for label, (manifest, attempts, directory) in entries.items():
        for key in problems:
            comparable(base[key][0], attempts[key][0])
        after = [_score(attempts[key]) for key in scorable]
        covered = [_confirmed_answer(attempts[k][0]) for k in coverage_keys]
        result = summarize(attempts, problems)
        result["transitions"] = transition_metrics(before, after) if scorable else None
        result["accuracy_difference_ci95"] = paired_interval(before, after, seed)
        result["coverage_difference_ci95"] = paired_interval(covered_before, covered, seed)
        result["run_manifest_sha256"] = file_hash(directory / "manifest.json")
        result["run_id"] = manifest["run_id"]
        result["config"] = manifest["config"]
        first = next(iter(attempts.values()))[0]
        result["model_identity_hash"] = first["model_identity_hash"]
        result["generation_config_hash"] = first["generation_config_hash"]
        indexes = {row.get("retrieval_identity") for row, _ in attempts.values()
                   if row.get("retrieval_identity")}
        result["retrieval_identity"] = next(iter(indexes)) if len(indexes) == 1 else None
        report[label] = result
        table_b.append({**result, "dataset": dataset, "system": label,
                        "tokens": result["tokens"]["llm_total_tokens"],
                        "p95_ms": result["latency_ms"]["total_end_to_end_ms"]["p95"]})
        table_d.append({"system": label, "coverage": result["coverage"], **result["ask"]})
        if result["transitions"]:
            table_a.append({"method": label, "accuracy": result["accuracy"],
                            "context_tokens": result["tokens"]["retrieved_context_tokens"],
                            "retrieval_ms": result["latency_ms"]["retrieval_ms"]["mean"],
                            "total_ms": result["latency_ms"]["total_end_to_end_ms"]["mean"],
                            **result["transitions"]})
        for dimension in ("subject", "difficulty"):
            values = defaultdict(list)
            for key in scorable:
                actual = problems[key].get(dimension)
                if actual is not None:
                    values[str(actual)].append(key)
            for value, group in sorted(values.items()):
                b, a = [_score(base[k]) for k in group], [_score(attempts[k]) for k in group]
                table_e.append({"dimension": dimension, "value": value, "system": label, "n": len(group),
                                "base_accuracy": ratio(sum(b), len(b)), "system_accuracy": ratio(sum(a), len(a)),
                                **transition_metrics(b, a)})
    output = Path(output)
    write_json(output / "runs.json", {"baseline": baseline, "dataset": dataset,
                                      "split": sorted({p["split"] for p in problems.values()}),
                                      "records_sha256": file_hash(records), "runs": report})
    _write_table(output / "table_a_retrieval.csv",
                 ["method", "accuracy", "helpful", "harmful", "context_tokens", "retrieval_ms", "total_ms"], table_a)
    _write_table(output / "table_b_systems.csv",
                 ["dataset", "system", "accuracy", "coverage", "selective_accuracy",
                  "retrieval_rate", "tokens", "p95_ms", "exact_match", "answer_match"], table_b)
    _write_table(output / "table_d_abstention.csv",
                 ["system", "ask_precision", "ask_recall", "ask_f1", "false_answer_rate", "coverage"], table_d)
    _write_table(output / "table_e_groups.csv",
                 ["dimension", "value", "system", "n", "base_accuracy", "system_accuracy", "helpful", "harmful"], table_e)
    if figures:
        plot_runs(report, table_e, entries, problems, output / "figures")
    return report


def annotation_pool(records, runs, output, sample_size, seed, corpus=None):
    problems = {r["example_id"]: r for r in load_problems(records)}
    if any(p["source"] != HENDRYCKS or p["split"] != "validation" for p in problems.values()):
        raise ValueError("Relevance annotation requires Hendrycks validation records")
    entries = _read_runs(runs, problems)
    rows = []
    for p in stratified_sample(list(problems.values()), sample_size, seed):
        key = p["example_id"]
        pooled, rankings, token_counts = {}, {}, {}
        for label, (_, attempts, _) in entries.items():
            runtime = attempts[key][0]
            selected = runtime.get("retrieved_theorem_ids", [])
            candidates = runtime.get("retrieval_candidates", [])
            rankings[label] = list(dict.fromkeys(selected + [
                row.get("theorem_id") or row["document_id"] for row in candidates if row.get("document_id")]))
            token_counts[label] = runtime["retrieved_context_tokens"]
            for document in candidates:
                parent = document.get("theorem_id") or document.get("document_id")
                if parent:
                    pooled.setdefault(parent, {"theorem_id": parent, "title": document.get("title"),
                                               "url": document.get("url"), "grade": None})
            for parent in selected:
                pooled.setdefault(parent, {"theorem_id": parent, "title": None, "url": None, "grade": None})
        rows.append({"example_id": key, "question": p["question"], "candidate_theorems": [
            pooled[k] for k in sorted(pooled)], "rankings": rankings, "context_tokens": token_counts,
                     "applicable_evidence_exists": None})
    if corpus:
        import json
        wanted = {c["theorem_id"] for row in rows for c in row["candidate_theorems"]}
        documents = {}
        with Path(corpus).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["document_id"] in wanted:
                    documents[row["document_id"]] = row
        for row in rows:
            for candidate in row["candidate_theorems"]:
                doc = documents.get(candidate["theorem_id"], {})
                for name in ("title", "url", "statement", "proof", "categories"):
                    if doc.get(name):
                        candidate[name] = doc[name]
    write_jsonl(output, rows)
    return len(rows)


def relevance_metrics(annotations, output, k=4):
    if k < 1:
        raise ValueError("Relevance cutoff k must be positive")
    rows = read_jsonl(annotations)
    methods = defaultdict(list)
    evidence = []
    for row in rows:
        if row["applicable_evidence_exists"] is not None:
            evidence.append(bool(row["applicable_evidence_exists"]))
        grades = {}
        for candidate in row["candidate_theorems"]:
            grade = candidate["grade"]
            if grade is not None:
                if type(grade) is not int or not 0 <= grade <= 3:
                    raise ValueError("Relevance grade must be an integer from 0 to 3")
                grades[candidate["theorem_id"]] = grade
        relevant = {key for key, v in grades.items() if v >= 2}
        ideal = sum((2 ** g - 1) / math.log2(2 + i)
                    for i, g in enumerate(sorted(grades.values(), reverse=True)[:k]))
        for name, rank in row["rankings"].items():
            judged = [grades.get(key) for key in rank[:k]]
            hits = relevant.intersection(rank[:k])
            full_top = bool(grades) and all(v is not None for v in judged)
            dcg = sum((2 ** g - 1) / math.log2(2 + i) for i, g in enumerate(judged)
                      if g is not None)
            first = next((i for i, key in enumerate(rank, 1) if key in relevant), None)
            resolvable_mrr = bool(grades) and all(key in grades for key in rank[:first])
            methods[name].append({
                "precision": ratio(len(hits), k) if full_top else None,
                "pooled_recall": ratio(len(hits), len(relevant)) if full_top else None,
                "mrr": (1 / first if first else 0.0) if resolvable_mrr else None,
                "ndcg": ratio(dcg, ideal) if full_top else None,
                "applicable_theorem": bool(hits) if full_top else None,
                "theorem_diversity": len(hits) if full_top else None,
                "judged_at_k": sum(v is not None for v in judged),
                "evidence_tokens": row["context_tokens"][name],
            })
    metrics = {}
    for method, values in methods.items():
        metrics[method] = {}
        for field in values[0]:
            known = [r[field] for r in values if r[field] is not None]
            metrics[method][field] = {"n": len(known), "mean": ratio(sum(known), len(known))}
    result = {"status": "judged" if any(c["grade"] is not None for r in rows
                                       for c in r["candidate_theorems"]) else "pending_annotations",
              "k": k, "corpus_applicable_evidence_rate": ratio(sum(evidence), len(evidence)),
              "corpus_applicable_evidence_judgments": len(evidence), "methods": metrics}
    write_json(output, result)
    return result


ERROR_CATEGORIES = (
    "relevant_evidence_missing", "incorrect_theorem_selected", "theorem_assumptions_unsatisfied",
    "applicable_evidence_ignored", "distracting_evidence", "retrieval_regression",
    "calculation_error", "uncertainty_estimation_error", "router_a_missed_opportunity",
    "router_a_unnecessary_retrieval", "router_b_abstained_on_answerable",
    "router_b_answered_unanswerable", "missing_information_detection_error",
    "answer_parser_or_scoring_failure",
)


def error_sample(records, runs, baseline, output, sample_size, seed):
    problems = {r["example_id"]: r for r in load_problems(records)}
    if any(p["source"] != HENDRYCKS or p["split"] != "validation" for p in problems.values()):
        raise ValueError("Development error analysis requires Hendrycks validation")
    entries = _read_runs(runs, problems)
    base = entries[baseline][1]
    distractors = [(label, attempts) for label, (_, attempts, _) in entries.items() if label != baseline]
    candidate_keys = {key for label, attempts in distractors
                      for key, (_, grade) in attempts.items() if grade["correct"] is not True}
    sampled = stratified_sample([p for k, p in problems.items() if k in candidate_keys], sample_size, seed)
    rows = []
    for p in sampled:
        key = p["example_id"]
        traces = {}
        for label, (_, attempts, _) in entries.items():
            row, grade = attempts[key]
            candidates = []
            if label != baseline and _score(base[key]) and not _score(attempts[key]) \
                    and row["selected_route"] in {"SEARCH", "RAG"} and row.get("action") != "ASK":
                candidates.append("retrieval_regression")
            if not row["parse_success"] or grade.get("scoring_error"):
                candidates.append("answer_parser_or_scoring_failure")
            traces[label] = {"route": row["selected_route"], "action": row.get("action"),
                             "raw_answer": row.get("raw_answer"), "parsed_answer": row.get("parsed_answer"),
                             "theorem_ids": row.get("retrieved_theorem_ids", []), "correct": grade["correct"],
                             "ask_reason": row.get("ask_reason"), "observable_categories": candidates}
        rows.append({"example_id": key, "question": p["question"], "gold_answer": p["gold_answer"],
                     "runs": traces, "review_categories": list(ERROR_CATEGORIES),
                     "review": {"status": "pending", "categories": [], "notes": ""}})
    write_jsonl(output, rows)
    return len(rows)


def assess_b(records, base_dir, rag_dir, policy_a, policy_b, output):
    problems = {p["example_id"]: p for p in load_problems(records)}
    entries = _read_runs([("base", "S0", base_dir), ("rag", "S1", rag_dir)], problems)
    base, rag = entries["base"][1], entries["rag"][1]
    if any(type(p.get("answerable")) is not bool for p in problems.values()):
        raise ValueError("Router B assessment requires explicit answerability labels")
    reports = {}
    for a_name, b_name in (("rule", "rule"), ("logistic", "learned")):
        if a_name not in policy_a.artifact["models"] or b_name not in policy_b.artifact["models"]:
            continue
        forced, deployed = {}, {}
        for key, p in problems.items():
            left, right = base[key][0], rag[key][0]
            comparable(left, right)
            for policy in (policy_a, policy_b):
                policy.check(left["model_identity_hash"], left["generation_config_hash"], right["retrieval_identity"])
            before = feature_values(p["question"], left)
            after = feature_values(p["question"], left, right)
            search, a_score = policy_decisions(policy_a, a_name, before)
            ask, b_score = policy_decisions(policy_b, b_name, after)
            forced[key] = dict(right, action="ASK" if ask else "ANSWER", router_score=b_score), None
            if search:
                deployed[key] = dict(forced[key][0], selected_route="SEARCH"), None
            else:
                deployed[key] = dict(left, action="ANSWER", selected_route="KNOW", router_score=a_score), None
        reports[b_name] = {"forced": _ask_metrics(forced, problems), "deployed": _ask_metrics(deployed, problems)}
    write_json(output, reports)
    return reports


def _plot_context(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .18, "figure.dpi": 150})
    output.mkdir(parents=True, exist_ok=True)
    return plt


def _save(plt, fig, output, name):
    fig.tight_layout()
    fig.savefig(output / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_runs(report, groups, entries, problems, output):
    plt = _plot_context(output)
    palette = dict(zip(report, plt.get_cmap("tab10").colors * (1 + len(report) // 10)))
    usable = {label: r for label, r in report.items() if r["accuracy"] is not None}
    if usable:
        fig, ax = plt.subplots()
        ax.bar(list(usable), [r["accuracy"] for r in usable.values()],
               color=[palette[label] for label in usable])
        ax.set(ylabel="Confirmed answer accuracy", ylim=(0, 1))
        ax.tick_params(axis="x", rotation=25)
        _save(plt, fig, output, "accuracy_by_method")
    for name, axis, getter in (
        ("accuracy_vs_retrieval", "Retrieval rate", lambda r: r["retrieval_rate"]),
        ("accuracy_vs_tokens", "Mean tokens per question", lambda r: r["tokens"]["llm_total_tokens"]),
        ("accuracy_vs_latency", "Mean live latency (ms)", lambda r: r["latency_ms"]["total_end_to_end_ms"]["mean"]),
    ):
        points = [(label, getter(r), r["accuracy"]) for label, r in usable.items() if getter(r) is not None]
        if not points:
            continue
        fig, ax = plt.subplots()
        for label, x, y in points:
            ax.scatter(x, y, label=label, color=palette[label])
        ax.set(xlabel=axis, ylabel="Confirmed answer accuracy", ylim=(0, 1))
        ax.legend()
        _save(plt, fig, output, name)
    transitions = {n: r["transitions"] for n, r in usable.items() if r["transitions"]}
    if transitions:
        fig, ax = plt.subplots()
        loc = np.arange(len(transitions))
        ax.bar(loc - .18, [r["helpful"] for r in transitions.values()], .36, label="Helpful", color="#0072b2")
        ax.bar(loc + .18, [r["harmful"] for r in transitions.values()], .36, label="Harmful", color="#d55e00")
        ax.set(xticks=loc, xticklabels=list(transitions), ylabel="Paired questions")
        ax.legend()
        _save(plt, fig, output, "helpful_harmful")
    for dimension in ("subject", "difficulty"):
        selected = [r for r in groups if r["dimension"] == dimension]
        if not selected:
            continue
        fig, ax = plt.subplots(figsize=(8, 4))
        values = sorted({r["value"] for r in selected})
        for label in usable:
            points = {r["value"]: r["system_accuracy"] for r in selected if r["system"] == label}
            ax.plot(values, [points.get(v, np.nan) for v in values], marker="o", label=label, color=palette[label])
        ax.set(ylabel="Confirmed answer accuracy", ylim=(0, 1))
        ax.tick_params(axis="x", rotation=30)
        ax.legend()
        _save(plt, fig, output, f"accuracy_by_{dimension}")

    latency = {}
    for label, (_, attempts, _) in entries.items():
        timings = [row["retrieval_ms"] for row, _ in attempts.values()
                   if row.get("retrieval_ms") is not None and not row.get("retrieval_cache_hits")
                   and row.get("measurement_mode") != "fixture"]
        if timings:
            latency[label] = timings
    if latency:
        fig, ax = plt.subplots()
        ax.boxplot(list(latency.values()))
        ax.set(xticks=range(1, len(latency) + 1), xticklabels=list(latency), ylabel="Retrieval latency (ms)")
        _save(plt, fig, output, "retrieval_latency")

    fig, ax = plt.subplots()
    curves = 0
    for label, (_, attempts, _) in entries.items():
        scores = [(row["router_scores"]["ask"], evaluation["correct"] is True or
                   evaluation.get("counterfactual_correct") is True, key)
                  for key, (row, evaluation) in attempts.items()
                  if row.get("router_scores", {}).get("ask") is not None
                  and problems[key].get("answerable", True) and problems[key]["gold_answer"] is not None]
        if not scores:
            continue
        scores.sort()
        correct = 0
        curve = []
        for i, (score, good, _) in enumerate(scores, 1):
            correct += good
            if i == len(scores) or score != scores[i][0]:
                curve.append((i / len(scores), 1 - correct / i))
        ax.plot(*zip(*curve), label=label, color=palette[label])
        curves += 1
    if curves:
        ax.set(xlabel="Coverage among scored routing decisions", ylabel="Selective risk")
        ax.legend()
        _save(plt, fig, output, "risk_coverage")
    else:
        plt.close(fig)

    fig, ax = plt.subplots()
    shown = False
    types = sorted({kind for r in report.values() for kind in r["ask"]["by_corruption"]})
    for label, r in report.items():
        by_type = r["ask"]["by_corruption"]
        if by_type:
            ax.plot(types, [by_type.get(k, {}).get("ask_recall", np.nan) for k in types],
                    marker="o", label=label, color=palette[label])
            shown = True
    if shown:
        ax.set(ylabel="ASK recall", ylim=(0, 1))
        ax.tick_params(axis="x", rotation=25)
        ax.legend()
        _save(plt, fig, output, "abstention_by_corruption")
    else:
        plt.close(fig)


def policy_report(paths, output, figures):
    rows = []
    summaries = []
    for path in paths:
        summary = read_json(path)
        summaries.append(summary)
        for name, stats in summary["metrics"].items():
            if "macro_f1" in stats:
                rows.append({"router": f"{summary['stage']}:{name}", **stats})
    _write_table(output / "table_c_routers.csv",
                 ["router", "macro_f1", "auroc", "auprc", "retrieval_rate", "accuracy", "brier"], rows)
    if figures:
        plot_policies(summaries, output / "figures")
    return rows


def plot_policies(summaries, output):
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import precision_recall_curve, roc_curve

    plt = _plot_context(output)
    for axis, title in (("retrieval_rate", "Retrieval rate"), ("mean_tokens", "Mean tokens per question")):
        fig, ax = plt.subplots()
        shown = False
        for summary in summaries:
            if summary["stage"] != "a":
                continue
            for method in ("rule", "logistic", "utility"):
                trace = summary["metrics"].get(method, {}).get("trace", [])
                values = sorted({(row[axis], row["accuracy"]) for row in trace
                                 if row.get(axis) is not None})
                if values:
                    ax.plot(*zip(*values), marker="o", markersize=3, label=method)
                    shown = True
        if shown:
            ax.set(xlabel=title, ylabel="Validation answer accuracy")
            ax.legend()
            _save(plt, fig, output, f"router_a_accuracy_vs_{axis}")
        else:
            plt.close(fig)
    for stage in ("a", "b"):
        for kind in ("roc", "pr", "calibration"):
            fig, ax = plt.subplots()
            shown = False
            for summary in summaries:
                if summary["stage"] != stage:
                    continue
                predictions = summary["validation_predictions"]
                for name, stats in summary["metrics"].items():
                    if name not in ("logistic", "utility", "confidence", "missing", "retrieval"):
                        continue
                    pairs = [(int(row["label"] == "SEARCH") if stage == "a" else row["label"], row["scores"][name])
                             for row in predictions if row["label"] != "UNRESOLVED" and name in row["scores"]]
                    if not pairs or len({y for y, _ in pairs}) < 2:
                        continue
                    y, scores = zip(*pairs)
                    if kind == "roc":
                        x, values, _ = roc_curve(y, scores)
                        labels = ("False-positive rate", "True-positive rate")
                    elif kind == "pr":
                        values, x, _ = precision_recall_curve(y, scores)
                        labels = ("Recall", "Precision")
                    elif any(not 0 <= v <= 1 for v in scores):
                        continue
                    else:
                        values, x = calibration_curve(y, scores, n_bins=8, strategy="quantile")
                        labels = ("Mean predicted probability", "Observed fraction")
                    ax.plot(x, values, label=name)
                    shown = True
            if shown:
                ax.set(xlabel=labels[0], ylabel=labels[1], xlim=(0, 1), ylim=(0, 1))
                ax.legend()
                _save(plt, fig, output, f"router_{stage}_{kind}")
            else:
                plt.close(fig)
        for summary in summaries:
            if summary["stage"] != stage:
                continue
            for method, stats in summary["metrics"].items():
                if "selection" not in stats or method == "base_abstention":
                    continue
                matrix = np.zeros((2, 2), dtype=int)
                selection = stats["selection"]
                for row in summary["validation_predictions"]:
                    if row["label"] == "UNRESOLVED" or method not in row["scores"]:
                        continue
                    truth = int(row["label"] == "SEARCH") if stage == "a" else row["label"]
                    value = row["scores"][method]
                    predicted = value > selection["penalty"] if method == "utility" else value >= selection["threshold"]
                    matrix[truth, int(predicted)] += 1
                if not matrix.sum():
                    continue
                labels = ("KNOW", "SEARCH") if stage == "a" else ("ANSWER", "ASK")
                fig, ax = plt.subplots()
                ax.imshow(matrix, cmap="Blues")
                for y, x in np.ndindex(matrix.shape):
                    ax.text(x, y, str(matrix[y, x]), ha="center", va="center",
                            color="white" if matrix[y, x] > matrix.max() / 2 else "black")
                ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=labels, yticklabels=labels,
                       xlabel="Predicted", ylabel="Reference")
                ax.grid(False)
                _save(plt, fig, output, f"router_{stage}_{method}_confusion")
