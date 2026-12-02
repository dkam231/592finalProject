"""Majority vote over the saved answers of several retrieval methods.

Each method's parsed final answer is one vote. Answers the project grader would
treat as equal (normalized exact match, else Math-Verify in either direction)
share a cluster. The largest cluster wins. Votes arrive in tie-break order, so a
tie goes to the cluster holding the earliest voter. A question where no voter
produced an answer keeps the first voter's attempt. The baseline (R0 in the
sweep) never votes; it is only scored alongside the vote for comparison.

The voted answer is scored with the saved grade of the earliest method in the
winning cluster, so the vote uses exactly the grades in the per-method tables
and nothing is regraded against the gold answer.
"""
from collections import Counter
from functools import lru_cache
from math import comb

from .answers import _load_verifier, _timeout_error, normalize_answer
from .research_report import _confirmed_answer, _score, paired_interval


@lru_cache(maxsize=None)
def _parsed(text):
    parse, _ = _load_verifier()
    try:
        return parse("$" + text + "$", fallback_mode="no_fallback", parsing_timeout=3,
                     raise_on_error=True) or None
    except (Exception, _timeout_error()):
        return None


@lru_cache(maxsize=None)
def same_answer(left, right):
    """True when the grader would accept either answer as the other."""
    left, right = normalize_answer(left), normalize_answer(right)
    if left == right:
        return True
    a, b = _parsed(left), _parsed(right)
    if not a or not b:
        return False
    _, verify = _load_verifier()
    for gold, prediction in ((a, b), (b, a)):
        try:
            if verify(gold, prediction, timeout_seconds=3, raise_on_error=True):
                return True
        except (Exception, _timeout_error()):
            continue
    return False


def majority_vote(votes):
    """Cluster (method, answer) votes given in tie-break order.

    Returns (winner, clusters). Each cluster is {"answer", "methods"}; the answer
    is its first member's. Missing or empty answers cast no vote. The winner is
    None when nobody answered.
    """
    clusters = []
    for method, answer in votes:
        if answer is None or not normalize_answer(answer):
            continue
        for cluster in clusters:
            if same_answer(cluster["answer"], answer):
                cluster["methods"].append(method)
                break
        else:
            clusters.append({"answer": answer, "methods": [method]})
    # Clusters are ordered by their earliest member, and max() keeps the first of equal sizes.
    winner = max(clusters, key=lambda cluster: len(cluster["methods"]), default=None)
    return winner, clusters


def vote_decision(votes, planned, stop_at=None):
    """Decide whether to stop calling methods after the votes collected so far.

    ``votes`` are (method, answer) pairs in tie-break order and ``planned`` is the
    number of voters in the full order. Stop when the leading answer has ``stop_at``
    votes, or when no outcome of the remaining calls could change the winner (so with
    ``stop_at=None`` the result always equals the full vote). Returns (stop, winner, clusters).
    """
    winner, clusters = majority_vote(votes)
    remaining = planned - len(votes)
    if remaining <= 0:
        return True, winner, clusters
    sizes = sorted((len(c["methods"]) for c in clusters), reverse=True) + [0, 0]
    lead, second = sizes[0], sizes[1]
    # Another existing answer can reach second + remaining votes and a new answer at most
    # remaining, so a strict lead over second + remaining cannot be caught or tied.
    if lead > second + remaining:
        return True, winner, clusters
    return bool(stop_at and lead >= stop_at), winner, clusters


def usable_vote(runtime):
    """The answer a saved or live attempt contributes to the vote (None when it errored)."""
    return runtime.get("parsed_answer") if _confirmed_answer(runtime) else None


def sequential_questions(attempts, order, stop_at=None, baseline=None):
    """Replay the early-stopping vote on saved attempts to estimate accuracy and cost."""
    reference = baseline or order[0]
    rows = []
    for key in sorted(attempts[order[0]]):
        votes = []
        for method in order:
            votes.append((method, usable_vote(attempts[method][key][0])))
            stop, winner, _ = vote_decision(votes, len(order), stop_at)
            if stop:
                break
        called = [method for method, _ in votes]
        chosen = winner["methods"][0] if winner else order[0]
        rows.append({
            "example_id": key, "calls": called, "chosen_method": chosen,
            "winner_votes": len(winner["methods"]) if winner else 0,
            "correct": _score(attempts[chosen][key]),
            "baseline_correct": _score(attempts[reference][key]),
            "tokens": sum(attempts[m][key][0].get("llm_total_tokens") or 0 for m in called),
            "baseline_tokens": attempts[reference][key][0].get("llm_total_tokens") or 0,
        })
    return rows


def mcnemar_exact(gains, losses):
    """Two-sided exact McNemar p-value from the discordant pair counts."""
    n, k = gains + losses, min(gains, losses)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def vote_questions(attempts, methods, baseline=None):
    """Vote on every question with ``methods`` as the voters, in tie-break order.

    ``attempts`` maps method -> {example_id: (runtime, evaluation)}. A ``baseline``
    is scored on each question for comparison but never casts a vote; without one,
    the first voter is the comparison.
    """
    reference = baseline or methods[0]
    compared = list(methods) + ([reference] if reference not in methods else [])
    keys = set(attempts[compared[0]])
    for method in compared[1:]:
        if set(attempts[method]) != keys:
            raise ValueError(f"{method} does not cover the same questions as {compared[0]}")
    rows = []
    for key in sorted(keys):
        votes = [(method, usable_vote(attempts[method][key][0])) for method in methods]
        winner, clusters = majority_vote(votes)
        chosen = winner["methods"][0] if winner else methods[0]
        rows.append({
            "example_id": key,
            "chosen_method": chosen,
            "voted_answer": winner["answer"] if winner else None,
            "winner_votes": len(winner["methods"]) if winner else 0,
            "winner_methods": winner["methods"] if winner else [],
            "answered_methods": sum(answer is not None for _, answer in votes),
            "clusters": len(clusters),
            "correct": _score(attempts[chosen][key]),
            "method_correct": {method: _score(attempts[method][key]) for method in methods},
            "baseline": reference,
            "baseline_correct": _score(attempts[reference][key]),
            "tokens": sum(attempts[method][key][0].get("llm_total_tokens") or 0 for method in methods),
            "baseline_tokens": attempts[reference][key][0].get("llm_total_tokens") or 0,
        })
    return rows


def _paired(before, after, seed):
    gains = sum(a and not b for b, a in zip(before, after))
    losses = sum(b and not a for b, a in zip(before, after))
    return {"delta": (sum(after) - sum(before)) / len(before), "gains": gains, "losses": losses,
            "mcnemar_p": mcnemar_exact(gains, losses), "ci95": paired_interval(before, after, seed)}


def summarize_votes(rows, methods, seed=592):
    """Vote accuracy, paired comparisons against the baseline and the best single voter,
    and accuracy by how many voters agreed with the voted answer."""
    n = len(rows)
    voted = [row["correct"] for row in rows]
    baseline = [row["baseline_correct"] for row in rows]
    per_method = {m: [row["method_correct"][m] for row in rows] for m in methods}
    accuracy = {m: sum(values) / n for m, values in per_method.items()}
    best = max(methods, key=lambda m: (accuracy[m], -methods.index(m)))
    agreement = []
    for votes in range(len(methods), 0, -1):
        level = [row for row in rows if row["winner_votes"] == votes]
        kept = [row for row in rows if row["winner_votes"] >= votes]
        agreement.append({
            "winner_votes": votes, "questions": len(level),
            "accuracy": sum(r["correct"] for r in level) / len(level) if level else None,
            "coverage_if_answer_at_least": len(kept) / n,
            "selective_accuracy_at_least": sum(r["correct"] for r in kept) / len(kept) if kept else None,
        })
    return {
        "questions": n, "methods": list(methods),
        "vote_accuracy": sum(voted) / n,
        "method_accuracy": accuracy,
        "best_single_method": best,
        "baseline": rows[0]["baseline"] if rows else None,
        "baseline_accuracy": sum(baseline) / n,
        "vote_vs_baseline": {"method": rows[0]["baseline"] if rows else None, **_paired(baseline, voted, seed)},
        "vote_vs_best_single": {"method": best, **_paired(per_method[best], voted, seed)},
        "oracle_any_correct": sum(any(r["method_correct"].values()) for r in rows) / n,
        "chosen_method_counts": dict(Counter(r["chosen_method"] for r in rows)),
        "no_answer_questions": sum(r["winner_votes"] == 0 for r in rows),
        "mean_tokens_vote": sum(r["tokens"] for r in rows) / n,
        "mean_tokens_baseline": sum(r["baseline_tokens"] for r in rows) / n,
        "agreement": agreement,
    }
