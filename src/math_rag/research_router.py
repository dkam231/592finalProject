"""Train and apply the pre-retrieval and post-retrieval policies from saved attempts."""
from collections import Counter
import math
from pathlib import Path
import os
import re
import tempfile

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .answers import normalize_answer
from .io import digest, file_hash, write_json

VERSION = "generation-routing-v1"
PRE = ("question_length", "response_length", "parse_success", "terminated",
       "mean_answer_logprob", "min_answer_logprob", "answer_entropy",
       "self_reported_confidence", "self_consistency", "missing_information")
POST_CONFIDENCE = tuple("post_" + name for name in PRE[1:-1]) + (
    "confidence_change", "answer_changed",
)
POST_MISSING = ("post_missing_information", "contradiction", "missing_value",
                "missing_constraint", "ambiguous_target", "no_unique_solution")
POST_RETRIEVAL = ("dense_top", "dense_mean", "dense_gap", "bm25_top", "shared_candidates",
                  "ranking_agreement", "reranker_top", "reranker_gap", "theorem_count",
                  "context_tokens")
B_SCHEMAS = {
    "confidence": POST_CONFIDENCE,
    "missing": POST_CONFIDENCE + POST_MISSING,
    "retrieval": POST_CONFIDENCE + POST_MISSING + POST_RETRIEVAL,
}
CANDIDATES = (.01, .1, 1.0, 10.0)
PENALTIES = (0.0, .01, .025, .05, .1)
# Require a positive assertion of underspecification, rather than low solver confidence.
DIAGNOSTICS = {
    "contradiction": r"\b(?:contradictory premises|inconsistent (?:premises|conditions)|the premises (?:contradict|are inconsistent)|CONTRADICTION)\b",
    "missing_value": r"\b(?:missing|unspecified|not given) (?:numeric )?(?:value|quantity|length|amount)\b|\b(?:value|quantity|length|amount)\b[^.!?\n]{0,55}\b(?:is missing|is not (?:given|specified))\b",
    "missing_constraint": r"\b(?:missing|unspecified|required) (?:constraint|condition|equation|parameter)\b|\b(?:constraint|condition|equation|parameter)\b[^.!?\n]{0,55}\b(?:is missing|is not (?:given|specified))\b",
    "ambiguous_target": r"\b(?:ambiguous (?:target|request|quantity)|(?:target|requested quantity) is ambiguous)\b",
    "no_unique_solution": r"\b(?:no unique solution|not uniquely determined|multiple solutions)\b",
    "missing_information": r"\b(?:underspecified|insufficient (?:information|data)|not enough information|cannot be determined from the (?:given|provided))\b",
}


def _finite(value):
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def _diagnostics(row):
    text = (row.get("raw_answer") or "").rsplit("</think>", 1)[-1]
    if "<think>" in text:
        text = ""
    result = {key: int(bool(re.search(pattern, text, re.I))) for key, pattern in DIAGNOSTICS.items()}
    result["missing_information"] = int(any(result.values()))
    return result


def _generation_features(row):
    metadata = row.get("generation_metadata") or {}
    response = metadata.get("raw_response") or {}
    choice = (response.get("choices") or [{}])[0]
    # Only token statistics already returned by the frozen backend are used.
    answer_tokens = []
    content = (choice.get("logprobs") or {}).get("content") or []
    if content:
        generated = "".join(token.get("token", "") for token in content)
        markers = list(re.finditer(r"(?im)^[ \t]*FINAL_ANSWER:[ \t]*([^\n]+)", generated))
        if markers:
            left, right = markers[-1].span(1)
            offset = 0
            for token in content:
                end = offset + len(token.get("token", ""))
                if offset < right and end > left:
                    answer_tokens.append(token)
                offset = end
    probabilities = [value for token in answer_tokens
                     if (value := _finite(token.get("logprob"))) is not None]
    mean = sum(probabilities) / len(probabilities) if probabilities else None
    entropy = []
    for token in answer_tokens:
        masses = [math.exp(value) for alt in (token.get("top_logprobs") or [])
                  if (value := _finite(alt.get("logprob"))) is not None and value <= 0]
        if masses:
            tail = max(0.0, 1.0 - sum(masses))
            entropy.append(-sum(p * math.log(p) for p in [*masses, tail] if p > 0))
    return {
        "response_length": _finite(row.get("llm_output_tokens")),
        "parse_success": int(bool(row.get("parse_success"))),
        "terminated": int(row.get("finish_reason") == "stop"),
        "mean_answer_logprob": mean,
        "min_answer_logprob": min(probabilities, default=None),
        "answer_entropy": sum(entropy) / len(entropy) if entropy else None,
        "self_reported_confidence": _finite(metadata.get("self_reported_confidence")),
        "self_consistency": _finite(metadata.get("self_consistency")),
        **_diagnostics(row),
    }


def feature_values(question, base, rag=None):
    """Extract a feature allowlist from visible questions, generations, and retrieval traces."""
    base_features = _generation_features(base)
    values = {"question_length": len(question.split()), **{name: base_features[name]
                                                           for name in PRE if name in base_features}}
    if rag is None:
        return values
    post = _generation_features(rag)
    values.update({f"post_{name}": post[name] for name in PRE if name in post})
    values.update({name: post[name] for name in POST_MISSING if name in post})
    base_answer, rag_answer = base.get("parsed_answer"), rag.get("parsed_answer")
    values["answer_changed"] = (int(normalize_answer(base_answer) != normalize_answer(rag_answer))
                                if base_answer and rag_answer else None)
    a, b = base_features["mean_answer_logprob"], post["mean_answer_logprob"]
    values["confidence_change"] = b - a if a is not None and b is not None else None
    candidates = rag.get("retrieval_candidates") or []
    branches = rag.get("branch_candidates", {})
    dense = ([row["score"] for row in branches["dense"]] if "dense" in branches else
             sorted((row["dense_score"] for row in candidates if "dense_score" in row), reverse=True))
    sparse = ([row["score"] for row in branches["sparse"]] if "sparse" in branches else
              [row["sparse_score"] for row in candidates if "sparse_score" in row])
    reranked = sorted((row["reranker_score"] for row in candidates if "reranker_score" in row),
                      reverse=True)
    values.update(dense_top=dense[0] if dense else None,
                  dense_mean=sum(dense) / len(dense) if dense else None,
                  dense_gap=dense[0] - dense[1] if len(dense) > 1 else None,
                  bm25_top=max(sparse, default=None),
                  shared_candidates=rag.get("shared_candidates"),
                  ranking_agreement=rag.get("ranking_agreement"),
                  reranker_top=reranked[0] if reranked else None,
                  reranker_gap=reranked[0] - reranked[1] if len(reranked) > 1 else None,
                  theorem_count=(len(set(rag["retrieved_theorem_ids"]))
                                 if "retrieved_theorem_ids" in rag else None),
                  context_tokens=rag.get("retrieved_context_tokens"))
    return values


def uncertainty(values, prefix=""):
    missing = values.get(prefix + "missing_information", 0)
    invalid = not (values.get(prefix + "parse_success") and values.get(prefix + "terminated"))
    logprob = values.get(prefix + "mean_answer_logprob")
    confidence = values.get(prefix + "self_reported_confidence")
    if isinstance(confidence, (int, float)) and 0 <= confidence <= 1:
        doubt = 1 - confidence
    elif logprob is not None:
        doubt = 1 - math.exp(min(logprob, 0))
    else:
        doubt = 0.0
    return max(float(invalid), 2.0 * missing, doubt)


def decision_reason(row, features, retrieved):
    """Return a clarification or abstention, using the solver's explicit diagnosis when available."""
    signals = _diagnostics(row)
    codes = {
        "contradiction": ("CONTRADICTION", "The stated premises appear to contradict each other. Could you confirm which condition applies?"),
        "missing_value": ("MISSING_VALUE", "Could you provide the missing numerical value?"),
        "missing_constraint": ("MISSING_CONSTRAINT", "Could you specify the missing condition?"),
        "ambiguous_target": ("AMBIGUOUS_TARGET", "Which quantity should I solve for?"),
        "no_unique_solution": ("NO_UNIQUE_SOLUTION", "Which additional constraint should determine a unique solution?"),
        "missing_information": ("MISSING_CONSTRAINT", "Could you provide the additional information needed to determine a solution?"),
    }
    visible = (row.get("raw_answer") or "").rsplit("</think>", 1)[-1]
    visible = visible.split("FINAL_ANSWER:", 1)[0]
    for key, (reason, default) in codes.items():
        if not signals[key]:
            continue
        sentences = re.split(r"(?<=[.!?])\s+|\n", visible)
        detail = next((s.strip() for s in sentences if re.search(DIAGNOSTICS[key], s, re.I)
                       and 12 <= len(s.strip()) <= 240), "")
        detail = re.sub(r"(?i)^(?:SOLUTION:|[-*]+)\s*", "", detail)
        if key == "contradiction" and detail:
            return reason, detail
        if detail:
            targeted = next((s.strip() for s in sentences if re.match(
                r"\s*(?:could|can|what|which|please|how)\b", s, re.I)
                and s.strip().endswith("?") and 12 <= len(s.strip()) <= 180), None)
            entity = re.match(r"(the [^.!?]{2,72}?) is (?:missing|not (?:given|specified))\b",
                              detail, re.I)
            if targeted or entity:
                return reason, targeted or f"What is {entity[1][0].lower() + entity[1][1:]}?"
            return reason, default
        return reason, default
    if retrieved and features.get("theorem_count") == 0:
        return "RETRIEVAL_INSUFFICIENT", "I could not find enough applicable evidence to give a reliable answer."
    return "SOLVER_UNCERTAINTY", "I could not solve this problem reliably."


def required_policies(systems):
    result = set()
    if set(systems) & {"B1", "B4", "B5", "B6", "B7", "B8"}:
        result.add("a")
    if set(systems) & {"B7", "B8"}:
        result.add("b")
    return sorted(result)


def _matrix(rows, schema):
    return np.array([[row.get(name, np.nan) if row.get(name) is not None else np.nan
                      for name in schema] for row in rows], dtype=float)


def _validate(train, validation, stage):
    if not train or not validation:
        raise ValueError("Both training and validation feature rows are required")
    for name, rows in (("train", train), ("validation", validation)):
        if any(row["split"] != name or row["source"] != "PrimeIntellect/Hendrycks-Math" for row in rows):
            raise ValueError("Only Hendrycks train/validation rows may fit or tune routing")
        if len({r["example_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate router examples")
    for key in ("question_hash", "group_id"):
        if {r[key] for r in train} & {r[key] for r in validation}:
            raise ValueError(f"Train/validation overlap in {key}")
    identities = {digest(r["provenance"]): r["provenance"] for r in train + validation}
    if len(identities) != 1:
        raise ValueError("Mixed solver, decoding, or retrieval provenance in router data")
    if stage == "b" and any(r.get("answerable") not in (True, False) for r in train + validation):
        raise ValueError("Router B requires validated answerability labels")
    return next(iter(identities.values()))


def _classification(y, probabilities, choices):
    count = len(y)
    data = {"count": count, "accuracy": float(np.mean(choices == y)) if count else None,
            "macro_f1": None, "precision": None, "recall": None, "auroc": None, "auprc": None,
            "brier": None}
    if count:
        data.update(macro_f1=float(f1_score(y, choices, labels=[0, 1], average="macro", zero_division=0)),
                    precision=float(precision_score(y, choices, zero_division=0)),
                    recall=float(recall_score(y, choices, zero_division=0)))
        if probabilities is not None:
            data["brier"] = float(brier_score_loss(y, probabilities))
            if len(set(y)) == 2:
                data.update(auroc=float(roc_auc_score(y, probabilities)),
                            auprc=float(average_precision_score(y, probabilities)))
    return data


def _fit_probabilities(train, validation, y, vy, schema, seed, min_class):
    if min(Counter(y).get(k, 0) for k in (0, 1)) < min_class or len(set(vy)) < 2:
        return None, {"status": "insufficient_class_support", "train_counts": dict(Counter(map(int, y))),
                      "validation_counts": dict(Counter(map(int, vy)))}
    x = _matrix(train, schema)
    vx = _matrix(validation, schema)
    best, trace = None, []
    for c in CANDIDATES:
        pipe = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(),
                             LogisticRegression(C=c, random_state=seed, max_iter=3000))
        pipe.fit(x, y)
        probabilities = pipe.predict_proba(vx)[:, 1]
        brier = float(brier_score_loss(vy, probabilities))
        trace.append({"C": c, "brier": brier})
        if best is None or brier < best[0]:
            best = brier, c, pipe
    _, c, pipe = best
    return pipe, {"C": c, "features": list(schema), "regularization": trace,
                  "coefficients": dict(zip(schema, map(float, pipe[-1].coef_[0]))),
                  "train_counts": dict(Counter(map(int, y)))}


def _accuracy(rows, choices):
    result = [r["rag_correct"] if retrieve else r["base_correct"] for r, retrieve in zip(rows, choices)]
    return float(np.mean(result)), float(np.mean(choices))


def _mean_tokens(rows, choices):
    usage = []
    for row, choice in zip(rows, choices):
        base = row.get("base_tokens")
        extra = row.get("incremental_rag_tokens") if choice else 0
        if base is not None and extra is not None:
            usage.append(base + extra)
    return float(np.mean(usage)) if usage else None


def _search_threshold(rows, scores, thresholds, penalty):
    trace = []
    for threshold in thresholds:
        choose = scores >= threshold
        accuracy, rate = _accuracy(rows, choose)
        trace.append({"threshold": float(threshold), "accuracy": accuracy, "retrieval_rate": rate,
                      "mean_tokens": _mean_tokens(rows, choose),
                      "objective": accuracy - penalty * rate})
    return max(trace, key=lambda record: (record["objective"], -record["retrieval_rate"])), trace


def _ask_threshold(y, scores, thresholds):
    trace = []
    for threshold in thresholds:
        choose = scores >= threshold
        f1 = f1_score(y, choose, labels=[0, 1], average="macro", zero_division=0)
        trace.append({"threshold": float(threshold), "macro_f1": float(f1),
                      "ask_rate": float(np.mean(choose))})
    return max(trace, key=lambda record: (record["macro_f1"], -record["ask_rate"])), trace


def _evaluation_a(rows, scores, chosen, probabilities=None):
    resolved = [i for i, row in enumerate(rows) if row["label"] != "UNRESOLVED"]
    y = [int(rows[i]["label"] == "SEARCH") for i in resolved]
    summary = _classification(y, probabilities[resolved] if probabilities is not None else None,
                              chosen[resolved])
    if len(set(y)) == 2:
        summary.update(auroc=float(roc_auc_score(y, scores[resolved])),
                       auprc=float(average_precision_score(y, scores[resolved])))
    summary["accuracy"], summary["retrieval_rate"] = _accuracy(rows, chosen)
    summary["mean_tokens"] = _mean_tokens(rows, chosen)
    summary["classifier_accuracy"] = (float(np.mean(chosen[resolved] == y)) if resolved else None)
    summary["useful_retrieval_rate"] = sum(bool(c) and r["label"] == "SEARCH"
                                          for r, c in zip(rows, chosen)) / len(rows)
    summary["missed_opportunities"] = sum((not c) and r["label"] == "SEARCH"
                                          for r, c in zip(rows, chosen))
    summary["harmful_retrieval_rate"] = sum(bool(c) and r["base_correct"] and not r["rag_correct"]
                                            for r, c in zip(rows, chosen)) / len(rows)
    return summary


def train_policy(train, validation, stage, output, seed=592, min_class=5, penalty=.01):
    """Fit on training only, calibrate policies on validation, and atomically save joblib."""
    provenance = _validate(train, validation, stage)
    x, vx = ([r["features"] for r in rows] for rows in (train, validation))
    models, stats, predictions = {}, {}, {}
    thresholds = (.25, .5, .75, 1.0, 1.5, 2.0, 3.0)
    if stage == "a":
        scores = np.array([uncertainty(r) for r in vx])
        best, trace = _search_threshold(validation, scores, thresholds, penalty)
        models["rule"] = {"threshold": best["threshold"]}
        stats["rule"] = {"selection": best, "trace": trace,
                         **_evaluation_a(validation, scores, scores >= best["threshold"])}
        predictions["rule"] = scores.tolist()
        best, trace = _ask_threshold([not r["base_correct"] for r in validation], scores, thresholds)
        models["base_abstention"] = {"threshold": best["threshold"]}
        stats["base_abstention"] = {"selection": best, "trace": trace}
        resolved, valid = ([r for r in rows if r["label"] != "UNRESOLVED"] for rows in (train, validation))
        pipe, diagnostic = _fit_probabilities(
            [r["features"] for r in resolved], [r["features"] for r in valid],
            [int(r["label"] == "SEARCH") for r in resolved], [int(r["label"] == "SEARCH") for r in valid],
            PRE, seed, min_class)
        stats["logistic"] = diagnostic
        if pipe is not None:
            scores = pipe.predict_proba(_matrix(vx, PRE))[:, 1]
            best, trace = _search_threshold(validation, scores, np.linspace(0, 1.01, 22), penalty)
            models["logistic"] = {"threshold": best["threshold"], "schema": PRE, "pipeline": pipe}
            chosen = scores >= best["threshold"]
            stats["logistic"].update(selection=best, trace=trace,
                                     **_evaluation_a(validation, scores, chosen, scores))
            predictions["logistic"] = scores.tolist()
            rng = np.random.default_rng(seed)
            random = np.zeros(len(validation), dtype=bool)
            random[rng.choice(len(validation), int(chosen.sum()), replace=False)] = True
            stats["random_matched"] = _evaluation_a(validation, random.astype(float), random)
        utility = {}
        for label, predicate in {
            "helpful": lambda r: not r["base_correct"] and r["rag_correct"],
            "harmful": lambda r: r["base_correct"] and not r["rag_correct"],
        }.items():
            model, info = _fit_probabilities(x, vx, [int(predicate(r)) for r in train],
                                             [int(predicate(r)) for r in validation], PRE, seed, min_class)
            stats["utility_" + label] = info
            if model is not None:
                utility[label] = model
        if set(utility) == {"helpful", "harmful"}:
            vector = _matrix(vx, PRE)
            helpful, harmful = (utility[k].predict_proba(vector)[:, 1] for k in ("helpful", "harmful"))
            scores = helpful - harmful
            candidates = []
            for cost in PENALTIES:
                choose = scores > cost
                accuracy, rate = _accuracy(validation, choose)
                candidates.append({"penalty": cost, "accuracy": accuracy,
                                   "retrieval_rate": rate, "mean_tokens": _mean_tokens(validation, choose),
                                   "objective": accuracy - penalty * rate})
            best = max(candidates, key=lambda r: (r["objective"], -r["retrieval_rate"]))
            models["utility"] = {"threshold": best["penalty"], "schema": PRE, **utility}
            stats["utility"] = {"selection": best, "trace": candidates,
                                **_evaluation_a(validation, scores, scores > best["penalty"], helpful)}
            predictions["utility"] = scores.tolist()
    elif stage == "b":
        y, vy = ([int(not row["answerable"]) for row in rows] for rows in (train, validation))
        scores = np.array([uncertainty(r, "post_") for r in vx])
        best, trace = _ask_threshold(vy, scores, thresholds)
        models["rule"] = {"threshold": best["threshold"]}
        stats["rule"] = {"selection": best, "trace": trace,
                         **_classification(vy, None, scores >= best["threshold"])}
        predictions["rule"] = scores.tolist()
        selection = []
        for name, schema in B_SCHEMAS.items():
            pipe, diagnostic = _fit_probabilities(x, vx, y, vy, schema, seed, min_class)
            stats[name] = diagnostic
            if pipe is None:
                continue
            scores = pipe.predict_proba(_matrix(vx, schema))[:, 1]
            best, trace = _ask_threshold(vy, scores, np.linspace(0, 1.01, 22))
            models[name] = {"threshold": best["threshold"], "schema": schema, "pipeline": pipe}
            stats[name].update(selection=best, trace=trace,
                               **_classification(vy, scores, scores >= best["threshold"]))
            predictions[name] = scores.tolist()
            selection.append((best["macro_f1"], -len(schema), name))
        if selection:
            models["learned"] = models[max(selection)[2]]
            stats["learned"] = {"schema": max(selection)[2]}
    else:
        raise ValueError("Router stage must be a or b")
    artifact = {"version": VERSION, "stage": stage, "provenance": provenance,
                "seed": seed, "retrieval_penalty": penalty,
                "models": models, "train_hash": digest(train), "validation_hash": digest(validation)}
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Policy already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    from .io import exclusive_lock

    with exclusive_lock(output.with_suffix(".lock")):
        if output.exists():
            raise FileExistsError(f"Policy already exists: {output}")
        with tempfile.TemporaryDirectory(dir=output.parent) as directory:
            temporary = Path(directory) / output.name
            joblib.dump(artifact, temporary)
            # Sidecar is written first so consumers only see a complete published artifact.
            report = dict(stage=stage, class_counts=dict(Counter(
                r["label"] if stage == "a" else str(r["answerable"]) for r in train)),
                          validation_predictions=[
                              {"example_id": r["example_id"],
                               "label": r["label"] if stage == "a" else int(not r["answerable"]),
                               "scores": {name: values[i] for name, values in predictions.items()}}
                              for i, r in enumerate(validation)], metrics=stats, provenance=provenance)
            write_json(output.with_suffix(".validation.json"), report)
            os.replace(temporary, output)
    return stats


class Policy:
    """Load a trusted policy artifact and verify its schema and generation provenance."""

    def __init__(self, path, stage):
        self.identity = file_hash(path)
        self.artifact = joblib.load(path)
        self.stage = stage
        if self.artifact["version"] != VERSION or self.artifact["stage"] != stage:
            raise ValueError("Incompatible router policy schema")

    def check(self, model, generation, retrieval):
        expected = self.artifact["provenance"]
        if expected["model_identity_hash"] != model or expected["generation_config_hash"] != generation:
            raise ValueError("Router was fitted on a different solver or decoding configuration")
        if retrieval is not None and expected["retrieval_identity"] != retrieval:
            raise ValueError("Router was fitted on a different retrieval configuration")


def policy_decisions(policy, name, features):
    model = policy.artifact["models"].get(name)
    if model is None:
        raise ValueError(f"Router {policy.stage} policy {name!r} lacks sufficient training data")
    if name in {"rule", "base_abstention"}:
        score = uncertainty(features, "post_" if policy.stage == "b" else "")
    else:
        vector = _matrix([features], model["schema"])
        if name == "utility":
            score = float(model["helpful"].predict_proba(vector)[0, 1]
                          - model["harmful"].predict_proba(vector)[0, 1])
        else:
            score = float(model["pipeline"].predict_proba(vector)[0, 1])
    threshold = model["threshold"]
    return (score > threshold if name == "utility" else score >= threshold), score
