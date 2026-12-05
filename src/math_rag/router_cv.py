"""Cross-validate question representations for routing between R0 and each strategy.

Uses saved answers only; the one model it runs is the frozen BGE encoder, on CPU.
For each strategy (R1–R6 and the adaptive vote) a question's label is 1 when R0
was wrong and the strategy was right, as in the router study. Questions come from
all three sets: validation, internal test and MATH-500. The vote's internal test
and MATH-500 answers come from its live runs; validation has no live run, so its
vote answers are a replay of the saved R1–R6 answers under the same policy, which
is how that policy was chosen. Questions that either side could not grade are left
out, as router training does. Results are reported overall and for each set.

Repeated stratified 5-fold cross-validation fits the router's logistic regression
on four folds and scores the fifth. Inside the four folds, an inner 3-fold split
chooses C and the use threshold for accuracy, the router's validation rule. All
representations see the same folds:

counts     the router's hand-made question counts
tfidf      word 1–2-gram and character 3–5-gram TF-IDF, as in the router
bge        BGE's single question vector, as in the router's embedding option
bge-words  the average of BGE's per-word (token) vectors

These questions stop being clean test data for any router fitted afterwards.
"""
import argparse
import os
from pathlib import Path

import numpy as np

from .config import PROJECT_ROOT, load_config
from .io import read_jsonl, write_json

STRATEGIES = ("R1", "R2", "R3", "R4", "R5", "R6", "vote")
DATASETS_USED = ("validation", "internal-test", "math500")
REPRESENTATIONS = ("counts", "tfidf", "bge", "bge-words")
FOLDS, INNER_FOLDS, SEED, BOOTSTRAP = 5, 3, 592, 2000


def _gradeable(runtime, evaluation):
    return not runtime.get("error_type") and not (
        evaluation["correct"] is None and runtime["parse_success"] and runtime["finish_reason"] == "stop")


def load_rows():
    """Return question texts, their dataset, and per-strategy R0-versus-strategy labels."""
    from .adaptive_vote import POLICY, ROOT as VOTE_ROOT
    from .io import read_json
    from .labels import transition_label
    from .research_data import load_attempts
    from .research_report import _score
    from .research_sweep import DATASETS, run_directory, system_for
    from .router_study import paired
    from .voting import sequential_questions

    questions, tables = {}, {strategy: {} for strategy in STRATEGIES}
    for dataset in DATASETS_USED:
        records = PROJECT_ROOT / DATASETS[dataset][0]
        for strategy in STRATEGIES[:-1]:
            for row in paired(records, run_directory(dataset, "R0"), run_directory(dataset, strategy)):
                questions.setdefault(row["example_id"], (row["question"], dataset))
                tables[strategy][row["example_id"]] = row
        _, base = load_attempts(run_directory(dataset, "R0"), "S0")
        if dataset == "validation":
            policy = read_json(POLICY)
            saved = {m: load_attempts(run_directory(dataset, m), system_for(m))[1] for m in policy["voters"]}
            votes = {row["example_id"]: {"correct": row["correct"], "gradeable": _gradeable(
                         *saved[row["chosen_method"]][row["example_id"]])}
                     for row in sequential_questions(saved, policy["voters"], policy["stop_at"])}
        else:
            votes = {row["example_id"]: dict(row, gradeable=row["correct"] is not None)
                     for row in read_jsonl(VOTE_ROOT / dataset / "votes.jsonl")}
        if votes.keys() != base.keys():
            raise ValueError(f"The vote and R0 cover different {dataset} questions")
        for key, attempt in base.items():
            vote = votes[key]
            tables["vote"][key] = {"gradeable": _gradeable(*attempt) and vote["gradeable"],
                                   **transition_label(_score(attempt), bool(vote["correct"]))}
    if any(table.keys() != questions.keys() for table in tables.values()):
        raise ValueError("Strategies cover different questions")
    return questions, tables


def encode(texts, representations):
    """Turn question texts into one input per representation."""
    from .question_features import feature_vector

    inputs = {}
    if "counts" in representations:
        inputs["counts"] = np.asarray([feature_vector(text) for text in texts], dtype=float)
    if "tfidf" in representations:
        inputs["tfidf"] = np.asarray(texts, dtype=object)
    if {"bge", "bge-words"} & set(representations):
        from .router import _embedding_encoder

        encoder = _embedding_encoder(load_config(PROJECT_ROOT / "configs/default.yaml"))
        if "bge" in representations:
            inputs["bge"] = encoder.encode(texts)
        if "bge-words" in representations:
            tokens = encoder.model.encode(texts, output_value="token_embeddings", convert_to_numpy=False,
                                          batch_size=encoder.batch_size, show_progress_bar=False)
            # Drop the [CLS] and [SEP] markers so only the question's own tokens are averaged.
            vectors = np.stack([t[1:-1].float().mean(0).cpu().numpy() for t in tokens])
            inputs["bge-words"] = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return inputs


def make_model(representation, c):
    """Build the router's pipeline (see router.train_router) for one representation and C."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline, make_union
    from sklearn.preprocessing import StandardScaler

    steps = []
    if representation == "counts":
        steps = [("imputer", SimpleImputer()), ("scaler", StandardScaler())]
    elif representation == "tfidf":
        steps = [("tfidf", make_union(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True),
        ))]
    classifier = LogisticRegression(C=c, class_weight="balanced", random_state=SEED, max_iter=5000)
    return Pipeline([*steps, ("classifier", classifier)])


def choose(probabilities, base, strategy):
    """Return (accuracy, use rate, threshold) with the best accuracy, then the lowest use rate."""
    thresholds = np.unique(np.concatenate([[0.0, 1.000001], probabilities]))
    use = probabilities[None, :] >= thresholds[:, None]
    accuracy = np.where(use, strategy, base).mean(1).round(12)
    rate = use.mean(1)
    best = np.lexsort((rate, -accuracy))[0]
    return accuracy[best], rate[best], thresholds[best]


def cross_validate(representation, x, y, base, strategy, strata, repeats, c_values):
    """Return out-of-fold probabilities and use decisions, one row per repeat."""
    from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

    count = len(y)
    probabilities, use, chosen = np.empty((repeats, count)), np.zeros((repeats, count), bool), []
    outer = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=repeats, random_state=SEED)
    for fold, (train, test) in enumerate(outer.split(np.zeros(count), strata)):
        inner = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=SEED + fold)
        best = None
        for c in c_values:
            held = np.empty(len(train))
            for fit, score in inner.split(np.zeros(len(train)), y[train]):
                model = make_model(representation, c).fit(x[train[fit]], y[train[fit]])
                held[score] = model.predict_proba(x[train[score]])[:, 1]
            accuracy, rate, threshold = choose(held, base[train], strategy[train])
            if best is None or (accuracy, -rate, -c) > best[0]:
                best = (accuracy, -rate, -c), c, threshold
        _, c, threshold = best
        model = make_model(representation, c).fit(x[train], y[train])
        repeat = fold // FOLDS
        probabilities[repeat, test] = model.predict_proba(x[test])[:, 1]
        use[repeat, test] = probabilities[repeat, test] >= threshold
        chosen.append({"C": c, "threshold": float(threshold)})
    return probabilities, use, chosen


def summarize(y, base, strategy, results, groups, reference="tfidf"):
    """Average over repeats, and bootstrap each representation's difference from TF-IDF."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(SEED)
    samples = [rng.integers(0, len(y), len(y)) for _ in range(BOOTSTRAP)]
    samples = [s for s in samples if 0 < y[s].sum() < len(s)]
    report = {}
    for name, (probabilities, use, chosen) in results.items():
        correct = np.where(use, strategy, base)
        mean_p = probabilities.mean(0)
        report[name] = {
            "accuracy": float(correct.mean()),
            "accuracy_by_repeat": correct.mean(1).tolist(),
            "accuracy_by_set": {name: float(correct[:, groups == name].mean()) for name in DATASETS_USED},
            "use_rate": float(use.mean()),
            "helped": float((use & (strategy > base)).sum(1).mean()),
            "hurt": float((use & (strategy < base)).sum(1).mean()),
            "auroc": float(np.mean([roc_auc_score(y, p) for p in probabilities])),
            "auroc_by_repeat": [float(roc_auc_score(y, p)) for p in probabilities],
            "chosen_C": {str(c): sum(row["C"] == c for row in chosen) for c in sorted({r["C"] for r in chosen})},
        }
        report[name]["_correct"], report[name]["_p"] = correct.mean(0), mean_p
    for name, row in report.items():
        if name != reference and reference in report:
            other = report[reference]
            gaps = [(roc_auc_score(y[s], row["_p"][s]) - roc_auc_score(y[s], other["_p"][s]),
                     row["_correct"][s].mean() - other["_correct"][s].mean()) for s in samples]
            auroc, accuracy = (np.percentile(values, [2.5, 97.5]).tolist() for values in zip(*gaps))
            row[f"vs_{reference}"] = {
                "auroc_difference": float(roc_auc_score(y, row["_p"]) - roc_auc_score(y, other["_p"])),
                "auroc_difference_ci95": auroc,
                "accuracy_difference": float(row["_correct"].mean() - other["_correct"].mean()),
                "accuracy_difference_ci95": accuracy}
    for row in report.values():
        row.pop("_correct"), row.pop("_p")
    return report


def table(summary, representations):
    pct = "{:.1%}".format
    lines = ["| Strategy | Search helped | Never (R0) | Always | Perfect | "
             + " | ".join(f"{r} acc / AUROC" for r in representations) + " |",
             "|---" * (5 + len(representations)) + "|"]
    for strategy, row in summary["strategies"].items():
        cells = [f"{row['representations'][r]['accuracy']:.1%} / {row['representations'][r]['auroc']:.2f}"
                 for r in representations]
        lines.append(f"| {strategy} | {row['positives']}/{row['questions']} | {pct(row['never'])} | "
                     f"{pct(row['always'])} | {pct(row['perfect'])} | " + " | ".join(cells) + " |")
    lines += ["", "Accuracy on each set (routers scored on their held-out folds)", "",
              "| Strategy | Set | Search helped | Never (R0) | Always | Perfect | " + " | ".join(representations) + " |",
              "|---" * (6 + len(representations)) + "|"]
    for strategy, row in summary["strategies"].items():
        for name, part in row["by_set"].items():
            cells = [pct(row["representations"][r]["accuracy_by_set"][name]) for r in representations]
            lines.append(f"| {strategy} | {name} | {part['positives']}/{part['questions']} | {pct(part['never'])} | "
                         f"{pct(part['always'])} | {pct(part['perfect'])} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    parser.add_argument("--representations", nargs="+", choices=REPRESENTATIONS, default=list(REPRESENTATIONS))
    args = parser.parse_args()
    from joblib import Parallel, delayed, parallel_config

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    c_values = tuple(load_config(PROJECT_ROOT / "configs/default.yaml")["router"]["C_candidates"])
    questions, tables = load_rows()
    keys = sorted(questions)
    inputs = encode([questions[k][0] for k in keys], args.representations)
    sets = np.array([questions[k][1] for k in keys])
    set_index = np.array([DATASETS_USED.index(name) for name in sets])

    jobs, data = [], {}
    for strategy in args.strategies:
        rows = [tables[strategy][k] for k in keys]
        keep = np.array([row["gradeable"] for row in rows])
        y, base, solved = (np.array([row[f] for row in rows], dtype=int)[keep]
                           for f in ("label_rag_helps", "base_correct", "rag_correct"))
        data[strategy] = keep, y, base, solved
        strata = y * len(DATASETS_USED) + set_index[keep]
        jobs += [(strategy, name, delayed(cross_validate)(name, inputs[name][keep], y, base, solved, strata,
                                                          args.repeats, c_values))
                 for name in args.representations]
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=workers, verbose=5)(job for _, _, job in jobs)

    summary = {"datasets": list(DATASETS_USED), "folds": FOLDS, "inner_folds": INNER_FOLDS,
               "repeats": args.repeats, "C_candidates": list(c_values), "seed": SEED, "strategies": {}}
    for strategy in args.strategies:
        keep, y, base, solved = data[strategy]
        found = {name: result for (s, name, _), result in zip(jobs, results) if s == strategy}
        summary["strategies"][strategy] = {
            "questions": int(keep.sum()), "left_out_ungradeable": int((~keep).sum()),
            "positives": int(y.sum()), "never": float(base.mean()), "always": float(solved.mean()),
            "perfect": float(np.maximum(base, solved).mean()),
            "by_set": {name: {"questions": int((sets[keep] == name).sum()),
                              "positives": int(y[sets[keep] == name].sum()),
                              "never": float(base[sets[keep] == name].mean()),
                              "always": float(solved[sets[keep] == name].mean()),
                              "perfect": float(np.maximum(base, solved)[sets[keep] == name].mean())}
                       for name in DATASETS_USED},
            "representations": summarize(y, base, solved, found, sets[keep])}
        np.savez_compressed(output / f"{strategy.lower()}-out-of-fold.npz",
                            example_ids=np.array(keys)[keep], label=y,
                            **{f"{name}_probability": found[name][0] for name in found},
                            **{f"{name}_use": found[name][1] for name in found})
    write_json(output / "summary.json", summary)
    (output / "summary.md").write_text(table(summary, args.representations))
    print(table(summary, args.representations))


if __name__ == "__main__":
    main()
