"""Fit and load the small question-only logistic retrieval router.

Training uses training labels; validation selects regularization and a threshold
for accuracy minus an optional retrieval penalty. Solver weights stay frozen,
and internal-test or MATH-500 answers are not used for router fitting.
"""
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .io import digest, read_jsonl, write_json
from .question_features import FEATURE_NAMES, FEATURE_VERSION, feature_vector


def train_router(train_rows, validation_rows, config, output):
    """Fit training-only logistic models and choose C/threshold on validation utility.

    Require compatible provenance and enough positive/negative examples. Save
    the fitted feature pipeline, decision threshold, and validation trace without
    refitting on evaluation questions or modifying the solver.
    """
    if not train_rows or not validation_rows:
        raise ValueError("Nonempty independent training and validation labels are required")
    if any(r["split"] != "train" for r in train_rows) or \
            any(r["split"] != "validation" for r in validation_rows):
        raise ValueError("Router training/tuning may only use train/validation respectively")
    if {r["question_hash"] for r in train_rows} & {r["question_hash"] for r in validation_rows}:
        raise ValueError("Training/validation overlap")
    rows = train_rows + validation_rows
    provenance = {}
    for key in ("model_identity_hash", "rag_index_hash", "generation_config_hash"):
        values = {r[key] for r in rows}
        if len(values) != 1:
            raise ValueError(f"Router labels mix incompatible {key}")
        provenance[key] = next(iter(values))
    y = np.array([r["label_rag_helps"] for r in train_rows], dtype=int)
    if int(y.sum()) < config["router"]["min_positive_train"] or \
            int((1 - y).sum()) < config["router"]["min_negative_train"]:
        raise ValueError("Insufficient positive/negative retrieval-benefit cases; router not fitted")
    if not any(r["label_rag_helps"] for r in validation_rows):
        raise ValueError("Validation has no retrieval-benefit positives; threshold tuning is premature")
    x = np.array([feature_vector(r["question"]) for r in train_rows], dtype=float)
    validation_x = np.array([feature_vector(r["question"]) for r in validation_rows], dtype=float)
    penalty = config["router"]["retrieval_cost_penalty"]
    if config["router"]["threshold_rule"] != "validation_accuracy_minus_retrieval_penalty":
        raise ValueError("Unsupported threshold objective")
    best, trace = None, []
    for c in config["router"]["C_candidates"]:
        pipeline = Pipeline([
            ("imputer", SimpleImputer()), ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=c, class_weight="balanced",
                                              random_state=config["seed"], max_iter=5000)),
        ])
        pipeline.fit(x, y)
        probabilities = pipeline.predict_proba(validation_x)[:, 1]
        thresholds = sorted({0.0, 1.000001, *map(float, probabilities)})
        for threshold in thresholds:
            choices = probabilities >= threshold
            correct = np.array([r["rag_correct"] if choose else r["base_correct"]
                                for r, choose in zip(validation_rows, choices)])
            rate, accuracy = float(choices.mean()), float(correct.mean())
            utility = accuracy - penalty * rate
            row = {"C": c, "threshold": threshold, "accuracy": accuracy,
                   "retrieval_rate": rate, "utility": utility}
            trace.append(row)
            rank = (utility, -rate, -c)
            if best is None or rank > best[0]:
                best = rank, pipeline, row
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError("Choose a new router artifact path; existing router preserved")
    artifact = {"pipeline": best[1], "threshold": best[2]["threshold"],
                "feature_version": FEATURE_VERSION, "feature_names": list(FEATURE_NAMES),
                "provenance": provenance, "selection": best[2],
                "train_hash": digest(train_rows), "validation_hash": digest(validation_rows)}
    joblib.dump(artifact, output)
    write_json(output.with_suffix(".validation.json"), {
        "objective": "accuracy - retrieval_cost_penalty * retrieval_rate",
        "retrieval_cost_penalty": penalty, "selection": best[2], "trace": trace,
        "train_count": len(train_rows), "validation_count": len(validation_rows),
        "train_positive_count": int(y.sum()), "provenance": provenance,
        "feature_names": list(FEATURE_NAMES), "feature_version": FEATURE_VERSION,
    })
    return artifact


class Router:
    """Load a trusted local fitted pipeline and expose its retrieval-benefit probability."""
    def __init__(self, path):
        # Load only trusted, locally produced joblib artifacts.
        """Load the artifact and check that its feature schema matches runtime extraction."""
        self.artifact = joblib.load(path)
        if self.artifact["feature_version"] != FEATURE_VERSION or \
                self.artifact["feature_names"] != list(FEATURE_NAMES):
            raise RuntimeError("Router feature schema differs from runtime")
        self.threshold = self.artifact["threshold"]

    def predict(self, vector):
        """Return the estimated probability that retrieval fixes the answer for one vector."""
        return float(self.artifact["pipeline"].predict_proba([vector])[0, 1])
