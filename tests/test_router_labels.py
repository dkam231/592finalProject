"""Check branch-transition labels, question-only features, and router persistence."""
import pytest

from math_rag.dedup import question_hash
from math_rag.labels import transition_label
from math_rag.question_features import FEATURE_NAMES, extract_features, feature_vector
from math_rag.router import Router, train_router


@pytest.mark.parametrize("base,rag,name,label", [
    (1, 1, "both_correct", 0), (0, 1, "rag_fixes", 1),
    (1, 0, "rag_harms", 0), (0, 0, "both_wrong", 0),
])
def test_all_transitions(base, rag, name, label):
    row = transition_label(base, rag)
    assert row["delta"] == rag - base
    assert row["transition"] == name
    assert row["label_rag_helps"] == label


def test_question_only_features():
    values = extract_features("How many prime divisors does 120 have?")
    forbidden = {"gold_answer", "base_correct", "rag_correct", "delta", "difficulty", "subject"}
    assert not forbidden & values.keys()
    assert len(feature_vector("unseen question")) == len(FEATURE_NAMES)
    with pytest.raises(TypeError):
        extract_features({"question": "x", "gold_answer": "2"})


def label_rows(split, count=20):
    rows = []
    for i in range(count):
        positive = i % 2
        question = f"{split} problem {i} " + ("prime integer divisors" if positive else "triangle angle")
        rows.append({"example_id": f"{split}:{i}", "question": question,
                     "question_hash": question_hash(question), "split": split,
                     "model_identity_hash": "fixture-model", "rag_index_hash": "fixture-index",
                     "generation_config_hash": "fixture-generation",
                     **transition_label(0 if positive else 1, 1)})
    return rows


def test_router_serialization_and_threshold(smoke_config, tmp_path):
    output = tmp_path / "router.joblib"
    artifact = train_router(label_rows("train"), label_rows("validation"), smoke_config, output)
    router = Router(output)
    vector = feature_vector("A prime integer problem")
    assert router.predict(vector) == artifact["pipeline"].predict_proba([vector])[0, 1]
    assert router.threshold == artifact["selection"]["threshold"]


def test_router_refuses_single_class(smoke_config, tmp_path):
    rows = [r for r in label_rows("train") if not r["label_rag_helps"]]
    with pytest.raises(ValueError, match="Insufficient"):
        train_router(rows, label_rows("validation"), smoke_config, tmp_path / "router.joblib")


@pytest.mark.parametrize("representation", ["tfidf", "embedding"])
def test_router_replays_question_representation(representation, smoke_config, tmp_path, monkeypatch):
    from math_rag import router as routing

    class Encoder:
        identity = {"revision": "test"}

        def encode(self, questions):
            return [[float("prime" in question), float("triangle" in question)] for question in questions]

    encoder = Encoder()
    monkeypatch.setattr(routing, "_embedding_encoder", lambda config: encoder)
    smoke_config["router"]["representation"] = representation
    output = tmp_path / "router.joblib"
    train_router(label_rows("train"), label_rows("validation"), smoke_config, output)
    policy = Router(output, smoke_config)
    probabilities = policy.probabilities(policy.transform(["new prime integer", "new triangle angle"]))
    assert probabilities[0] > probabilities[1]
    if representation == "embedding":
        encoder.identity = {"revision": "different"}
        with pytest.raises(RuntimeError, match="different embedding encoder"):
            Router(output, smoke_config)
