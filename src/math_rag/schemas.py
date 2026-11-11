"""Shared records and the solver interface used by the experiment pipeline.

ProblemRecord includes dataset provenance and gold answers for evaluation.
GenerationRecord contains solver output, actual token usage, and generation time.
"""
from dataclasses import asdict, dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class ProblemRecord:
    """A normalized question, evaluation gold, and immutable top-level provenance fields."""
    example_id: str
    source: str
    source_revision: str
    split: str
    question: str
    gold_answer: str
    question_hash: str
    subject: str | None = None
    difficulty: str | float | None = None
    metadata: dict = field(default_factory=dict)

    def as_dict(self):
        """Convert the record and nested dataclasses to a JSON-ready dictionary."""
        return asdict(self)


@dataclass
class GenerationRecord:
    """Raw solver text with input/output usage, elapsed milliseconds, and stop reason."""
    raw_text: str
    llm_input_tokens: int
    llm_output_tokens: int
    generation_ms: float
    finish_reason: str
    metadata: dict = field(default_factory=dict)


class MathSolver(Protocol):
    """Interface required of real and synthetic solver implementations."""
    identity: dict
    load_ms: float
    warmup_ms: float

    def generate(self, prompt: str, settings: dict) -> GenerationRecord:
        """Return one generated response and its usage for the supplied prompt/settings."""
        ...
    def count_tokens(self, text: str) -> int:
        """Count text tokens using the solver backend's tokenizer."""
        ...
    def close(self) -> None:
        """Release any server process or resources owned by the solver."""
        ...
