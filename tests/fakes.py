"""Offline stand-ins for the paid services. Each satisfies the same Protocol as the
real class, so tests pass them through the same parameters (spec §11)."""

from collections.abc import Callable

from relay.common.events import estimate_tokens
from relay.common.models import Handoff
from relay.local.distill.base import DistillRequest, DistillResult, Usage
from relay.local.jev import Question


class FakeJev:
    """Answers every question with a fixed probability, or with answer(state, question_id, question)."""

    def __init__(self, answer: Callable[[dict, str, Question], float] | float = 0.9):
        self._answer = answer if callable(answer) else (lambda state, qid, question: answer)
        self.requests: list[tuple[dict, dict[str, Question]]] = []
        self.tokens_used = 0
        self.requests_made = 0

    def ask(self, state: dict, questions: dict[str, Question]) -> dict[str, float]:
        self.requests.append((state, questions))
        self.requests_made += 1
        return {qid: self._answer(state, qid, q) for qid, q in questions.items()}


class FakeDistiller:
    """Returns the given handoffs in order, repeating the last; or handoffs(request) when callable."""

    def __init__(
        self,
        handoffs: list[Handoff] | Callable[[DistillRequest], Handoff],
        max_input_tokens: int = 100_000,
        name: str = "fake:model",
    ):
        self._handoffs = handoffs
        self.max_input_tokens = max_input_tokens
        self.name = name
        self.requests: list[DistillRequest] = []

    def distill(self, request: DistillRequest) -> DistillResult:
        self.requests.append(request)
        if callable(self._handoffs):
            handoff = self._handoffs(request)
        else:
            handoff = self._handoffs[min(len(self.requests), len(self._handoffs)) - 1]
        usage = Usage(model=self.name, input_tokens=estimate_tokens(request.system + request.user), output_tokens=50)
        return DistillResult(handoff=handoff, usage=usage)


def make_handoff(**overrides) -> Handoff:
    fields = dict(
        title="Add retry to uploader", goal="Survive network blips", status="in_progress",
        summary="Added retry with backoff.", decisions=[], dead_ends=[], findings=[], open_tasks=[],
        next_step=None, open_questions=[], constraints=[], files=[], commands=[], gotchas=[], references=[],
    )
    fields.update(overrides)
    return Handoff(**fields)


class FakeEmbedder:
    """Deterministic 8-number vectors: the same text always gives the same vector."""

    dimensions = 8

    def __init__(self):
        self.texts: list[str] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        import hashlib
        import math

        self.texts.extend(texts)
        vectors = []
        for text in texts:
            digest = hashlib.sha256(text.encode()).digest()
            raw = [b - 127.5 for b in digest[:8]]
            norm = math.sqrt(sum(x * x for x in raw)) or 1.0
            vectors.append([x / norm for x in raw])
        return vectors
