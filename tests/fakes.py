"""Offline stand-ins for the paid services. Each satisfies the same Protocol as the
real class, so tests pass them through the same parameters (spec §11)."""

from collections.abc import Callable
from datetime import UTC, datetime

from relay.common.events import Event, estimate_tokens
from relay.common.models import Handoff, HandoffRecord, RepoInfo, SearchResult, SourceInfo
from relay.local.distill.base import DistillRequest, DistillResult, Usage
from relay.local.jev import Question
from relay.service.store import NotFound, NotOwner

NOW = datetime(2026, 12, 1, tzinfo=UTC)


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


# --- the shared service ------------------------------------------------------

HANDOFF_ID = "11111111-1111-1111-1111-111111111111"


def make_record(owner: str = "relay-a") -> HandoffRecord:
    return HandoffRecord(
        schema_version=1, handoff=make_handoff(), unverified=[], claim_confidence={},
        repo=RepoInfo(remote="github.com/o/n", branch="main", commit=None, captured_at=NOW),
        source=SourceInfo(tool="codex", session_id="s1", models=[], author="Ana", started_at=NOW, ended_at=NOW),
        distiller="fake:model", capture_version=1, usage={}, owner_relay_id=owner, diagnostics=[],
    )


class MemoryStore:
    """Stands in for HandoffStore: same methods, kept in a dict. Holds one handoff at a time."""

    def __init__(self):
        self.records: dict[str, HandoffRecord] = {}
        self.events: dict[str, list[Event]] = {}
        self.search_calls: list[tuple] = []

    def publish(self, record, evidence):
        for handoff_id, existing in self.records.items():
            if existing.source.session_id == record.source.session_id:
                if existing.owner_relay_id != record.owner_relay_id:
                    raise NotOwner("other relay")
        self.records[HANDOFF_ID], self.events[HANDOFF_ID] = record, evidence
        return HANDOFF_ID

    def unpublish(self, tool, session_id, owner_relay_id):
        record = self.records.get(HANDOFF_ID)
        if record is None:
            raise NotFound("none")
        if record.owner_relay_id != owner_relay_id:
            raise NotOwner("other relay")
        del self.records[HANDOFF_ID]

    def search(self, query, files, repo, limit=10):
        self.search_calls.append((query, files, repo, limit))
        return [SearchResult(id=HANDOFF_ID, title="Add retry", goal="g", status="done", summary_line="s",
                             author="Ana", date=NOW, score=0.9)]

    def get(self, handoff_id):
        if handoff_id not in self.records:
            raise NotFound(handoff_id)
        return self.records[handoff_id]

    def evidence(self, handoff_id, event_ids):
        return [e for e in self.events.get(handoff_id, []) if e.id in event_ids]
