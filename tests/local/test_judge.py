import json
from datetime import UTC, datetime

import pytest

from relay.common.events import Event, estimate_tokens
from relay.common.models import Decision
from relay.local.jev import MAX_REQUEST_TOKENS, JevError
from relay.local.judge import KEEP_AT, Judge, MaskedCandidate
from tests.fakes import FakeJev

NOW = datetime(2026, 12, 1, tzinfo=UTC)


def event(n: int, text: str, kind: str = "assistant_message") -> Event:
    return Event(id=f"e{n:04d}", kind=kind, timestamp=NOW, text=text)


def event_text(state: dict, qid: str) -> str:
    return state["events"][qid.split(":")[0]]["text"]


def request_tokens(state: dict, questions: dict) -> int:
    return estimate_tokens(json.dumps(state)) + sum(estimate_tokens(q.model_dump_json()) for q in questions.values())


def test_trim_keeps_events_above_threshold():
    fake = FakeJev(lambda state, qid, q: 0.9 if "DECIDE" in event_text(state, qid) else 0.05)
    events = [event(1, "hello"), event(2, "We DECIDE to use backoff"), event(3, "ls output"), event(4, "DECIDE again")]
    assert [e.id for e in Judge(fake).trim(events)] == ["e0002", "e0004"]


def test_trim_asks_six_questions_per_event():
    fake = FakeJev(0.0)
    Judge(fake).trim([event(1, "a"), event(2, "b")])
    questions = fake.requests[0][1]
    assert len(questions) == 12
    assert {qid.split(":")[1] for qid in questions} == {
        "decision", "abandoned", "finding", "change", "constraint", "open_question",
    }


def test_trim_keeps_at_threshold():
    fake = FakeJev(lambda state, qid, q: KEEP_AT if qid.endswith(":finding") else 0.0)
    assert len(Judge(fake).trim([event(1, "x")])) == 1


def test_trim_preserves_order_and_full_text():
    long_text = "y" * 50_000
    kept = Judge(FakeJev(0.9)).trim([event(1, "first"), event(2, long_text, "tool_result")])
    assert [e.id for e in kept] == ["e0001", "e0002"]
    assert kept[1].text == long_text


def test_trim_truncates_long_tool_output():
    fake = FakeJev(0.0)
    Judge(fake).trim([event(1, "y" * 50_000, "tool_result")])
    sent = fake.requests[0][0]["events"]["e0001"]["text"]
    assert len(sent) <= 4_100
    assert "characters cut" in sent


def test_trim_splits_requests_under_limit():
    fake = FakeJev(0.0)
    Judge(fake).trim([event(n, "z" * 1_500) for n in range(1, 401)])
    assert len(fake.requests) > 1
    assert all(request_tokens(s, q) < MAX_REQUEST_TOKENS for s, q in fake.requests)
    asked = {qid.split(":")[0] for _, q in fake.requests for qid in q}
    assert len(asked) == 400


@pytest.mark.parametrize("size", [50, 700, 1_500, 3_000, 9_000])
def test_trim_requests_fit_for_any_event_size(size: int):
    fake = FakeJev(0.0)
    Judge(fake).trim([event(n, "z" * size) for n in range(1, 251)])
    assert all(request_tokens(s, q) < MAX_REQUEST_TOKENS for s, q in fake.requests)


def test_trim_with_no_events():
    fake = FakeJev(0.9)
    assert Judge(fake).trim([]) == []
    assert fake.requests == []


def test_secret_question_uses_masked_candidate():
    fake = FakeJev(lambda state, qid, q: 0.1 if qid == "c0" else 0.8)
    candidates = [
        MaskedCandidate(description='[36-char high-entropy string starting "550"]', context="session id [36-char ...]"),
        MaskedCandidate(description='[40-char high-entropy string starting "aK9"]', context="export KEY=[40-char ...]"),
    ]
    assert Judge(fake).secret_probabilities(candidates) == [0.1, 0.8]
    questions = fake.requests[0][1]
    assert set(questions) == {"c0", "c1"}
    assert candidates[0].description in questions["c0"].text
    assert candidates[0].context in questions["c0"].text


def test_support_sends_claim_and_cited_events():
    fake = FakeJev(0.85)
    result = Judge(fake).support("Retries use exponential backoff", [event(3, "switched to backoff")])
    assert result == 0.85
    state = fake.requests[0][0]
    assert state["claim"] == "Retries use exponential backoff"
    assert state["cited_events"][0]["id"] == "e0003"


def test_replaced_takes_highest_answer_across_requests():
    def answer(state, qid, q):
        return 0.9 if any("REVERT" in e["text"] for e in state["later_events"]) else 0.1
    later = [event(n, "w" * 3_000) for n in range(1, 60)] + [event(60, "REVERT the backoff decision")]
    fake = FakeJev(answer)
    decision = Decision(what="Use backoff", why="Load", evidence=["e0001"])
    assert Judge(fake).replaced(decision, later) == 0.9
    assert len(fake.requests) > 1


def test_replaced_with_no_later_events():
    fake = FakeJev(0.9)
    assert Judge(fake).replaced(Decision(what="d", why="w", evidence=[]), []) == 0.0
    assert fake.requests == []


def test_jev_error_propagates():
    def fail(state, qid, q):
        raise JevError("down")
    judge = Judge(FakeJev(fail))
    decision = Decision(what="d", why="w", evidence=[])
    with pytest.raises(JevError):
        judge.trim([event(1, "x")])
    with pytest.raises(JevError):
        judge.secret_probabilities([MaskedCandidate(description="d", context="c")])
    with pytest.raises(JevError):
        judge.support("claim", [event(1, "x")])
    with pytest.raises(JevError):
        judge.replaced(decision, [event(2, "x")])
