import json

import httpx
import pytest

from relay.local.jev import JevError, Question, TypeSafeJev
from tests.fakes import FakeJev

QUESTIONS = {
    "decision": Question(text="Does `event` state a decision?"),
    "finding": Question(text="Does `event` state a finding?", true_when="A fact was learned", false_when="Only chatter"),
}


def jev_with(handler) -> TypeSafeJev:
    return TypeSafeJev("test-key", "jev-1.14.0", http=httpx.Client(transport=httpx.MockTransport(handler)))


def ok_handler(sent: list):
    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append((request, body))
        answers = {qid: {"type": "noul", "noul": 0.25 if qid == "decision" else 0.75} for qid in body["questions"]}
        return httpx.Response(200, json={"model": "jev-1.14.0", "answers": answers,
                                          "usage": {"input_tokens": 100, "output_tokens": 4}})
    return handle


def test_returns_probability_per_question():
    jev = jev_with(ok_handler([]))
    assert jev.ask({"event": "We chose backoff."}, QUESTIONS) == {"decision": 0.25, "finding": 0.75}


def test_request_shape():
    sent: list = []
    jev_with(ok_handler(sent)).ask({"event": "x"}, QUESTIONS)
    request, body = sent[0]
    assert request.method == "POST" and request.url.path == "/v1/systemone"
    assert request.headers["authorization"] == "Bearer test-key"
    assert body["model"] == "jev-1.14.0"
    assert body["state"] == {"event": "x"}
    assert body["questions"]["decision"] == {"type": "noul", "instructions": "Does `event` state a decision?"}
    assert body["questions"]["finding"]["criteria"] == {"true": "A fact was learned", "false": "Only chatter"}


def test_counters_increase():
    jev = jev_with(ok_handler([]))
    jev.ask({"event": "x"}, QUESTIONS)
    jev.ask({"event": "y"}, QUESTIONS)
    assert (jev.requests_made, jev.tokens_used) == (2, 208)


def test_over_request_limit_raises_without_calling():
    sent: list = []
    with pytest.raises(JevError):
        jev_with(ok_handler(sent)).ask({"event": "x" * 210_000}, QUESTIONS)
    assert sent == []


def test_http_error_becomes_jev_error():
    jev = jev_with(lambda request: httpx.Response(422, json={"detail": [{"msg": "Field required"}]}))
    with pytest.raises(JevError, match="422"):
        jev.ask({"event": "x"}, QUESTIONS)


def test_network_failure_becomes_jev_error():
    def fail(request):
        raise httpx.ConnectError("refused")
    with pytest.raises(JevError):
        jev_with(fail).ask({"event": "x"}, QUESTIONS)


def test_missing_answer_becomes_jev_error():
    jev = jev_with(lambda request: httpx.Response(200, json={"answers": {"decision": {"noul": 0.5}}}))
    with pytest.raises(JevError):
        jev.ask({"event": "x"}, QUESTIONS)


def test_fake_jev_records_requests():
    fake = FakeJev(lambda state, qid, question: 0.1 if qid == "decision" else 0.6)
    assert fake.ask({"event": "x"}, QUESTIONS) == {"decision": 0.1, "finding": 0.6}
    assert fake.requests == [({"event": "x"}, QUESTIONS)]
    assert fake.requests_made == 1
