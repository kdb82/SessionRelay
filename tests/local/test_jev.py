import json

import httpx
import pytest

from relay.common.events import estimate_tokens
from relay.local.jev import MAX_QUESTION_TOKENS, MAX_REQUEST_TOKENS, JevError, Question, TypeSafeJev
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


def question_of_tokens(size: int) -> Question:
    """A question whose JSON is exactly `size` tokens (estimate_tokens is len // 3)."""
    question = Question(text="q" * (3 * size - len(Question(text="").model_dump_json())))
    assert estimate_tokens(question.model_dump_json()) == size
    return question


def state_of_tokens(size: int) -> dict:
    state = {"s": "y" * (3 * size - len(json.dumps({"s": ""})))}
    assert estimate_tokens(json.dumps(state)) == size
    return state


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


def test_criteria_sent_when_only_one_side_is_given():
    sent: list = []
    jev_with(ok_handler(sent)).ask({"event": "x"}, {
        "decision": Question(text="t", true_when="yes case"),
        "finding": Question(text="t", false_when="no case"),
    })
    questions = sent[0][1]["questions"]
    assert questions["decision"]["criteria"] == {"true": "yes case", "false": ""}
    assert questions["finding"]["criteria"] == {"true": "", "false": "no case"}


def test_base_url_with_trailing_slash():
    sent: list = []
    http = httpx.Client(transport=httpx.MockTransport(ok_handler(sent)))
    TypeSafeJev("k", "m", base_url="https://jev.example.test/", http=http).ask({"event": "x"}, QUESTIONS)
    assert str(sent[0][0].url) == "https://jev.example.test/v1/systemone"


def test_own_client_uses_the_given_timeout():
    jev = TypeSafeJev("k", "m", timeout=7.0)
    try:
        assert jev._http.timeout == httpx.Timeout(7.0)
    finally:
        jev._http.close()


def test_counters_increase():
    jev = jev_with(ok_handler([]))
    jev.ask({"event": "x"}, QUESTIONS)
    jev.ask({"event": "y"}, QUESTIONS)
    assert (jev.requests_made, jev.tokens_used) == (2, 208)


def test_missing_usage_counts_as_zero_tokens():
    usages = [None, {}, {"input_tokens": 7}, {"output_tokens": 5}]

    def handle(request: httpx.Request) -> httpx.Response:
        body = {"answers": {qid: {"noul": 0.5} for qid in json.loads(request.content)["questions"]}}
        usage = usages.pop(0)
        if usage is not None:
            body["usage"] = usage
        return httpx.Response(200, json=body)

    jev = jev_with(handle)
    counts = []
    for _ in range(4):
        jev.ask({"event": "x"}, QUESTIONS)
        counts.append(jev.tokens_used)
    assert counts == [0, 0, 7, 12]


def test_over_request_limit_raises_without_calling():
    sent: list = []
    with pytest.raises(JevError):
        jev_with(ok_handler(sent)).ask({"event": "x" * 210_000}, QUESTIONS)
    assert sent == []


def test_requests_exactly_at_both_limits_are_sent():
    sent: list = []
    half = MAX_REQUEST_TOKENS // 2
    assert half == MAX_QUESTION_TOKENS
    answers = jev_with(ok_handler(sent)).ask({}, {"decision": question_of_tokens(half), "finding": question_of_tokens(half)})
    assert answers == {"decision": 0.25, "finding": 0.75}
    assert len(sent) == 1


def test_questions_over_the_request_limit_raise_without_calling():
    # Each question fits the per-question limit; together they are one token over the request limit.
    sent: list = []
    sizes = [MAX_QUESTION_TOKENS, MAX_REQUEST_TOKENS + 1 - MAX_QUESTION_TOKENS - 20, 20]
    questions = {f"q{i}": question_of_tokens(size) for i, size in enumerate(sizes)}
    with pytest.raises(JevError) as raised:
        jev_with(ok_handler(sent)).ask({}, questions)
    assert str(raised.value) == "request over Jev's per-request token limit"
    assert sent == []


def test_state_plus_question_over_the_question_limit_raises_without_calling():
    sent: list = []
    state = state_of_tokens(20_000)
    question = question_of_tokens(MAX_QUESTION_TOKENS - 20_000 + 1)
    with pytest.raises(JevError) as raised:
        jev_with(ok_handler(sent)).ask(state, {"decision": question})
    assert str(raised.value) == "request over Jev's per-question token limit"
    assert sent == []


def test_non_ascii_state_is_sized_unescaped():
    # About 30,000 tokens as UTF-8 text; escaped as é it would be six times that.
    sent: list = []
    jev_with(ok_handler(sent)).ask({"s": "é" * 90_000}, QUESTIONS)
    assert len(sent) == 1


def test_http_error_becomes_jev_error():
    jev = jev_with(lambda request: httpx.Response(422, json={"detail": [{"msg": "Field required"}]}))
    with pytest.raises(JevError, match="422"):
        jev.ask({"event": "x"}, QUESTIONS)


def test_network_failure_becomes_jev_error():
    def fail(request):
        raise httpx.ConnectError("refused")
    with pytest.raises(JevError, match="^request failed: ConnectError$"):
        jev_with(fail).ask({"event": "x"}, QUESTIONS)


def test_missing_answer_becomes_jev_error():
    jev = jev_with(lambda request: httpx.Response(200, json={"answers": {"decision": {"noul": 0.5}}}))
    with pytest.raises(JevError, match="^unexpected response: KeyError: 'finding'$"):
        jev.ask({"event": "x"}, QUESTIONS)


def test_fake_jev_records_requests():
    fake = FakeJev(lambda state, qid, question: 0.1 if qid == "decision" else 0.6)
    assert fake.ask({"event": "x"}, QUESTIONS) == {"decision": 0.1, "finding": 0.6}
    assert fake.requests == [({"event": "x"}, QUESTIONS)]
    assert fake.requests_made == 1


OK_REPLY = {"model": "jev-1.14.0", "answers": {"decision": {"type": "noul", "noul": 0.25},
                                               "finding": {"type": "noul", "noul": 0.75}},
            "usage": {"input_tokens": 100, "output_tokens": 4}}


def jev_replying(replies: list[httpx.Response], waits: list[float]) -> TypeSafeJev:
    """A Jev whose server gives `replies` in order, and whose waits are recorded instead of slept."""
    remaining = iter(replies)
    http = httpx.Client(transport=httpx.MockTransport(lambda request: next(remaining)))
    return TypeSafeJev("test-key", "jev-1.14.0", http=http, sleep=waits.append)


def test_rate_limited_or_overloaded_request_is_retried_after_a_growing_wait():
    waits: list[float] = []
    jev = jev_replying([httpx.Response(429), httpx.Response(529), httpx.Response(200, json=OK_REPLY)], waits)
    assert jev.ask({"event": "x"}, QUESTIONS) == {"decision": 0.25, "finding": 0.75}
    assert waits == [1.0, 2.0]
    assert (jev.requests_made, jev.tokens_used) == (1, 104)


def test_retry_waits_as_long_as_the_retry_after_header_says():
    waits: list[float] = []
    jev = jev_replying([httpx.Response(429, headers={"retry-after": "7"}), httpx.Response(200, json=OK_REPLY)], waits)
    jev.ask({"event": "x"}, QUESTIONS)
    assert waits == [7.0]


def test_retry_after_that_is_not_a_number_of_seconds_is_ignored():
    waits: list[float] = []
    replies = [httpx.Response(429, headers={"retry-after": "Mon, 07 Dec 2026 10:00:00 GMT"}),
               httpx.Response(200, json=OK_REPLY)]
    jev_replying(replies, waits).ask({"event": "x"}, QUESTIONS)
    assert waits == [1.0]


def test_gives_up_on_a_rate_limit_after_five_tries():
    waits: list[float] = []
    jev = jev_replying([httpx.Response(429, text="slow down")] * 6, waits)
    with pytest.raises(JevError, match="^HTTP 429: slow down$"):
        jev.ask({"event": "x"}, QUESTIONS)
    assert waits == [1.0, 2.0, 4.0, 8.0]
    assert jev.requests_made == 0


def test_other_failures_are_not_retried():
    waits: list[float] = []
    jev = jev_replying([httpx.Response(500, text="broken"), httpx.Response(200, json=OK_REPLY)], waits)
    with pytest.raises(JevError, match="^HTTP 500: broken$"):
        jev.ask({"event": "x"}, QUESTIONS)
    assert waits == []
