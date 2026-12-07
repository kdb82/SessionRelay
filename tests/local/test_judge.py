import json
import threading
from datetime import UTC, datetime

import pytest

from relay.common.events import Event, estimate_tokens
from relay.common.models import Decision
from relay.local import parallel
from relay.local.jev import MAX_QUESTION_TOKENS, MAX_REQUEST_TOKENS, JevError, Question
from relay.local.judge import _CLAIMS_BUDGET, _REQUEST_BUDGET, _STATE_BUDGET, KEEP_AT, Judge, MaskedCandidate
from tests.fakes import FakeJev

NOW = datetime(2026, 12, 1, tzinfo=UTC)

# judge.py is the one audited home for Jev wording, so these literals break on purpose
# when that wording changes.
SESSION_NOTE = (
    "Each entry is one step of a coding session between a person and an AI coding agent: "
    "a message, the agent's reasoning, a tool call, a tool's output, or a file edit."
)

TRIM_QUESTIONS_FOR_E0001 = {
    "e0001:decision": Question(
        text="Does `events.e0001` state a decision about how to do the work?",
        true_when="The person or agent chooses an approach, design, tool or value.",
        false_when="The step only reports, asks, or runs something without choosing.",
    ),
    "e0001:abandoned": Question(
        text="Does `events.e0001` show an approach being given up or rejected?",
        true_when="Something that was tried or proposed is dropped, reverted, or ruled out.",
        false_when="Nothing is dropped; the work continues as planned.",
    ),
    "e0001:finding": Question(
        text="Does `events.e0001` reveal a fact learned about the code, tools or problem?",
        true_when="It shows a cause, behavior, result or detail that was not known before.",
        false_when="It repeats known information or routine output with nothing new.",
    ),
    "e0001:change": Question(
        text="Does `events.e0001` make or describe a meaningful change to code or files?",
        true_when="Code, config or files are created, edited or deleted in a way that matters.",
        false_when="Nothing changes, or the change is trivial such as whitespace.",
    ),
    "e0001:constraint": Question(
        text="Does `events.e0001` state a requirement or limit the work must respect?",
        true_when="It names a rule, requirement, deadline, or something that must or must not be done.",
        false_when="It states no rule or limit.",
    ),
    "e0001:open_question": Question(
        text="Does `events.e0001` raise a question that the session has not answered?",
        true_when="It asks or leaves open something that still needs an answer or decision.",
        false_when="It asks nothing, or the question is answered in the same step.",
    ),
}


def secret_question(description: str, context: str) -> Question:
    return Question(
        text=f"In this text, is the value shown as {description} a secret credential?\n\nText: {context}",
        true_when="It is a secret that grants access, such as an API key, access token, password or private key.",
        false_when=(
            "It is an identifier that is safe to share, such as a session ID, git commit hash, "
            "UUID, request ID, or file checksum."
        ),
    )


def event(n: int, text: str, kind: str = "assistant_message") -> Event:
    return Event(id=f"e{n:04d}", kind=kind, timestamp=NOW, text=text)


def event_text(state: dict, qid: str) -> str:
    return state["events"][qid.split(":")[0]]["text"]


def request_tokens(state: dict, questions: dict) -> int:
    return estimate_tokens(json.dumps(state)) + sum(estimate_tokens(q.model_dump_json()) for q in questions.values())


def tokens(value: object) -> int:
    """The size judge.py budgets with: estimate_tokens of the JSON, non-ASCII kept as is."""
    return estimate_tokens(json.dumps(value, ensure_ascii=False))


def event_of_view_tokens(n: int, size: int) -> Event:
    """An event whose view ({"kind", "text"}) is exactly `size` tokens, short enough not to be cut."""
    text = "z" * (3 * size - len(json.dumps({"kind": "assistant_message", "text": ""})))
    assert len(text) <= 4_000 and tokens({"kind": "assistant_message", "text": text}) == size
    return event(n, text)


def trim_question_cost() -> int:
    """Tokens judge.py budgets per event for its six trim questions (the unformatted templates)."""
    return sum(tokens(q.model_copy(update={"text": q.text.replace("e0001", "{id}")}).model_dump())
               for q in TRIM_QUESTIONS_FOR_E0001.values())


def batch_sizes(requests: list, key: str) -> list[int]:
    return [len(state[key]) for state, _ in requests]


def candidate_of_tokens(size: int) -> MaskedCandidate:
    """A candidate whose secret question is exactly `size` tokens."""
    base = len(json.dumps(secret_question("[d]", "").model_dump(), ensure_ascii=False))
    candidate = MaskedCandidate(description="[d]", context="x" * (3 * size - base))
    assert tokens(secret_question(candidate.description, candidate.context).model_dump()) == size
    return candidate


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


def test_trim_cuts_only_text_longer_than_head_plus_tail():
    fake = FakeJev(0.0)
    at_limit = "a" * 4_000
    one_over = "h" * 2_000 + "m" + "t" * 2_000
    Judge(fake).trim([event(1, at_limit, "tool_result"), event(2, one_over, "tool_result")])
    sent = fake.requests[0][0]["events"]
    assert sent["e0001"]["text"] == at_limit
    assert sent["e0002"]["text"] == "h" * 2_000 + "\n[... 1 characters cut ...]\n" + "t" * 2_000


def test_trim_sends_exact_state_and_questions():
    fake = FakeJev(0.0)
    Judge(fake).trim([event(1, "hello")])
    assert fake.requests == [(
        {"about": SESSION_NOTE, "events": {"e0001": {"kind": "assistant_message", "text": "hello"}}},
        TRIM_QUESTIONS_FOR_E0001,
    )]


def test_trim_fills_request_budget_exactly_and_keeps_kept_events_from_every_request():
    # 80 events of (size + question cost) tokens fill the request budget exactly, with the
    # state well under its own budget; the 81st starts a new request.
    size = _REQUEST_BUDGET // 80 - trim_question_cost()
    assert 80 * (size + trim_question_cost()) == _REQUEST_BUDGET and 80 * size < _STATE_BUDGET
    events = [event_of_view_tokens(n, size) for n in range(1, 161)]
    fake = FakeJev(0.9)
    assert Judge(fake).trim(events) == events
    assert batch_sizes(fake.requests, "events") == [80, 80]


def test_trim_splits_when_a_large_event_overflows_the_request_budget():
    size = _REQUEST_BUDGET // 80 - trim_question_cost()
    events = [event_of_view_tokens(n, size) for n in range(1, 81)] + [event_of_view_tokens(81, 1_300)]
    fake = FakeJev(0.0)
    Judge(fake).trim(events)
    assert batch_sizes(fake.requests, "events") == [80, 1]


def test_trim_budgets_non_ascii_text_at_its_real_size():
    # Escaped as é these events would be 6x larger and overflow the state budget.
    events = [event(n, "é" * 2_000) for n in range(1, 11)]
    assert sum(tokens({"kind": e.kind, "text": e.text}) for e in events) < _STATE_BUDGET
    fake = FakeJev(0.0)
    Judge(fake).trim(events)
    assert len(fake.requests) == 1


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


def test_secret_sends_exact_state_and_question():
    fake = FakeJev(0.2)
    candidate = MaskedCandidate(description='[40-char high-entropy string starting "aK9"]', context="KEY=[...]")
    Judge(fake).secret_probabilities([candidate])
    assert fake.requests == [(
        {"about": "Text from a coding session in which possible secrets were masked."},
        {"c0": Question(
            text='In this text, is the value shown as [40-char high-entropy string starting "aK9"] '
                 "a secret credential?\n\nText: KEY=[...]",
            true_when="It is a secret that grants access, such as an API key, access token, password or private key.",
            false_when="It is an identifier that is safe to share, such as a session ID, git commit hash, "
                       "UUID, request ID, or file checksum.",
        )},
    )]


def test_secret_requests_fill_the_request_budget_exactly():
    quarter = _REQUEST_BUDGET // 4
    fake = FakeJev(0.5)
    assert Judge(fake).secret_probabilities([candidate_of_tokens(quarter) for _ in range(4)]) == [0.5] * 4
    assert [len(q) for _, q in fake.requests] == [4]

    fake = FakeJev(lambda state, qid, q: int(qid[1:]) / 10)
    assert Judge(fake).secret_probabilities([candidate_of_tokens(quarter) for _ in range(5)]) == [0, 0.1, 0.2, 0.3, 0.4]
    assert [list(q) for _, q in fake.requests] == [["c0", "c1", "c2", "c3"], ["c4"]]


def test_secret_requests_hold_at_most_200_candidates():
    fake = FakeJev(0.1)
    Judge(fake).secret_probabilities([MaskedCandidate(description="[d]", context="c") for _ in range(201)])
    assert [len(q) for _, q in fake.requests] == [200, 1]


def test_support_sends_exact_state_and_question():
    fake = FakeJev(0.85)
    Judge(fake).support("Retries use backoff", [event(3, "switched to backoff", "tool_call")])
    assert fake.requests == [(
        {
            "about": SESSION_NOTE,
            "claim": "Retries use backoff",
            "cited_events": [{"kind": "tool_call", "text": "switched to backoff", "id": "e0003"}],
        },
        {"supported": Question(
            text="Do the events in `cited_events` support `claim`?",
            true_when="The events show or state what the claim says.",
            false_when="The claim adds facts, reasons or outcomes the events do not show, or the events contradict it.",
        )},
    )]


def cited_events_of_tokens(size: int) -> list[Event]:
    """20 uncut events whose cited views ({"kind", "text", "id"}) total `size` tokens, using all 3 spare chars."""
    empty = [{"kind": "assistant_message", "text": "", "id": f"e{n:04d}"} for n in range(1, 21)]
    spare = 3 * size + 2 - len(json.dumps(empty, ensure_ascii=False))
    lengths = [spare // 20 + (1 if i < spare % 20 else 0) for i in range(20)]
    events = [event(n, "s" * length) for n, length in zip(range(1, 21), lengths, strict=True)]
    assert max(lengths) <= 4_000
    assert tokens([{"kind": e.kind, "text": e.text, "id": e.id} for e in events]) == size
    return events


def test_support_sends_cited_events_whole_at_the_state_budget():
    events = cited_events_of_tokens(_STATE_BUDGET)
    fake = FakeJev(0.9)
    Judge(fake).support("claim", events)
    assert [c["text"] for c in fake.requests[0][0]["cited_events"]] == [e.text for e in events]


def test_support_halves_cited_events_just_over_the_state_budget():
    events = cited_events_of_tokens(_STATE_BUDGET)
    events[0] = event(1, events[0].text + "s")
    fake = FakeJev(0.9)
    Judge(fake).support("claim", events)
    cited = fake.requests[0][0]["cited_events"]
    assert [c["text"] for c in cited] == [e.text[:2_000] for e in events]
    assert [c["id"] for c in cited] == [e.id for e in events]


def test_support_sends_claim_and_cited_events():
    fake = FakeJev(0.85)
    result = Judge(fake).support("Retries use exponential backoff", [event(3, "switched to backoff")])
    assert result == 0.85
    state = fake.requests[0][0]
    assert state["claim"] == "Retries use exponential backoff"
    assert state["cited_events"][0]["id"] == "e0003"


REPLACED_QUESTION = dict(
    true_when="A later event chooses a different approach, undoes the decision, or says it no longer holds.",
    false_when="Later events follow the decision, build on it, or are unrelated to it.",
)


def decision(what: str = "d", why: str = "w") -> Decision:
    return Decision(what=what, why=why, evidence=[])


def asked(requests: list) -> list[tuple[list[str], list[str]]]:
    """For each request: the question IDs, and the IDs of the later events they were asked about."""
    return [(sorted(questions), [e["id"] for e in state["later_events"]]) for state, questions in requests]


def test_replaced_sends_exact_state_and_question():
    fake = FakeJev(0.2)
    answers = Judge(fake).replaced([(decision("Use backoff", "Load spikes"), 0)], [event(2, "kept backoff")])
    assert answers == [0.2]
    assert fake.requests == [(
        # The decision is listed in the state and also written into its own question (plan D29).
        {
            "about": SESSION_NOTE,
            "decisions": {"d0": {"what": "Use backoff", "why": "Load spikes"}},
            "later_events": [{"kind": "assistant_message", "text": "kept backoff", "id": "e0002"}],
        },
        {"rep0": Question(
            text='Does any event in `later_events` replace or reverse the decision "Use backoff", made because '
                 '"Load spikes"?',
            **REPLACED_QUESTION,
        )},
    )]


def test_replaced_asks_about_decisions_with_the_same_later_events_in_one_request():
    fake = FakeJev(lambda state, qid, q: 0.8 if qid == "rep1" else 0.1)
    answers = Judge(fake).replaced([(decision("a"), 0), (decision("b"), 0), (decision("c"), 0)],
                                   [event(1, "x"), event(2, "y")])
    assert answers == [0.1, 0.8, 0.1]
    assert asked(fake.requests) == [(["rep0", "rep1", "rep2"], ["e0001", "e0002"])]
    state, questions = fake.requests[0]
    assert state["decisions"] == {f"d{i}": {"what": what, "why": "w"} for i, what in enumerate("abc")}
    assert [q.text for q in questions.values()] == [
        f'Does any event in `later_events` replace or reverse the decision "{what}", made because "w"?' for what in "abc"]


def test_replaced_shows_each_decision_only_the_events_after_its_start():
    fake = FakeJev(0.1)
    events = [event(n, "x") for n in range(1, 5)]
    Judge(fake).replaced([(decision("a"), 0), (decision("b"), 2), (decision("c"), 2), (decision("d"), 3)], events)
    assert asked(fake.requests) == [
        (["rep0"], ["e0001", "e0002", "e0003", "e0004"]),
        (["rep1", "rep2"], ["e0003", "e0004"]),  # the same start shares a request
        (["rep3"], ["e0004"]),
    ]
    assert [sorted(state["decisions"]) for state, _ in fake.requests] == [["d0"], ["d1", "d2"], ["d3"]]
    assert ['"c"' in q.text for q in fake.requests[1][1].values()] == [False, True]  # rep1 is b, rep2 is c


def test_requests_about_later_events_are_sent_side_by_side(monkeypatch):
    monkeypatch.setattr(parallel, "WORKERS", 3)
    together = threading.Barrier(3, timeout=5)  # breaks unless the three requests are in flight at once

    def answer(state, qid, q):
        together.wait()
        return {"rep0": 0.1, "rep1": 0.8, "rep2": 0.3}[qid]

    events = [event(n, "x") for n in range(1, 5)]
    asks = [(decision("a"), 0), (decision("b"), 2), (decision("c"), 3)]  # three starts, so three requests
    assert Judge(FakeJev(answer)).replaced(asks, events) == [0.1, 0.8, 0.3]


def test_replaced_decision_with_no_later_events_is_not_asked_about():
    fake = FakeJev(0.9)
    events = [event(1, "x"), event(2, "y")]
    assert Judge(fake).replaced([(decision("a"), 2), (decision("b"), 1), (decision("c"), 5)], events) == [0.0, 0.9, 0.0]
    assert asked(fake.requests) == [(["rep1"], ["e0002"])]


def test_replaced_with_nothing_to_ask_makes_no_request():
    fake = FakeJev(0.9)
    assert Judge(fake).replaced([], [event(1, "x")]) == []
    assert Judge(fake).replaced([(decision(), 0)], []) == [0.0]
    assert fake.requests == []


def test_replaced_windows_fill_their_budget_exactly_and_are_shared_by_every_decision():
    # 20 events of 1,000 tokens fill a 20,000-token window exactly; 40 make two full windows.
    size = (_STATE_BUDGET - _CLAIMS_BUDGET) // 20
    events = [event_of_view_tokens(n, size) for n in range(1, 41)]
    fake = FakeJev(0.1)
    Judge(fake).replaced([(decision("a"), 0), (decision("b"), 0)], events)
    assert batch_sizes(fake.requests, "later_events") == [20, 20]
    assert [sorted(questions) for _, questions in fake.requests] == [["rep0", "rep1"]] * 2


def test_replaced_windows_hold_at_most_200_events():
    fake = FakeJev(0.1)
    Judge(fake).replaced([(decision(), 0)], [event(n, "x") for n in range(1, 202)])
    assert batch_sizes(fake.requests, "later_events") == [200, 1]


def test_replaced_takes_the_highest_answer_across_windows():
    def answer(state, qid, q):
        return 0.9 if qid == "rep1" and any("REVERT" in e["text"] for e in state["later_events"]) else 0.1
    events = [event_of_view_tokens(n, 1_000) for n in range(1, 60)] + [event(60, "REVERT the backoff decision")]
    fake = FakeJev(answer)
    assert Judge(fake).replaced([(decision("a"), 0), (decision("b"), 0)], events) == [0.1, 0.9]
    assert len(fake.requests) == 3


def test_replaced_decision_starting_in_a_later_window_skips_the_earlier_ones():
    events = [event_of_view_tokens(n, 1_000) for n in range(1, 41)]  # two windows of 20
    fake = FakeJev(0.1)
    Judge(fake).replaced([(decision("a"), 0), (decision("b"), 25)], events)
    assert [(ids, len(later), later[0]) for ids, later in asked(fake.requests)] == [
        (["rep0"], 20, "e0001"),
        (["rep0"], 20, "e0021"),
        (["rep1"], 15, "e0026"),
    ]


def test_replaced_asks_about_at_most_40_decisions_per_request_within_the_claims_budget():
    fake = FakeJev(0.1)
    asks = [(decision(f"choice {n}"), 0) for n in range(41)]
    assert Judge(fake).replaced(asks, [event(1, "x")]) == [0.1] * 41
    assert [len(questions) for _, questions in fake.requests] == [40, 1]

    fake = FakeJev(0.1)
    long = [(decision("detail " * 400 + str(n)), 0) for n in range(6)]  # about 950 tokens each
    Judge(fake).replaced(long, [event_of_view_tokens(n, 1_000) for n in range(1, 21)])
    assert [len(questions) for _, questions in fake.requests] == [4, 2]
    assert all(tokens(state["decisions"]) <= _CLAIMS_BUDGET + 10 for state, _ in fake.requests)
    assert all(estimate_tokens(json.dumps(state)) <= MAX_QUESTION_TOKENS - 500 for state, _ in fake.requests)


def test_jev_error_propagates():
    def fail(state, qid, q):
        raise JevError("down")
    judge = Judge(FakeJev(fail))
    with pytest.raises(JevError):
        judge.trim([event(1, "x")])
    with pytest.raises(JevError):
        judge.secret_probabilities([MaskedCandidate(description="d", context="c")])
    with pytest.raises(JevError):
        judge.support("claim", [event(1, "x")])
    with pytest.raises(JevError):
        judge.replaced([(decision(), 0)], [event(2, "x")])


def test_same_point_sends_exact_state_and_question():
    fake = FakeJev(0.8)
    assert Judge(fake).same_point("Use backoff for retries.", "Retries back off exponentially.") == 0.8
    assert fake.requests == [(
        {"a": "Use backoff for retries.", "b": "Retries back off exponentially."},
        {"same": Question(
            text="Do `a` and `b` state the same decision, approach or fact?",
            true_when="Both describe the same choice, attempt or fact, even if one adds detail or reasons, "
                      "or uses different words.",
            false_when="They are about different choices, attempts or facts, or one contradicts the other.",
        )},
    )]


# --- outdated: did later events contradict earlier claims? (plan D20) -----------------

def test_outdated_sends_exact_state_and_one_question_per_claim():
    fake = FakeJev(lambda state, qid, q: 0.9 if qid == "out1" else 0.2)
    answers = Judge(fake).outdated([("Finding: 503s come from the load balancer", 0), ("Finding: the pool is too small", 0)],
                                   [event(7, "the load balancer was fine; the pool was the cause")])
    assert answers == [0.2, 0.9]
    assert fake.requests == [(
        {
            "about": SESSION_NOTE,
            "claims": {"c0": "Finding: 503s come from the load balancer", "c1": "Finding: the pool is too small"},
            "later_events": [{"kind": "assistant_message", "text": "the load balancer was fine; the pool was the cause",
                              "id": "e0007"}],
        },
        {f"out{i}": Question(
            text=f'Does any event in `later_events` change what the claim "{claim}" describes, so that it no longer '
                 "describes how things are?",
            true_when="The claim describes how something is (what exists, how it works, how it is set up, what "
                      "fails), and a later event makes that different.",
            false_when="Later events leave things as the claim describes. A claim that records something done or "
                       "measured at one point (a commit, a test run, a count) still holds when later commits, "
                       "runs or counts follow it.",
        ) for i, claim in enumerate(["Finding: 503s come from the load balancer", "Finding: the pool is too small"])},
    )]


def test_outdated_with_nothing_to_ask_makes_no_request():
    fake = FakeJev(0.9)
    assert Judge(fake).outdated([], [event(1, "x")]) == []
    assert Judge(fake).outdated([("Finding: f", 0)], []) == [0.0]
    assert fake.requests == []


def test_outdated_takes_the_highest_answer_across_windows_and_claim_batches():
    later = [event_of_view_tokens(n, 1_000) for n in range(1, 31)]               # 30,000 tokens: more than one window
    claims = [f"Finding: {'detail ' * 200}{n}" for n in range(60)]                # more than one batch of claims

    def answer(state, qid, q):
        return 0.8 if qid == "out41" and any(e["id"] == "e0030" for e in state["later_events"]) else 0.1

    fake = FakeJev(answer)
    answers = Judge(fake).outdated([(claim, 0) for claim in claims], later)
    assert answers[41] == 0.8 and sorted(set(answers)) == [0.1, 0.8] and len(answers) == 60
    assert len(fake.requests) > 2
    assert all(estimate_tokens(json.dumps(state)) <= MAX_QUESTION_TOKENS - 500 for state, _ in fake.requests)


def test_outdated_shows_each_claim_only_the_events_after_its_start():
    fake = FakeJev(0.9)
    events = [event(n, "x") for n in range(1, 5)]
    answers = Judge(fake).outdated([("Finding: a", 0), ("Finding: b", 2), ("Finding: c", 2), ("Finding: d", 4)], events)
    assert answers == [0.9, 0.9, 0.9, 0.0]  # nothing came after the last one, so it is not asked about
    assert asked(fake.requests) == [
        (["out0"], ["e0001", "e0002", "e0003", "e0004"]),
        (["out1", "out2"], ["e0003", "e0004"]),
    ]
    assert [state["claims"] for state, _ in fake.requests] == [
        {"c0": "Finding: a"}, {"c1": "Finding: b", "c2": "Finding: c"}]
    assert ['"Finding: c"' in q.text for q in fake.requests[1][1].values()] == [False, True]
