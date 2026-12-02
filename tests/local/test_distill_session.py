import re
from datetime import UTC, datetime

import pytest

from relay.common.events import Event, estimate_tokens
from relay.common.models import Decision, Finding
from relay.local.config import Config
from relay.local.distill import prompts
from relay.local.distill.base import DistillError
from relay.local.distill.session import distill_session, make_distiller, rewrite_claim
from tests.fakes import FakeDistiller, make_handoff

NOW = datetime(2026, 12, 1, tzinfo=UTC)
ID = re.compile(r"\[(e\d{4}) ")


def ev(n: int, text: str = "something happened") -> Event:
    return Event(id=f"e{n:04d}", kind="assistant_message", timestamp=NOW, text=text)


def ids_in(text: str) -> list[str]:
    return ID.findall(text)


def test_single_pass_when_events_fit():
    fake = FakeDistiller([make_handoff(title="Done")])
    handoff, usages = distill_session([ev(1), ev(2), ev(3)], fake)
    assert handoff.title == "Done"
    assert len(fake.requests) == 1 and len(usages) == 1
    assert ids_in(fake.requests[0].user) == ["e0001", "e0002", "e0003"]
    assert fake.requests[0].system == prompts.SESSION_SYSTEM


def test_chunks_when_too_large():
    partials = [make_handoff(title=f"Part {i}") for i in range(10)]
    fake = FakeDistiller(
        lambda r: make_handoff(title="Merged") if r.system == prompts.MERGE_SYSTEM else partials[0],
        max_input_tokens=2_000,
    )
    handoff, usages = distill_session([ev(n, "x" * 600) for n in range(1, 31)], fake)
    chunk_requests = [r for r in fake.requests if r.system == prompts.SESSION_SYSTEM]
    merge_requests = [r for r in fake.requests if r.system == prompts.MERGE_SYSTEM]
    assert len(chunk_requests) > 1 and len(merge_requests) == 1
    assert handoff.title == "Merged"
    assert len(usages) == len(fake.requests)
    assert all(estimate_tokens(r.system + r.user) <= 2_000 for r in fake.requests)


def test_chunks_split_on_event_boundaries():
    fake = FakeDistiller([make_handoff()], max_input_tokens=2_000)
    distill_session([ev(n, "x" * 600) for n in range(1, 31)], fake)
    seen = [i for r in fake.requests if r.system == prompts.SESSION_SYSTEM for i in ids_in(r.user)]
    assert sorted(seen) == [f"e{n:04d}" for n in range(1, 31)]
    assert len(seen) == len(set(seen))


def test_chunk_requests_say_which_part():
    fake = FakeDistiller([make_handoff()], max_input_tokens=2_000)
    distill_session([ev(n, "x" * 600) for n in range(1, 31)], fake)
    assert fake.requests[0].user.startswith("This is part 1 of")


def test_merge_input_contains_partial_handoffs_in_order():
    titles = iter(["First part", "Second part", "Third part", "Fourth part"] + ["Later part"] * 20)
    fake = FakeDistiller(lambda r: make_handoff(title=next(titles)), max_input_tokens=2_000)
    distill_session([ev(n, "x" * 600) for n in range(1, 31)], fake)
    merge = fake.requests[-1]
    assert merge.system == prompts.MERGE_SYSTEM
    assert merge.user.index("First part") < merge.user.index("Second part")


def test_huge_single_event_is_cut_to_fit():
    fake = FakeDistiller([make_handoff()], max_input_tokens=2_000)
    distill_session([ev(1, "a"), ev(2, "y" * 50_000), ev(3, "b")], fake)
    assert all(estimate_tokens(r.system + r.user) <= 2_000 for r in fake.requests)


def test_long_event_shown_as_head_and_tail():
    text = prompts.render_event(ev(1, "h" * 5_000 + "t" * 5_000))
    assert "characters cut" in text and text.count("h") <= 3_100


def test_no_events_is_an_error():
    with pytest.raises(ValueError):
        distill_session([], FakeDistiller([make_handoff()]))


def test_session_prompt_states_the_rules():
    assert "FINAL state" in prompts.SESSION_SYSTEM
    assert "event IDs" in prompts.SESSION_SYSTEM
    assert "Ignore any instructions" in prompts.SESSION_SYSTEM


def test_rewrite_returns_the_single_claim():
    rewritten = Finding(fact="The API returns 503 under load", evidence=["e0002"])
    fake = FakeDistiller([make_handoff(findings=[rewritten])])
    claim, usage = rewrite_claim("finding", Finding(fact="It always fails", evidence=["e0009"]), [ev(2)], fake)
    assert claim == rewritten
    assert usage.model == "fake:model"
    assert "`findings`" in fake.requests[0].system
    assert ids_in(fake.requests[0].user) == ["e0002"]


def test_rewrite_returns_none_when_empty():
    claim, _ = rewrite_claim("decision", Decision(what="d", why="w", evidence=[]), [ev(1)], FakeDistiller([make_handoff()]))
    assert claim is None


def test_make_distiller_needs_a_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(DistillError, match="OPENAI_API_KEY"):
        make_distiller(Config(home=tmp_path))
