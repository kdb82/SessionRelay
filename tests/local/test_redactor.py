"""Every secret below is fake and built at run time, so no scanner flags this repo."""

from datetime import UTC, datetime

from relay.common.events import Event
from relay.common.models import Handoff, HandoffRecord, RepoInfo, SourceInfo
from relay.local.jev import JevError
from relay.local.judge import Judge
from relay.local.redaction import final_scan, redact
from tests.fakes import FakeJev

NOW = datetime(2026, 12, 1, tzinfo=UTC)
KEY = "sk-proj-" + "a1B2c3D4" * 4
UUID = "550e8400-e29b-41d4-a716-446655440000"
RANDOM = "qX7v" + "Lp2Nw9Rt" * 4
COMMIT = "3f" + "9a1c4e7b2d" * 3 + "5e8f0a1b"


def ev(n: int, text: str, kind: str = "assistant_message", **extra) -> Event:
    return Event(id=f"e{n:04d}", kind=kind, timestamp=NOW, text=text, **extra)


def judge(answer=0.9) -> Judge:
    return Judge(FakeJev(answer))


def all_requests(fake: FakeJev) -> str:
    return " ".join(str(state) + " ".join(q.text for q in questions.values()) for state, questions in fake.requests)


def record(summary: str = "Added retry.") -> HandoffRecord:
    return HandoffRecord(
        schema_version=1,
        handoff=Handoff(title="t", goal="g", status="done", summary=summary, decisions=[], dead_ends=[],
                        findings=[], open_tasks=[], next_step=None, open_questions=[], constraints=[],
                        files=[], commands=[], gotchas=[], references=[]),
        unverified=[], claim_confidence={},
        repo=RepoInfo(remote="github.com/o/n", branch="main", commit=COMMIT, captured_at=NOW),
        source=SourceInfo(tool="codex", session_id=UUID, models=[], author=None, started_at=NOW, ended_at=NOW),
        distiller="fake:model", capture_version=1, usage={}, owner_relay_id="r" * 32, diagnostics=[],
    )


def test_sensitive_file_result_is_dropped():
    events = [ev(1, "Read .env", "tool_call", call_id="c1", path=".env"),
              ev(2, "API_KEY=whatever", "tool_result", call_id="c1", path=".env")]
    assert redact(events, judge()).events[1].text == "[REDACTED:sensitive_file]"


def test_cat_env_result_is_dropped():
    events = [ev(1, "exec cat .env", "tool_call", call_id="c1"),
              ev(2, "DEBUG=1\nNAME=app", "tool_result", call_id="c1")]
    result = redact(events, judge()).events
    assert result[1].text == "[REDACTED:sensitive_file]"
    assert result[0].text == "exec cat .env"


def test_certain_hit_redacted_without_jev():
    fake = FakeJev(0.0)
    result = redact([ev(1, f"export OPENAI_API_KEY={KEY}")], Judge(fake))
    assert result.events[0].text == "export OPENAI_API_KEY=[REDACTED:openai_key]"
    assert fake.requests == []


def test_cleared_token_survives_and_is_on_clearance_list():
    result = redact([ev(1, f"session {UUID} started")], judge(0.05))
    assert result.events[0].text == f"session {UUID} started"
    assert UUID in result.clearance


def test_unsure_token_is_redacted():
    result = redact([ev(1, f"token {RANDOM} set")], judge(0.5))
    assert result.events[0].text == "token [REDACTED:high_entropy] set"
    assert result.clearance == frozenset()


def test_jev_never_sees_raw_candidate():
    fake = FakeJev(0.05)
    redact([ev(1, f"key {KEY} and token {RANDOM} and id {UUID}"), ev(2, f"again {RANDOM}")], Judge(fake))
    sent = all_requests(fake)
    assert fake.requests
    for raw in (KEY, RANDOM, UUID):
        assert raw not in sent


def test_each_unclear_token_asked_once():
    fake = FakeJev(0.05)
    redact([ev(1, f"id {UUID}"), ev(2, f"same id {UUID}")], Judge(fake))
    assert sum(len(q) for _, q in fake.requests) == 1


def test_jev_failure_redacts_everything_uncertain():
    def fail(state, qid, q):
        raise JevError("down")
    result = redact([ev(1, f"session {UUID}")], Judge(FakeJev(fail)))
    assert result.events[0].text == "session [REDACTED:high_entropy]"


def test_final_scan_passes_cleared_tokens_and_metadata():
    evidence = [ev(1, f"session {UUID} at commit {COMMIT}"), ev(2, f"cleared {RANDOM}")]
    assert final_scan(record(), evidence, frozenset({RANDOM})) == []


def test_final_scan_blocks_new_token():
    reasons = final_scan(record(summary=f"The key is {KEY}"), [], frozenset())
    assert reasons == ["record.handoff.summary: openai_key"]
    assert KEY not in " ".join(reasons)


def test_final_scan_blocks_uncleared_entropy_token():
    assert final_scan(record(summary=f"see {RANDOM}"), [], frozenset()) == ["record.handoff.summary: high_entropy"]


def test_final_scan_checks_evidence_events():
    reasons = final_scan(record(), [ev(7, f"leaked {KEY}")], frozenset())
    assert reasons == ["evidence.e0007.text: openai_key"]


def test_final_scan_accepts_redacted_output():
    events = redact([ev(1, f"postgres://u:{'pw' + 'Secret99'}@db/app key {KEY}")], judge(0.9)).events
    assert final_scan(record(), events, frozenset()) == []


def test_paths_are_redacted_like_text():
    result = redact([ev(1, "edited", "file_edit", path=f"/tmp/{RANDOM}/config.py")], judge(0.9))
    assert RANDOM not in result.events[0].path
    assert final_scan(record(), result.events, result.clearance) == []
