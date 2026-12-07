from datetime import UTC, datetime

from relay.common.events import CapturedSession, Event, estimate_tokens
from relay.common.models import Decision, Finding, RepoInfo, SourceInfo
from relay.local.distill.base import DistillError
from relay.local.jev import JevError
from relay.local.judge import Judge
from relay.local.pipeline import run_pipeline
from tests.fakes import FakeDistiller, FakeJev, make_handoff

NOW = datetime(2026, 12, 1, tzinfo=UTC)
KEY = "sk-proj-" + "a1B2c3D4" * 4


def session(*texts: str) -> CapturedSession:
    return CapturedSession(
        events=[Event(id=f"e{n:04d}", kind="assistant_message", timestamp=NOW, text=t) for n, t in enumerate(texts, 1)],
        repo=RepoInfo(remote="github.com/o/n", branch="main", commit=None, captured_at=NOW),
        source=SourceInfo(tool="codex", session_id="s1", models=["m"], author="Ana", started_at=NOW, ended_at=NOW),
        repo_root=None,
    )


def judge(answer=None) -> Judge:
    return Judge(FakeJev(answer or (lambda state, qid, q: 0.1 if qid == "replaced" else 0.9)))


GOOD = make_handoff(
    decisions=[Decision(what="Use backoff", why="Load", evidence=["e0002"])],
    findings=[Finding(fact="503 under load", evidence=["e0001"])],
)


def test_happy_path_builds_record():
    result = run_pipeline(session("saw 503s", "chose backoff"), judge(), FakeDistiller([GOOD]),
                          relay_id="relay-1", capture_version=3)
    assert result.failure is None
    record = result.record
    assert (record.schema_version, record.capture_version, record.owner_relay_id) == (1, 3, "relay-1")
    assert record.distiller == "fake:model"
    assert record.handoff == GOOD
    assert record.source.author == "Ana"
    assert [e.id for e in result.evidence] == ["e0001", "e0002"]


def test_usage_has_all_stages():
    record = run_pipeline(session("a", "b"), judge(), FakeDistiller([GOOD]), relay_id="r", capture_version=1).record
    assert set(record.usage) == {"jev", "distiller", "retries"}
    assert record.usage["jev"]["requests"] > 0
    assert record.usage["distiller"]["calls"] == 1
    assert record.usage["retries"]["calls"] == 0


def test_empty_session_fails():
    result = run_pipeline(session(), judge(), FakeDistiller([GOOD]), relay_id="r", capture_version=1)
    assert (result.record, result.failure) == (None, "nothing to hand off")


def test_nothing_kept_after_trim_fails():
    result = run_pipeline(session("ok", "ls"), judge(lambda s, qid, q: 0.0), FakeDistiller([GOOD]),
                          relay_id="r", capture_version=1)
    assert result.failure == "nothing to hand off"


def test_jev_failure_fails_capture():
    def fail(state, qid, q):
        raise JevError("HTTP 503")
    result = run_pipeline(session("a"), Judge(FakeJev(fail)), FakeDistiller([GOOD]), relay_id="r", capture_version=1)
    assert result.record is None and result.failure == "jev failed: HTTP 503"


def test_distiller_failure_fails_capture():
    def fail(request):
        raise DistillError("timeout")
    result = run_pipeline(session("a"), judge(), FakeDistiller(fail), relay_id="r", capture_version=1)
    assert result.record is None and result.failure == "distiller failed: timeout"


def test_failure_message_never_contains_a_secret():
    def fail(request):
        raise DistillError(f"bad input near {KEY}")
    result = run_pipeline(session("a"), judge(), FakeDistiller(fail), relay_id="r", capture_version=1)
    assert KEY not in result.failure and "[REDACTED:openai_key]" in result.failure


def test_distiller_echoing_a_new_token_blocks_publish():
    leaky = make_handoff(summary=f"Set the key to {KEY}")
    result = run_pipeline(session("a"), judge(), FakeDistiller([leaky]), relay_id="r", capture_version=1)
    assert result.record is None
    assert result.failure.startswith("final scan blocked publish")
    assert KEY not in result.failure


def test_usage_reports_totals_and_jev_deltas():
    fake = FakeJev(lambda state, qid, q: 0.1 if qid == "replaced" else 0.9)
    fake.requests_made, fake.tokens_used = 5, 100  # earlier captures with the same Jev
    distiller = FakeDistiller([GOOD])
    record = run_pipeline(session("a", "b"), Judge(fake), distiller, relay_id="r", capture_version=1).record
    assert record.usage["jev"] == {"requests": fake.requests_made - 5, "tokens": 0}
    assert record.usage["distiller"] == {
        "calls": 1,
        "input_tokens": estimate_tokens(distiller.requests[0].system + distiller.requests[0].user),
        "output_tokens": 50,
    }


def test_claim_is_rewritten_inside_the_pipeline():
    bad = Finding(fact="It fails under load", evidence=["e0001", "e9999"])
    fixed = Finding(fact="503 under load", evidence=["e0001"])
    distiller = FakeDistiller([make_handoff(findings=[bad]), make_handoff(findings=[fixed])])
    record = run_pipeline(session("saw 503s"), judge(), distiller, relay_id="r", capture_version=1).record
    assert record.handoff.findings == [fixed]
    assert record.usage["retries"]["calls"] == 1


def test_failure_message_redacts_every_secret():
    token = "ghp_" + "Ab1Cd2Ef3G" * 4

    def fail(request):
        raise DistillError(f"bad {KEY} and {token} end")
    result = run_pipeline(session("a"), judge(), FakeDistiller(fail), relay_id="r", capture_version=1)
    assert result.failure == "distiller failed: bad [REDACTED:openai_key] and [REDACTED:github_token] end"


def test_failure_message_is_capped_at_1000_chars():
    def fail(request):
        raise DistillError("x" * 2_000)
    result = run_pipeline(session("a"), judge(), FakeDistiller(fail), relay_id="r", capture_version=1)
    assert len(result.failure) == 1_000


def test_final_scan_failure_lists_every_problem():
    leaky = make_handoff(title=f"Key {KEY}", summary=f"Set the key to {KEY}")
    result = run_pipeline(session("a"), judge(), FakeDistiller([leaky]), relay_id="r", capture_version=1)
    assert result.failure == (
        "final scan blocked publish: record.handoff.title: openai_key; record.handoff.summary: openai_key"
    )


def test_local_path_remote_has_its_home_folder_hidden(monkeypatch):
    monkeypatch.setenv("HOME", "/Users/ana")
    captured = session("saw 503s", "chose backoff")
    captured = captured.model_copy(update={"repo": captured.repo.model_copy(update={"remote": "/Users/ana/repos/app"})})
    result = run_pipeline(captured, judge(), FakeDistiller([GOOD]), relay_id="r", capture_version=1)
    assert result.failure is None
    assert result.record.repo.remote == "~/repos/app"


def test_author_that_trips_the_rules_is_redacted_not_a_blocked_publish():
    captured = session("saw 503s", "chose backoff")
    address = "ana" + "@" + "mail.example.org"
    captured = captured.model_copy(update={"source": captured.source.model_copy(update={"author": address})})
    result = run_pipeline(captured, judge(), FakeDistiller([GOOD]), relay_id="r", capture_version=1)
    assert result.failure is None
    assert result.record.source.author == "[REDACTED:email]"
