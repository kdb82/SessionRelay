from datetime import UTC, datetime

import pytest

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
    return Judge(FakeJev(answer or (lambda state, qid, q: 0.1 if qid.startswith("rep") or qid.startswith("out") else 0.9)))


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
    assert set(record.usage) == {"jev", "distiller", "retries", "stages"}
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
    fake = FakeJev(lambda state, qid, q: 0.1 if qid.startswith("rep") or qid.startswith("out") else 0.9)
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


# --- continuing from an earlier capture (plan D18 to D22) ----------------------------

from relay.common.models import DeadEnd  # noqa: E402
from relay.local.distill import prompts  # noqa: E402
from relay.local.pipeline import PIPELINE_VERSION, Previous  # noqa: E402

FIRST_TEXTS = ("saw 503s", "chose backoff")
MORE_TEXTS = ("herding seen", "added jitter")
ADDED = make_handoff(
    title="Retry with jitter", summary="Added retry, then jitter.",
    decisions=[Decision(what="Add jitter", why="Herding", evidence=["e0004"])],
)


def first_capture(*texts: str) -> Previous:
    result = run_pipeline(session(*(texts or FIRST_TEXTS)), judge(), FakeDistiller([GOOD]), relay_id="r", capture_version=1)
    assert result.failure is None and result.mode == "full"
    return Previous(record=result.record, evidence=result.evidence, state=result.state)


def continue_capture(previous: Previous, texts=FIRST_TEXTS + MORE_TEXTS, answer=None, handoffs=(ADDED,)):
    fake_jev = FakeJev(answer or (lambda state, qid, q: 0.1 if qid.startswith("rep") or qid.startswith("out") else 0.9))
    distiller = FakeDistiller(list(handoffs))
    result = run_pipeline(session(*texts), Judge(fake_jev), distiller, relay_id="r", capture_version=2, previous=previous)
    return result, fake_jev, distiller


def trimmed_ids(fake_jev: FakeJev) -> list[str]:
    return sorted({qid.split(":")[0] for _, questions in fake_jev.requests for qid in questions if ":" in qid})


def test_first_capture_returns_a_checkpoint():
    state = first_capture().state
    assert (state.pipeline_version, state.events_seen) == (PIPELINE_VERSION, 2)
    assert len(state.events_hash) == 64


def test_later_capture_judges_and_distills_only_the_new_events():
    result, fake_jev, distiller = continue_capture(first_capture())
    assert (result.failure, result.mode) == (None, "incremental")
    assert trimmed_ids(fake_jev) == ["e0003", "e0004"]
    [request] = distiller.requests
    assert request.system == prompts.INCREMENT_SYSTEM
    new_part = request.user.split("New events:")[1]
    assert "[e0003 " in new_part and "[e0004 " in new_part and "[e0001 " not in new_part


def test_later_capture_keeps_earlier_claims_and_adds_new_ones():
    result, _, _ = continue_capture(first_capture())
    handoff = result.record.handoff
    assert [d.what for d in handoff.decisions] == ["Use backoff", "Add jitter"]
    assert [f.fact for f in handoff.findings] == ["503 under load"]
    assert (handoff.title, handoff.summary) == ("Retry with jitter", "Added retry, then jitter.")
    assert [e.id for e in result.evidence] == ["e0001", "e0002", "e0003", "e0004"]
    assert result.record.capture_version == 2
    assert (result.state.events_seen, result.state.pipeline_version) == (4, PIPELINE_VERSION)
    assert result.record.usage["distiller"]["calls"] == 1


def test_earlier_decision_replaced_by_new_events_is_dropped_and_noted():
    dead_end = DeadEnd(approach="Fixed backoff", why_dropped="Herding", evidence=["e0003"])
    update = ADDED.model_copy(update={"dead_ends": [dead_end]})

    def answer(state, qid, q):
        if qid.startswith("rep"):
            return 0.9 if '"Use backoff"' in q.text else 0.1
        return 0.1 if qid.startswith("out") else 0.9

    result, _, _ = continue_capture(first_capture(), answer=answer, handoffs=(update,))
    assert [d.what for d in result.record.handoff.decisions] == ["Add jitter"]
    assert result.record.handoff.dead_ends == [dead_end]
    assert result.record.diagnostics == ["removed a decision a later event replaced: Use backoff"]
    assert [(u.claim.what, u.reason) for u in result.record.unverified] == [("Use backoff", "replaced")]


def test_no_new_events_spends_nothing_and_republishes_the_same_handoff():
    previous = first_capture()
    result, fake_jev, distiller = continue_capture(previous, texts=FIRST_TEXTS)
    assert (fake_jev.requests, distiller.requests) == ([], [])
    assert result.record.handoff == previous.record.handoff
    assert (result.record.capture_version, result.mode) == (2, "incremental")
    assert result.evidence == previous.evidence and result.state.events_seen == 2
    assert result.record.usage["distiller"]["calls"] == 0


def test_new_events_that_trim_drops_do_not_reach_the_distiller():
    previous = first_capture()
    result, fake_jev, distiller = continue_capture(
        previous, answer=lambda state, qid, q: 0.0 if ":" in qid else 0.1)
    assert distiller.requests == [] and trimmed_ids(fake_jev) == ["e0003", "e0004"]
    assert result.record.handoff == previous.record.handoff
    assert result.state.events_seen == 4  # the dropped events are not looked at again next time


@pytest.mark.parametrize("change", ["earlier event rewritten", "pipeline version", "transcript got shorter"])
def test_falls_back_to_a_full_capture_when_it_cannot_continue(change: str):
    previous = first_capture()
    texts = FIRST_TEXTS + MORE_TEXTS
    if change == "earlier event rewritten":
        texts = ("saw 504s",) + texts[1:]
    elif change == "pipeline version":
        previous = previous.model_copy(update={"state": previous.state.model_copy(update={"pipeline_version": 0})})
    else:
        texts = FIRST_TEXTS[:1]
    whole = make_handoff(decisions=[Decision(what="Whole session", why="w", evidence=["e0001"])])
    result, fake_jev, distiller = continue_capture(previous, texts=texts, handoffs=(whole,))
    assert (result.failure, result.mode) == (None, "full")
    assert distiller.requests[0].system == prompts.SESSION_SYSTEM
    assert "e0001" in trimmed_ids(fake_jev)
    assert [d.what for d in result.record.handoff.decisions] == ["Whole session"]


def test_secret_verdicts_carry_over_so_jev_is_not_asked_twice():
    token = "qX7v" + "Lp2Nw9Rt" * 4
    previous = first_capture(f"request id {token}", "chose backoff")
    result, fake_jev, _ = continue_capture(previous, texts=(f"request id {token}", "chose backoff") + MORE_TEXTS)
    secret_questions = [qid for _, questions in fake_jev.requests for qid in questions if qid.startswith("c")]
    assert secret_questions == [] and result.failure is None
    assert result.state.verdicts == previous.state.verdicts != {}


# --- fixes from the incremental-capture review -----------------------------------------

def test_incremental_capture_blocked_by_the_final_scan_starts_over(monkeypatch):
    """Evidence kept from the earlier capture holds something today's rules reject."""
    monkeypatch.setenv("HOME", "/Users/ana")
    previous = first_capture()
    stale = previous.evidence[0].model_copy(update={"text": "saw 503s in /Users/ana/logs"})
    previous = previous.model_copy(update={"evidence": [stale] + previous.evidence[1:]})
    whole = make_handoff(decisions=[Decision(what="Whole session", why="w", evidence=["e0001"])])
    result, fake_jev, distiller = continue_capture(previous, handoffs=(ADDED, whole))
    assert (result.failure, result.mode) == (None, "full")
    assert [r.system for r in distiller.requests] == [prompts.INCREMENT_SYSTEM, prompts.SESSION_SYSTEM]
    assert [d.what for d in result.record.handoff.decisions] == ["Whole session"]
    assert "/Users/ana" not in " ".join(e.text for e in result.evidence)


def test_full_capture_still_fails_when_the_final_scan_blocks_it():
    leaked = make_handoff(summary="Key " + KEY, decisions=[Decision(what="d", why="w", evidence=["e0001"])])
    result = run_pipeline(session("a", "b"), judge(), FakeDistiller([leaked]), relay_id="r", capture_version=1)
    assert result.record is None and result.failure.startswith("final scan blocked publish")


def test_starting_over_still_reuses_secret_verdicts():
    token = "qX7v" + "Lp2Nw9Rt" * 4
    previous = first_capture(f"request id {token}", "chose backoff")
    result, fake_jev, _ = continue_capture(previous, texts=(f"changed start, id {token}", "chose backoff") + MORE_TEXTS)
    assert result.mode == "full"
    assert [qid for _, questions in fake_jev.requests for qid in questions if qid.startswith("c")] == []


def test_verdicts_from_another_pipeline_version_are_not_reused():
    token = "qX7v" + "Lp2Nw9Rt" * 4
    previous = first_capture(f"request id {token}", "chose backoff")
    previous = previous.model_copy(update={"state": previous.state.model_copy(update={"pipeline_version": 0})})
    result, fake_jev, _ = continue_capture(previous, texts=(f"request id {token}", "chose backoff"))
    assert result.mode == "full"
    assert [qid for _, questions in fake_jev.requests for qid in questions if qid.startswith("c")] == ["c0"]


def test_usage_measures_each_stage():
    record = run_pipeline(session("a", "b"), judge(), FakeDistiller([GOOD]), relay_id="r", capture_version=1).record
    stages = record.usage["stages"]
    assert list(stages) == ["redact", "trim", "distill", "verify", "final_scan"]
    for measured in stages.values():
        assert set(measured) == {"seconds", "jev_requests", "jev_tokens"}
        assert isinstance(measured["seconds"], float) and measured["seconds"] >= 0
    assert sum(m["jev_requests"] for m in stages.values()) == record.usage["jev"]["requests"]
    assert stages["trim"]["jev_requests"] > 0 and stages["verify"]["jev_requests"] > 0
    assert (stages["distill"]["jev_requests"], stages["final_scan"]["jev_requests"]) == (0, 0)


def test_stage_seconds_come_from_the_clock(monkeypatch):
    ticks = iter(range(100))
    monkeypatch.setattr("relay.local.pipeline.time.perf_counter", lambda: float(next(ticks)))
    record = run_pipeline(session("a", "b"), judge(), FakeDistiller([GOOD]), relay_id="r", capture_version=1).record
    assert [m["seconds"] for m in record.usage["stages"].values()] == [1.0] * 5


def test_an_incremental_capture_with_nothing_new_still_reports_every_stage():
    first = run_pipeline(session("a", "b"), judge(), FakeDistiller([GOOD]), relay_id="r", capture_version=1)
    previous = Previous(record=first.record, evidence=first.evidence, state=first.state)
    again = run_pipeline(session("a", "b"), judge(), FakeDistiller([]), relay_id="r", capture_version=2,
                         previous=previous)
    assert again.mode == "incremental"
    assert list(again.record.usage["stages"]) == ["redact", "trim", "distill", "verify", "final_scan"]
    assert again.record.usage["stages"]["distill"] == {"seconds": 0.0, "jev_requests": 0, "jev_tokens": 0}


def test_full_capture_drops_a_finding_a_later_event_contradicts():
    stale = Finding(fact="Nothing is deployed yet", evidence=["e0001"])
    handoff = make_handoff(findings=[stale, Finding(fact="The service is live", evidence=["e0002"])])

    def answer(state, qid, q):
        if qid.startswith("out"):
            return 0.9 if "Nothing is deployed" in q.text else 0.1
        return 0.1 if qid.startswith("rep") else 0.9

    record = run_pipeline(session("nothing deployed", "deployed it"), judge(answer), FakeDistiller([handoff]),
                          relay_id="r", capture_version=1).record
    assert [f.fact for f in record.handoff.findings] == ["The service is live"]
    assert record.diagnostics == ["removed a finding a later event contradicted: Nothing is deployed yet"]
    assert [(u.claim.fact, u.reason) for u in record.unverified] == [("Nothing is deployed yet", "outdated")]


# --- unclear values the distiller composed are redacted, not a reason to fail ---------------

JOINED_PATH = "tests/fixtures/claude_code/" + "-".join(["11111111", "2222", "3333", "4444", "555555555555"]) + ".jsonl"


def test_unclear_value_the_distiller_composed_is_redacted_and_noted():
    from relay.common.models import FileTouched

    unclear = "qX7v" + "Lp2Nw9Rt" * 4
    files = [FileTouched(path=f"logs/runs/{unclear}.json", change="created", role="log")]
    result = run_pipeline(session("saw 503s", "chose backoff"), judge(), FakeDistiller([GOOD.model_copy(update={"files": files})]),
                          relay_id="r", capture_version=1)
    assert result.failure is None
    assert result.record.handoff.files[0].path == "logs/runs/[REDACTED:high_entropy].json"
    assert result.record.diagnostics == ["redacted an unclear value in record.handoff.files[0].path"]
    assert result.record.handoff.decisions == GOOD.decisions


def test_file_path_joined_from_harmless_names_is_published_as_written():
    from relay.common.models import FileTouched

    handoff = GOOD.model_copy(update={"files": [FileTouched(path=JOINED_PATH, change="created", role="fixture")]})
    result = run_pipeline(session("saw 503s", "chose backoff"), judge(), FakeDistiller([handoff]),
                          relay_id="r", capture_version=1)
    assert result.failure is None
    assert (result.record.handoff.files[0].path, result.record.diagnostics) == (JOINED_PATH, [])


def test_known_secret_format_still_blocks_even_beside_an_unclear_value():
    leaky = make_handoff(summary=f"Key {KEY} for {JOINED_PATH}")
    result = run_pipeline(session("a"), judge(), FakeDistiller([leaky]), relay_id="r", capture_version=1)
    assert result.record is None
    assert result.failure == "final scan blocked publish: record.handoff.summary: openai_key"


def test_value_jev_cleared_in_the_events_stays_in_the_handoff():
    token = "qX7v" + "Lp2Nw9Rt" * 4

    def answer(state, qid, q):  # clears the token (questions c0, c1, ...), replaces and contradicts nothing
        return 0.1 if qid.startswith(("c", "rep", "out")) else 0.9

    handoff = make_handoff(summary=f"The request ID was {token}.")
    result = run_pipeline(session(f"request {token} failed"), judge(answer), FakeDistiller([handoff]),
                          relay_id="r", capture_version=1)
    assert result.failure is None
    assert result.record.handoff.summary == f"The request ID was {token}."
    assert result.record.diagnostics == []
