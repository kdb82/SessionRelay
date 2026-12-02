from datetime import UTC, datetime

from relay.common.events import Event
from relay.common.models import CommandRun, DeadEnd, Decision, FileTouched, Finding, OpenTask
from relay.local.judge import REPLACED_AT, SUPPORT_MIN, Judge
from relay.local.verify import verify
from tests.fakes import FakeDistiller, FakeJev, make_handoff

NOW = datetime(2026, 12, 1, tzinfo=UTC)
KEPT = [Event(id=f"e{n:04d}", kind="assistant_message", timestamp=NOW, text=f"step {n}") for n in range(1, 9)]


def jev(support: float = 0.9, replaced: float = 0.1, calls: list | None = None) -> Judge:
    def answer(state, qid, question):
        if calls is not None:
            calls.append((qid, state))
        return replaced if qid == "replaced" else support
    return Judge(FakeJev(answer))


def test_supported_claims_pass_with_confidence():
    handoff = make_handoff(
        decisions=[Decision(what="Use backoff", why="Load", evidence=["e0002"])],
        findings=[Finding(fact="503 under load", evidence=["e0001"])],
    )
    result = verify(handoff, KEPT, jev(), FakeDistiller([]))
    assert result.handoff == handoff
    assert result.claim_confidence == {"decision:0": 0.9, "finding:0": 0.9}
    assert result.unverified == [] and result.retry_usage == []


def test_partly_invalid_citation_is_rewritten_once_and_passes():
    bad = Finding(fact="It fails under load", evidence=["e0002", "e9999"])
    fixed = Finding(fact="The API returns 503 under load", evidence=["e0002"])
    distiller = FakeDistiller([make_handoff(findings=[fixed])])
    result = verify(make_handoff(findings=[bad]), KEPT, jev(), distiller)
    assert result.handoff.findings == [fixed]
    assert len(distiller.requests) == 1
    assert "[e0002 " in distiller.requests[0].user and "e9999" not in distiller.requests[0].user.split("Its cited events")[1]
    assert len(result.retry_usage) == 1


def test_no_valid_citation_goes_straight_to_unverified():
    distiller = FakeDistiller([])
    result = verify(make_handoff(findings=[Finding(fact="f", evidence=["e9999"])]), KEPT, jev(), distiller)
    assert result.handoff.findings == []
    assert [(u.kind, u.reason, u.support) for u in result.unverified] == [("finding", "citation", None)]
    assert distiller.requests == []


def test_empty_evidence_fails_citation():
    result = verify(make_handoff(findings=[Finding(fact="f", evidence=[])]), KEPT, jev(), FakeDistiller([]))
    assert [u.reason for u in result.unverified] == ["citation"]


def test_unsupported_claim_goes_to_unverified_after_one_retry():
    claim = DeadEnd(approach="Fixed delay", why_dropped="Slow", evidence=["e0003"])
    distiller = FakeDistiller([make_handoff(dead_ends=[claim])])
    result = verify(make_handoff(dead_ends=[claim]), KEPT, jev(support=0.2), distiller)
    assert result.handoff.dead_ends == []
    assert [(u.kind, u.reason, u.support) for u in result.unverified] == [("dead_end", "support", 0.2)]
    assert len(distiller.requests) == 1


def test_rewrite_to_nothing_goes_to_unverified():
    claim = Finding(fact="f", evidence=["e0001"])
    result = verify(make_handoff(findings=[claim]), KEPT, jev(support=0.2), FakeDistiller([make_handoff()]))
    assert result.unverified[0].claim == claim


def test_replaced_decision_is_removed_not_unverified():
    decision = Decision(what="Use a fixed delay", why="Simple", evidence=["e0002"])
    distiller = FakeDistiller([])
    result = verify(make_handoff(decisions=[decision]), KEPT, jev(replaced=0.8), distiller)
    assert result.handoff.decisions == [] and result.unverified == []
    assert len(result.diagnostics) == 1 and "Use a fixed delay" in result.diagnostics[0]
    assert distiller.requests == []


def test_currency_only_looks_at_later_events():
    calls: list = []
    verify(make_handoff(decisions=[Decision(what="d", why="w", evidence=["e0002", "e0005"])]), KEPT, jev(calls=calls),
           FakeDistiller([]))
    later = [state for qid, state in calls if qid == "replaced"][0]["later_events"]
    assert [e["id"] for e in later] == ["e0006", "e0007", "e0008"]


def test_confidence_keys_match_final_indexes():
    def answer(state, qid, question):
        if qid == "replaced":
            return 0.9 if state["decision"]["what"] == "First" else 0.0
        return 0.8
    decisions = [Decision(what="First", why="w", evidence=["e0001"]), Decision(what="Second", why="w", evidence=["e0004"])]
    result = verify(make_handoff(decisions=decisions), KEPT, Judge(FakeJev(answer)), FakeDistiller([]))
    assert [d.what for d in result.handoff.decisions] == ["Second"]
    assert result.claim_confidence == {"decision:0": 0.8}


def test_other_fields_untouched():
    handoff = make_handoff(
        open_tasks=[OpenTask(task="Add jitter", blocked_by=None)],
        files=[FileTouched(path="src/uploader.py", change="edited", role="retry logic")],
        commands=[CommandRun(command="pytest -q", purpose="tests", outcome="1 failed")],
        findings=[Finding(fact="f", evidence=["e0009"])],
    )
    result = verify(handoff, KEPT, jev(), FakeDistiller([]))
    assert (result.handoff.open_tasks, result.handoff.files, result.handoff.commands) == (
        handoff.open_tasks, handoff.files, handoff.commands,
    )


def test_support_exactly_at_threshold_passes():
    claim = Finding(fact="503 under load", evidence=["e0001"])
    result = verify(make_handoff(findings=[claim]), KEPT, jev(support=SUPPORT_MIN), FakeDistiller([]))
    assert result.handoff.findings == [claim] and result.unverified == []


def test_replaced_exactly_at_threshold_is_removed():
    decision = Decision(what="Use a fixed delay", why="Simple", evidence=["e0002"])
    result = verify(make_handoff(decisions=[decision]), KEPT, jev(replaced=REPLACED_AT), FakeDistiller([]))
    assert result.handoff.decisions == []


def test_support_is_asked_about_the_claim_with_cited_events_in_session_order():
    kept = [Event(id=i, kind="assistant_message", timestamp=NOW, text=f"step {i}") for i in ("e9999", "e10000")]
    calls: list = []
    claim = DeadEnd(approach="Fixed delay", why_dropped="Too slow", evidence=["e10000", "e9999"])
    verify(make_handoff(dead_ends=[claim]), kept, jev(calls=calls), FakeDistiller([]))
    state = [state for qid, state in calls if qid == "supported"][0]
    assert "Fixed delay" in state["claim"] and "Too slow" in state["claim"]
    assert [e["id"] for e in state["cited_events"]] == ["e9999", "e10000"]
