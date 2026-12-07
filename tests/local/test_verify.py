import re
import threading
import time
from datetime import UTC, datetime

from relay.common.events import Event
from relay.common.models import CommandRun, DeadEnd, Decision, FileTouched, Finding, OpenTask
from relay.local import parallel
from relay.local.judge import REPLACED_AT, SUPPORT_MIN, Judge
from relay.local.verify import verify
from tests.fakes import FakeDistiller, FakeJev, make_handoff

NOW = datetime(2026, 12, 1, tzinfo=UTC)
KEPT = [Event(id=f"e{n:04d}", kind="assistant_message", timestamp=NOW, text=f"step {n}") for n in range(1, 9)]


def subject(question) -> str:
    """The claim or decision a "did a later event change it" question is about, as its text gives it."""
    return re.search(r'the (?:claim|decision) "(.*?)"(?: describes|, made because)', question.text, re.S).group(1)


def jev(support: float = 0.9, replaced: float = 0.1, calls: list | None = None, outdated: float = 0.1) -> Judge:
    def answer(state, qid, question):
        if calls is not None:
            calls.append((qid, state, question))
        if qid.startswith("out"):
            return outdated
        return replaced if qid.startswith("rep") else support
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


def test_replaced_decision_leaves_the_handoff_and_is_kept_with_its_label():
    decision = Decision(what="Use a fixed delay", why="Simple", evidence=["e0002"])
    distiller = FakeDistiller([])
    result = verify(make_handoff(decisions=[decision]), KEPT, jev(replaced=0.8), distiller)
    assert result.handoff.decisions == [] and result.claim_confidence == {}
    # Kept apart with why it is not current and how well its evidence supported it (plan D33).
    assert [(u.kind, u.claim, u.reason, u.support) for u in result.unverified] == [("decision", decision, "replaced", 0.9)]
    assert len(result.diagnostics) == 1 and "Use a fixed delay" in result.diagnostics[0]
    assert distiller.requests == []


def test_currency_only_looks_at_later_events():
    calls: list = []
    verify(make_handoff(decisions=[Decision(what="d", why="w", evidence=["e0002", "e0005"])]), KEPT, jev(calls=calls),
           FakeDistiller([]))
    later = [state for qid, state, _ in calls if qid.startswith("rep")][0]["later_events"]
    assert [e["id"] for e in later] == ["e0006", "e0007", "e0008"]


def test_confidence_keys_match_final_indexes():
    def answer(state, qid, question):
        if qid.startswith("rep"):
            return 0.9 if subject(question) == "First" else 0.0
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
    state = [state for qid, state, _ in calls if qid == "supported"][0]
    assert "Fixed delay" in state["claim"] and "Too slow" in state["claim"]
    assert [e["id"] for e in state["cited_events"]] == ["e9999", "e10000"]


# --- incremental verification (plan D20) ----------------------------------------------

from relay.common.models import HandoffRecord, RepoInfo, SourceInfo, UnverifiedClaim  # noqa: E402
from relay.local.verify import verify_increment  # noqa: E402

def test_claims_of_every_kind_are_checked_side_by_side(monkeypatch):
    monkeypatch.setattr(parallel, "WORKERS", 3)
    together = threading.Barrier(3, timeout=5)  # breaks unless three support checks are in flight at once

    def answer(state, qid, question):
        if qid == "supported":
            together.wait()
            return 0.9
        return 0.1

    handoff = make_handoff(
        decisions=[Decision(what="Use backoff", why="Load", evidence=["e0002"])],
        dead_ends=[DeadEnd(approach="Fixed delay", why_dropped="Slow", evidence=["e0003"])],
        findings=[Finding(fact="503 under load", evidence=["e0001"])],
    )
    result = verify(handoff, KEPT, Judge(FakeJev(answer)), FakeDistiller([]))
    assert result.handoff == handoff
    assert result.claim_confidence == {"decision:0": 0.9, "dead_end:0": 0.9, "finding:0": 0.9}


def test_results_keep_the_claims_order_when_later_checks_finish_first(monkeypatch):
    monkeypatch.setattr(parallel, "WORKERS", 6)
    findings = [Finding(fact="f" * n, evidence=["e0001"]) for n in range(1, 7)]  # f, ff, ... ffffff
    failing = {1, 3, 5}

    def answer(state, qid, question):
        if qid != "supported":
            return 0.1
        length = len(state["claim"]) - len("Finding: ")
        time.sleep(0.01 * (6 - length))  # the earliest claim answers last
        return 0.2 if length in failing else 0.9

    def rewrite(request):  # the rewrite returns the claim unchanged, so it fails again
        return make_handoff(findings=[Finding.model_validate_json(request.user.split("\n")[1])])

    result = verify(make_handoff(findings=findings), KEPT, Judge(FakeJev(answer)), FakeDistiller(rewrite))
    assert [f.fact for f in result.handoff.findings] == ["ff", "ffff", "ffffff"]
    assert [u.claim.fact for u in result.unverified] == ["f", "fff", "fffff"]
    sizes = [usage.input_tokens for usage in result.retry_usage]
    assert len(sizes) == 3 and sizes == sorted(sizes)  # one rewrite per failed claim, in the claims' order


OLD_DECISION = Decision(what="Use backoff", why="Load", evidence=["e0002"])
OLD_DEAD_END = DeadEnd(approach="Cron retry", why_dropped="Too slow", evidence=["e0003"])
OLD_FINDING = Finding(fact="503 under load", evidence=["e0001"])
OLD_UNVERIFIED = UnverifiedClaim(kind="finding", claim=Finding(fact="Maybe DNS", evidence=["e0004"]), reason="support", support=0.2)
NEW_KEPT = KEPT[5:]  # e0006..e0008 arrived after the previous capture


def previous_record(**handoff) -> HandoffRecord:
    fields = dict(decisions=[OLD_DECISION], dead_ends=[OLD_DEAD_END], findings=[OLD_FINDING]) | handoff
    return HandoffRecord(
        schema_version=1, handoff=make_handoff(**fields), unverified=[OLD_UNVERIFIED],
        claim_confidence={"decision:0": 0.95, "dead_end:0": 0.85, "finding:0": 0.75},
        repo=RepoInfo(remote=None, branch=None, commit=None, captured_at=NOW),
        source=SourceInfo(tool="codex", session_id="s1", models=[], author=None, started_at=NOW, ended_at=NOW),
        distiller="fake:model", capture_version=1, usage={}, owner_relay_id="r", diagnostics=[],
    )


def test_earlier_claims_pass_through_untouched_without_a_support_call():
    calls: list = []
    update = make_handoff(title="Now", summary="More happened.")
    result = verify_increment(previous_record(), update, KEPT, NEW_KEPT, jev(calls=calls), FakeDistiller([]))
    assert (result.handoff.decisions, result.handoff.dead_ends, result.handoff.findings) == (
        [OLD_DECISION], [OLD_DEAD_END], [OLD_FINDING])
    assert (result.handoff.title, result.handoff.summary) == ("Now", "More happened.")
    assert result.claim_confidence == {"decision:0": 0.95, "dead_end:0": 0.85, "finding:0": 0.75}
    assert [qid for qid, _, _ in calls if qid == "supported"] == []  # earlier claims are not re-checked for support
    assert [qid for qid, _, _ in calls] == ["rep0", "out0", "out1"]  # only: did a new event overturn an earlier claim?
    assert [e["id"] for e in calls[0][1]["later_events"]] == ["e0006", "e0007", "e0008"]


def test_earlier_decision_replaced_by_a_new_event_is_removed():
    result = verify_increment(previous_record(), make_handoff(), KEPT, NEW_KEPT, jev(replaced=REPLACED_AT), FakeDistiller([]))
    assert result.handoff.decisions == []
    assert result.diagnostics == ["removed a decision a later event replaced: Use backoff"]
    assert result.claim_confidence == {"dead_end:0": 0.85, "finding:0": 0.75}
    # It joins the earlier unverified claims, with the support it was verified at.
    assert result.unverified == [
        OLD_UNVERIFIED, UnverifiedClaim(kind="decision", claim=OLD_DECISION, reason="replaced", support=0.95)]
    assert result.handoff.dead_ends == [OLD_DEAD_END]  # dead ends and findings are never "replaced"


def test_new_claims_are_verified_and_added_after_the_earlier_ones():
    new_decision = Decision(what="Add jitter", why="Herding", evidence=["e0007"])
    new_finding = Finding(fact="Jitter spreads retries", evidence=["e0008"])
    update = make_handoff(decisions=[new_decision], findings=[new_finding])
    result = verify_increment(previous_record(), update, KEPT, NEW_KEPT, jev(support=0.8), FakeDistiller([]))
    assert result.handoff.decisions == [OLD_DECISION, new_decision]
    assert result.handoff.findings == [OLD_FINDING, new_finding]
    assert result.claim_confidence == {"decision:0": 0.95, "decision:1": 0.8, "dead_end:0": 0.85,
                                       "finding:0": 0.75, "finding:1": 0.8}


def test_unsupported_new_claim_joins_the_earlier_unverified_ones():
    weak = Finding(fact="Probably fine", evidence=["e0007"])
    result = verify_increment(previous_record(), make_handoff(findings=[weak]), KEPT, NEW_KEPT,
                              jev(support=0.1), FakeDistiller([make_handoff()]))
    assert result.handoff.findings == [OLD_FINDING]
    assert [u.claim for u in result.unverified] == [OLD_UNVERIFIED.claim, weak]


def test_new_claim_may_cite_an_earlier_event_but_not_an_unknown_one():
    ok = Finding(fact="Ties back", evidence=["e0002", "e0007"])
    bad = Finding(fact="Invented", evidence=["e9999"])
    result = verify_increment(previous_record(), make_handoff(findings=[ok, bad]), KEPT, NEW_KEPT, jev(), FakeDistiller([]))
    assert result.handoff.findings == [OLD_FINDING, ok]
    assert result.unverified[-1].reason == "citation"


def test_new_claims_in_a_later_capture_are_checked_side_by_side(monkeypatch):
    monkeypatch.setattr(parallel, "WORKERS", 2)
    together = threading.Barrier(2, timeout=5)

    def answer(state, qid, question):
        if qid == "supported":
            together.wait()
            return 0.9
        return 0.1

    update = make_handoff(
        decisions=[Decision(what="Add jitter", why="Thundering herd", evidence=["e0006"])],
        findings=[Finding(fact="Jitter spreads retries", evidence=["e0007"])],
    )
    result = verify_increment(previous_record(), update, KEPT, NEW_KEPT, Judge(FakeJev(answer)), FakeDistiller([]))
    assert result.handoff.decisions[-1].what == "Add jitter" and result.handoff.findings[-1].fact == "Jitter spreads retries"


def test_no_new_kept_events_asks_jev_nothing():
    calls: list = []
    result = verify_increment(previous_record(), make_handoff(), KEPT[:5], [], jev(calls=calls), FakeDistiller([]))
    assert calls == [] and result.handoff.decisions == [OLD_DECISION]


# --- fixes from the incremental-capture review -----------------------------------------

def outdated_jev(wrong: set[str], calls: list | None = None) -> Judge:
    """Supports everything, replaces nothing, and says the named earlier claims are now wrong."""
    def answer(state, qid, question):
        if calls is not None:
            calls.append((qid, state, question))
        if qid.startswith("out"):
            return 0.9 if any(text in subject(question) for text in wrong) else 0.1
        return 0.1 if qid.startswith("rep") else 0.9
    return Judge(FakeJev(answer))


def test_earlier_finding_contradicted_by_a_new_event_is_removed():
    result = verify_increment(previous_record(), make_handoff(), KEPT, NEW_KEPT, outdated_jev({"503 under load"}), FakeDistiller([]))
    assert result.handoff.findings == []
    assert result.handoff.dead_ends == [OLD_DEAD_END] and result.handoff.decisions == [OLD_DECISION]
    assert result.diagnostics == ["removed a finding a later event contradicted: 503 under load"]
    assert result.claim_confidence == {"decision:0": 0.95, "dead_end:0": 0.85}
    assert result.unverified[1:] == [UnverifiedClaim(kind="finding", claim=OLD_FINDING, reason="outdated", support=0.75)]


def test_earlier_dead_end_that_new_events_revive_is_removed():
    result = verify_increment(previous_record(), make_handoff(), KEPT, NEW_KEPT, outdated_jev({"Cron retry"}), FakeDistiller([]))
    assert result.handoff.dead_ends == [] and result.handoff.findings == [OLD_FINDING]
    assert result.diagnostics == ["removed a dead end a later event contradicted: Cron retry"]
    assert result.unverified[1:] == [UnverifiedClaim(kind="dead_end", claim=OLD_DEAD_END, reason="outdated", support=0.85)]


def test_earlier_findings_and_dead_ends_are_checked_in_one_request_against_the_new_events():
    calls: list = []
    verify_increment(previous_record(), make_handoff(), KEPT, NEW_KEPT, outdated_jev(set(), calls), FakeDistiller([]))
    assert claim_requests(calls) == [
        (["Finding: 503 under load", "Tried and dropped: Cron retry. Why it was dropped: Too slow"],
         ["e0006", "e0007", "e0008"]),
    ]


def test_claim_repeated_from_an_earlier_capture_is_not_added_again():
    calls: list = []
    again = Decision(what="use  Backoff", why="Load", evidence=["e0007"])            # same words, new citation
    failed_before = Finding(fact="Maybe DNS", evidence=["e0007"])                     # was unverified earlier
    fresh = Finding(fact="Jitter spreads retries", evidence=["e0008"])
    update = make_handoff(decisions=[again], findings=[OLD_FINDING, failed_before, fresh, fresh])
    result = verify_increment(previous_record(), update, KEPT, NEW_KEPT, outdated_jev(set(), calls), FakeDistiller([]))
    assert result.handoff.decisions == [OLD_DECISION]
    assert result.handoff.findings == [OLD_FINDING, fresh]
    assert [u.claim for u in result.unverified] == [OLD_UNVERIFIED.claim]
    assert [state["claim"] for qid, state, _ in calls if qid == "supported"] == ["Finding: Jitter spreads retries"]


def test_claim_that_returns_after_being_overturned_is_checked_and_added_again():
    """Only a claim that failed verification counts as "said before". One a later event overturned
    can become true again, so it is not skipped."""
    dropped = UnverifiedClaim(kind="decision", claim=Decision(what="Use a fixed delay", why="Simple", evidence=["e0003"]),
                              reason="replaced", support=0.9)
    stale = UnverifiedClaim(kind="finding", claim=Finding(fact="Nothing is deployed", evidence=["e0003"]),
                            reason="outdated", support=0.9)
    previous = previous_record().model_copy(update={"unverified": [OLD_UNVERIFIED, dropped, stale]})
    back = Decision(what="Use a fixed delay", why="Jitter broke the tests", evidence=["e0007"])
    again = Finding(fact="Nothing is deployed", evidence=["e0008"])
    update = make_handoff(decisions=[back], findings=[again, Finding(fact="Maybe DNS", evidence=["e0007"])])
    result = verify_increment(previous, update, KEPT, NEW_KEPT, outdated_jev(set()), FakeDistiller([]))
    assert result.handoff.decisions == [OLD_DECISION, back]
    assert result.handoff.findings == [OLD_FINDING, again]  # "Maybe DNS" failed before and is still skipped
    assert result.unverified == [OLD_UNVERIFIED, dropped, stale]


def test_earlier_claim_with_no_recorded_support_is_kept_without_one():
    previous = previous_record().model_copy(update={"claim_confidence": {}})
    result = verify_increment(previous, make_handoff(), KEPT, NEW_KEPT, jev(replaced=REPLACED_AT), FakeDistiller([]))
    assert result.unverified[1:] == [UnverifiedClaim(kind="decision", claim=OLD_DECISION, reason="replaced", support=None)]


# --- one request for many decisions ------------------------------------------------------

def counting_jev(replaced: set[str] = frozenset()) -> tuple[Judge, FakeJev]:
    """Supports everything and says the named decisions were replaced."""
    def answer(state, qid, question):
        if qid.startswith("rep"):
            return 0.9 if subject(question) in replaced else 0.1
        return 0.1 if qid.startswith("out") else 0.9
    fake = FakeJev(answer)
    return Judge(fake), fake


def currency_requests(fake: FakeJev) -> list[tuple[list[str], list[str]]]:
    """For each "was it replaced" request: the decisions asked about, and the later events shown."""
    return [
        (sorted(subject(q) for q in questions.values()), [e["id"] for e in state["later_events"]])
        for state, questions in fake.requests if all(qid.startswith("rep") for qid in questions)
    ]


def test_decisions_that_end_at_the_same_event_are_checked_in_one_request():
    decisions = [
        Decision(what="First", why="w", evidence=["e0002"]),
        Decision(what="Second", why="w", evidence=["e0001", "e0002"]),
        Decision(what="Third", why="w", evidence=["e0006"]),
    ]
    judge, fake = counting_jev(replaced={"Second"})
    result = verify(make_handoff(decisions=decisions), KEPT, judge, FakeDistiller([]))
    assert currency_requests(fake) == [
        (["First", "Second"], ["e0003", "e0004", "e0005", "e0006", "e0007", "e0008"]),
        (["Third"], ["e0007", "e0008"]),
    ]
    assert [d.what for d in result.handoff.decisions] == ["First", "Third"]
    assert result.claim_confidence == {"decision:0": 0.9, "decision:1": 0.9}
    assert result.diagnostics == ["removed a decision a later event replaced: Second"]


def test_a_decision_that_failed_support_is_not_checked_for_currency():
    def answer(state, qid, question):
        if qid == "supported":
            return 0.2 if "Weak" in state["claim"] else 0.9
        return 0.1
    fake = FakeJev(answer)
    decisions = [Decision(what="Weak", why="w", evidence=["e0002"]), Decision(what="Solid", why="w", evidence=["e0002"])]
    result = verify(make_handoff(decisions=decisions), KEPT, Judge(fake), FakeDistiller([make_handoff()]))
    assert [what for whats, _ in currency_requests(fake) for what in whats] == ["Solid"]
    assert [u.claim.what for u in result.unverified] == ["Weak"]


def test_every_earlier_decision_is_checked_against_the_new_events_in_one_request():
    second = Decision(what="Cap at 5 tries", why="Limits", evidence=["e0003"])
    previous = previous_record(decisions=[OLD_DECISION, second])
    judge, fake = counting_jev(replaced={"Cap at 5 tries"})
    result = verify_increment(previous, make_handoff(), KEPT, NEW_KEPT, judge, FakeDistiller([]))
    assert currency_requests(fake) == [(["Cap at 5 tries", "Use backoff"], ["e0006", "e0007", "e0008"])]
    assert result.handoff.decisions == [OLD_DECISION]
    assert result.diagnostics == ["removed a decision a later event replaced: Cap at 5 tries"]


def test_new_decisions_are_checked_together_against_the_events_after_their_evidence():
    new = [
        Decision(what="Add jitter", why="Spread load", evidence=["e0006"]),
        Decision(what="Log each retry", why="Debugging", evidence=["e0006"]),
        Decision(what="Use backoff", why="Said before", evidence=["e0006"]),  # a repeat: dropped unchecked
    ]
    judge, fake = counting_jev(replaced={"Log each retry"})
    result = verify_increment(previous_record(), make_handoff(decisions=new), KEPT, NEW_KEPT, judge, FakeDistiller([]))
    assert currency_requests(fake) == [
        (["Use backoff"], ["e0006", "e0007", "e0008"]),                 # the earlier decision, against the new events
        (["Add jitter", "Log each retry"], ["e0007", "e0008"]),        # the new ones, after their evidence
    ]
    assert [d.what for d in result.handoff.decisions] == ["Use backoff", "Add jitter"]
    assert result.claim_confidence["decision:1"] == 0.9 and "decision:2" not in result.claim_confidence
    assert result.diagnostics == ["removed a decision a later event replaced: Log each retry"]


def test_earlier_finding_contradicted_exactly_at_the_threshold_is_removed():
    result = verify_increment(previous_record(), make_handoff(), KEPT, NEW_KEPT, jev(outdated=REPLACED_AT), FakeDistiller([]))
    assert result.handoff.findings == [] and result.handoff.dead_ends == []


# --- findings and dead ends a later event contradicts, in any capture -------------------

def claim_requests(calls: list) -> list[tuple[list[str], list[str]]]:
    """For each "is it still true" request: the claims asked about, and the later events shown."""
    requests: dict[int, tuple[list[str], dict]] = {}
    for qid, state, question in calls:
        if qid.startswith("out"):
            requests.setdefault(id(state), ([], state))[0].append(subject(question))
    return [(sorted(claims), [e["id"] for e in state["later_events"]]) for claims, state in requests.values()]


CRON = DeadEnd(approach="Cron retry", why_dropped="Too slow", evidence=["e0003"])
CRON_TEXT = "Tried and dropped: Cron retry. Why it was dropped: Too slow"


def test_finding_a_later_event_contradicts_is_removed_in_a_full_capture():
    stale = Finding(fact="Nothing is deployed yet", evidence=["e0002"])
    fresh = Finding(fact="The service answers on port 443", evidence=["e0007"])
    result = verify(make_handoff(findings=[stale, fresh], dead_ends=[CRON]), KEPT,
                    outdated_jev({"Nothing is deployed yet"}), FakeDistiller([]))
    assert result.handoff.findings == [fresh] and result.handoff.dead_ends == [CRON]
    assert [(u.kind, u.claim, u.reason, u.support) for u in result.unverified] == [("finding", stale, "outdated", 0.9)]
    assert result.diagnostics == ["removed a finding a later event contradicted: Nothing is deployed yet"]
    assert result.claim_confidence == {"dead_end:0": 0.9, "finding:0": 0.9}


def test_dead_end_a_later_event_revives_is_removed_in_a_full_capture():
    result = verify(make_handoff(dead_ends=[CRON], findings=[OLD_FINDING]), KEPT, outdated_jev({"Cron retry"}), FakeDistiller([]))
    assert result.handoff.dead_ends == [] and result.handoff.findings == [OLD_FINDING]
    assert result.diagnostics == ["removed a dead end a later event contradicted: Cron retry"]
    assert result.unverified == [UnverifiedClaim(kind="dead_end", claim=CRON, reason="outdated", support=0.9)]


def test_contradiction_exactly_at_the_threshold_removes_the_claim_in_a_full_capture():
    result = verify(make_handoff(findings=[OLD_FINDING]), KEPT, jev(outdated=REPLACED_AT), FakeDistiller([]))
    assert result.handoff.findings == []


def test_findings_and_dead_ends_share_requests_and_see_only_events_after_their_evidence():
    calls: list = []
    handoff = make_handoff(
        dead_ends=[CRON],
        findings=[Finding(fact="503 under load", evidence=["e0001", "e0003"]),
                  Finding(fact="The pool is small", evidence=["e0006"]),
                  Finding(fact="The last word", evidence=["e0008"])],  # nothing after it: not asked about
    )
    result = verify(handoff, KEPT, outdated_jev(set(), calls), FakeDistiller([]))
    assert claim_requests(calls) == [
        (["Finding: 503 under load", CRON_TEXT], ["e0004", "e0005", "e0006", "e0007", "e0008"]),
        (["Finding: The pool is small"], ["e0007", "e0008"]),
    ]
    assert result.handoff == handoff and result.diagnostics == []


def test_claim_that_failed_support_is_not_checked_for_contradiction():
    calls: list = []

    def answer(state, qid, question):
        calls.append((qid, state, question))
        if qid == "supported":
            return 0.2 if "Weak" in state["claim"] else 0.9
        return 0.1
    findings = [Finding(fact="Weak", evidence=["e0002"]), Finding(fact="Solid", evidence=["e0002"])]
    verify(make_handoff(findings=findings), KEPT, Judge(FakeJev(answer)), FakeDistiller([make_handoff()]))
    assert [claims for claims, _ in claim_requests(calls)] == [["Finding: Solid"]]


def test_new_findings_in_a_later_capture_are_checked_against_the_events_after_their_evidence():
    calls: list = []
    jitter = Finding(fact="Jitter spreads retries", evidence=["e0006"])
    port = Finding(fact="Port 80 is closed", evidence=["e0007"])
    result = verify_increment(previous_record(), make_handoff(findings=[jitter, port]), KEPT, NEW_KEPT,
                              outdated_jev({"Port 80 is closed"}, calls), FakeDistiller([]))
    assert claim_requests(calls) == [
        (["Finding: 503 under load", CRON_TEXT], ["e0006", "e0007", "e0008"]),  # earlier claims, against the new events
        (["Finding: Jitter spreads retries"], ["e0007", "e0008"]),
        (["Finding: Port 80 is closed"], ["e0008"]),
    ]
    assert result.handoff.findings == [OLD_FINDING, jitter]
    assert result.diagnostics == ["removed a finding a later event contradicted: Port 80 is closed"]
    assert result.claim_confidence == {"decision:0": 0.95, "dead_end:0": 0.85, "finding:0": 0.75, "finding:1": 0.9}
