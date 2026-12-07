from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from relay.common.events import estimate_tokens
from relay.common.models import (
    DeadEnd,
    Decision,
    Finding,
    Handoff,
    HandoffRecord,
    RepoInfo,
    SourceInfo,
    UnverifiedClaim,
    claim_key,
)

SPEC_HANDOFF_FIELDS = {
    "title", "goal", "status", "summary", "decisions", "dead_ends", "findings",
    "open_tasks", "next_step", "open_questions", "constraints", "files",
    "commands", "gotchas", "references",
}

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


def make_handoff(**overrides) -> Handoff:
    fields = dict(
        title="Add retry to uploader",
        goal="Make uploads survive network blips",
        status="in_progress",
        summary="Added retry with backoff. Tests pass.",
        decisions=[Decision(what="Use exponential backoff", why="Avoids hammering the API", evidence=["e0003"])],
        dead_ends=[DeadEnd(approach="Fixed 1s delay", why_dropped="Too slow under load", evidence=["e0002"])],
        findings=[Finding(fact="The API returns 503 under load", evidence=["e0001"])],
        open_tasks=[],
        next_step=None,
        open_questions=[],
        constraints=[],
        files=[],
        commands=[],
        gotchas=[],
        references=[],
    )
    fields.update(overrides)
    return Handoff(**fields)


def make_record() -> HandoffRecord:
    return HandoffRecord(
        schema_version=1,
        handoff=make_handoff(),
        unverified=[
            UnverifiedClaim(kind="decision", claim=Decision(what="d", why="w", evidence=["e0009"]),
                            reason="citation", support=None),
            UnverifiedClaim(kind="dead_end", claim=DeadEnd(approach="a", why_dropped="w", evidence=["e0004"]),
                            reason="support", support=0.2),
            UnverifiedClaim(kind="finding", claim=Finding(fact="f", evidence=["e0005"]),
                            reason="support", support=0.4),
        ],
        claim_confidence={"decision:0": 0.9, "dead_end:0": 0.8, "finding:0": 0.95},
        repo=RepoInfo(remote="github.com/o/n", branch="main", commit="a" * 40, captured_at=NOW),
        source=SourceInfo(tool="claude_code", session_id="s1", models=["m"], author="Ana",
                          started_at=NOW, ended_at=NOW),
        distiller="openai:some-model",
        capture_version=1,
        usage={},
        owner_relay_id="r1",
        diagnostics=[],
    )


def test_handoff_schema_has_all_spec_fields():
    assert set(Handoff.model_fields) == SPEC_HANDOFF_FIELDS


def test_status_rejects_unknown_value():
    with pytest.raises(ValidationError):
        make_handoff(status="paused")


def test_record_round_trips_json():
    record = make_record()
    assert HandoffRecord.model_validate_json(record.model_dump_json()) == record


def test_unverified_claim_keeps_its_type():
    record = HandoffRecord.model_validate_json(make_record().model_dump_json())
    assert isinstance(record.unverified[1].claim, DeadEnd)
    assert isinstance(record.unverified[2].claim, Finding)


def test_unverified_claim_says_why_it_is_not_in_the_verified_handoff():
    claim = Finding(fact="f", evidence=["e0001"])
    for reason in ("citation", "support", "replaced", "outdated"):
        assert UnverifiedClaim(kind="finding", claim=claim, reason=reason, support=None).reason == reason
    with pytest.raises(ValidationError):
        UnverifiedClaim(kind="finding", claim=claim, reason="other", support=None)


def test_claim_key():
    assert claim_key("dead_end", 2) == "dead_end:2"


def test_estimate_tokens():
    assert estimate_tokens("a" * 300) == 100
