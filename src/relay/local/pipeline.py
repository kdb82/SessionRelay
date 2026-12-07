"""One capture, start to finish (spec §4):

    redact -> Jev trim -> distill -> verify -> build the record -> final scan

Returns either a record ready to publish (with its redacted evidence) or a reason
it failed. Nothing is published here; capture.py decides where the result goes.
"""

from pydantic import BaseModel

from relay.common.events import CapturedSession, Event
from relay.common.models import SCHEMA_VERSION, HandoffRecord
from relay.local.distill.base import Distiller, DistillError, Usage
from relay.local.distill.session import distill_session
from relay.local.jev import JevError
from relay.local.judge import Judge
from relay.local.redaction import final_scan, redact
from relay.local.redaction.rules import find_hits, hide_home, redaction_marker
from relay.local.verify import verify as verify_claims

NOTHING_TO_HAND_OFF = "nothing to hand off"


class PipelineResult(BaseModel):
    record: HandoffRecord | None  # None when the capture failed
    evidence: list[Event]          # the redacted kept events; empty on failure
    failure: str | None            # why it failed; never contains a secret


def run_pipeline(
    session: CapturedSession, judge: Judge, distiller: Distiller, *, relay_id: str, capture_version: int
) -> PipelineResult:
    if not session.events:
        return _failed(NOTHING_TO_HAND_OFF)
    jev_requests, jev_tokens = judge.jev.requests_made, judge.jev.tokens_used

    try:
        redaction = redact(session.events, judge)
        kept = judge.trim(redaction.events)
        if not kept:
            return _failed(NOTHING_TO_HAND_OFF)
        handoff, distill_usage = distill_session(kept, distiller)
        verified = verify_claims(handoff, kept, judge, distiller)
    except JevError as error:
        return _failed(f"jev failed: {error}")
    except DistillError as error:
        return _failed(f"distiller failed: {error}")

    record = HandoffRecord(
        schema_version=SCHEMA_VERSION,
        handoff=verified.handoff,
        unverified=verified.unverified,
        claim_confidence=verified.claim_confidence,
        repo=session.repo.model_copy(update={"remote": hide_home(session.repo.remote) if session.repo.remote else None}),
        # The author is git's user.name, which redaction never saw; clean it the same way.
        source=session.source.model_copy(update={"author": _scrub(hide_home(author)) if (author := session.source.author) else None}),
        distiller=distiller.name,
        capture_version=capture_version,
        usage={
            "jev": {
                "requests": judge.jev.requests_made - jev_requests,
                "tokens": judge.jev.tokens_used - jev_tokens,
            },
            "distiller": _totals(distill_usage),
            "retries": _totals(verified.retry_usage),
        },
        owner_relay_id=relay_id,
        diagnostics=verified.diagnostics,
    )

    problems = final_scan(record, kept, redaction.clearance)
    if problems:
        return _failed("final scan blocked publish: " + "; ".join(problems))
    return PipelineResult(record=record, evidence=kept, failure=None)


def _failed(reason: str) -> PipelineResult:
    return PipelineResult(record=None, evidence=[], failure=_scrub(reason))


def _scrub(text: str) -> str:
    """Error messages can echo request content, so they get the same treatment as everything else."""
    pieces, position = [], 0
    for hit in find_hits(text):
        pieces += [text[position:hit.start], redaction_marker(hit.kind)]
        position = hit.end
    return ("".join(pieces) + text[position:])[:1_000]


def _totals(usages: list[Usage]) -> dict:
    return {
        "calls": len(usages),
        "input_tokens": sum(u.input_tokens for u in usages),
        "output_tokens": sum(u.output_tokens for u in usages),
    }
