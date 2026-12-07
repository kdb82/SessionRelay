"""One capture, start to finish (spec §4):

    redact -> Jev trim -> distill -> verify -> build the record -> redact it -> final scan

Returns either a record ready to publish (with its redacted evidence) or a reason
it failed. Nothing is published here; capture.py decides where the result goes.

A later capture of the same session continues from the earlier one (plan D18 to D22):
given that capture as `previous`, only the events after it are judged by Jev and sent to
the distiller, and its verified claims are kept as they are. The pipeline starts over from
the whole transcript when it cannot continue safely: the pipeline version changed, or the
events the earlier capture saw are no longer the same.

The record's usage says what the capture cost: Jev requests and tokens, distiller tokens,
and under "stages" the seconds and Jev use of each step, so a slow or costly step shows.
"""

import hashlib
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

from pydantic import BaseModel

from relay.common.events import CapturedSession, Event
from relay.common.models import SCHEMA_VERSION, HandoffRecord
from relay.local.distill.base import Distiller, DistillError, Usage
from relay.local.distill.session import distill_increment, distill_session
from relay.local.jev import Jev, JevError
from relay.local.judge import Judge
from relay.local.redaction import final_scan, redact, redact_record
from relay.local.redaction.rules import find_hits, hide_home, redaction_marker
from relay.local.verify import Verified, verify_increment
from relay.local.verify import verify as verify_claims

NOTHING_TO_HAND_OFF = "nothing to hand off"
_BLOCKED = "final scan blocked publish"
_STAGES = ("redact", "trim", "distill", "verify", "final_scan")


PIPELINE_VERSION = 1  # raise when redaction rules, trimming or event IDs change, so old checkpoints are not reused


class CaptureState(BaseModel):
    """What a later capture needs, besides the record and evidence, to continue from this one."""

    pipeline_version: int
    events_seen: int          # how many of the transcript's events this capture covered
    events_hash: str          # of those events, to notice a transcript that changed underneath
    verdicts: dict[str, bool]  # sha256(token) -> cleared by Jev; never the token itself


class Previous(BaseModel):
    record: HandoffRecord
    evidence: list[Event]
    state: CaptureState


class PipelineResult(BaseModel):
    record: HandoffRecord | None  # None when the capture failed
    evidence: list[Event]          # the redacted kept events; empty on failure
    failure: str | None            # why it failed; never contains a secret
    state: CaptureState | None = None
    mode: Literal["full", "incremental"] = "full"


def run_pipeline(
    session: CapturedSession, judge: Judge, distiller: Distiller, *, relay_id: str, capture_version: int,
    previous: Previous | None = None,
) -> PipelineResult:
    if not session.events:
        return _failed(NOTHING_TO_HAND_OFF)
    result = _run(session, judge, distiller, relay_id, capture_version, previous, may_continue=True)
    if result.mode == "incremental" and result.failure and result.failure.startswith(_BLOCKED):
        # Evidence kept from the earlier capture no longer passes today's rules. Start over,
        # so everything is redacted again; a capture must not stay stuck on old evidence.
        result = _run(session, judge, distiller, relay_id, capture_version, previous, may_continue=False)
    return result


def _run(
    session: CapturedSession, judge: Judge, distiller: Distiller, relay_id: str, capture_version: int,
    previous: Previous | None, *, may_continue: bool,
) -> PipelineResult:
    jev_requests, jev_tokens = judge.jev.requests_made, judge.jev.tokens_used
    meter = _Meter(judge.jev)
    same_rules = previous is not None and previous.state.pipeline_version == PIPELINE_VERSION
    base = previous if may_continue and same_rules and _continues(previous.state, session.events) else None

    try:
        # Verdicts are keyed by the token's hash, so they hold even when the capture starts over.
        with meter.stage("redact"):
            redaction = redact(session.events, judge, known=previous.state.verdicts if same_rules else None)
        if base is None:
            with meter.stage("trim"):
                kept = judge.trim(redaction.events)
            if not kept:
                return _failed(NOTHING_TO_HAND_OFF)
            with meter.stage("distill"):
                handoff, distill_usage = distill_session(kept, distiller)
            with meter.stage("verify"):
                verified = verify_claims(handoff, kept, judge, distiller)
            diagnostics = verified.diagnostics
        else:
            new_events = redaction.events[base.state.events_seen:]
            with meter.stage("trim"):
                new_kept = judge.trim(new_events) if new_events else []
            kept = base.evidence + new_kept
            if new_kept:
                with meter.stage("distill"):
                    update, distill_usage = distill_increment(base.record.handoff, new_kept, distiller)
                with meter.stage("verify"):
                    verified = verify_increment(base.record, update, kept, new_kept, judge, distiller)
            else:  # nothing new worth handing off: the earlier handoff stands (plan D22)
                distill_usage = []
                verified = Verified(
                    handoff=base.record.handoff, unverified=base.record.unverified,
                    claim_confidence=base.record.claim_confidence, diagnostics=[], retry_usage=[],
                )
            diagnostics = base.record.diagnostics + verified.diagnostics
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
        diagnostics=diagnostics,
    )

    with meter.stage("final_scan"):
        # The distiller can compose a value nobody judged; such a value is redacted, not a failure.
        record, redacted = redact_record(record, redaction.clearance)
        record.diagnostics += [f"redacted an unclear value in {field}" for field in redacted]
        problems = final_scan(record, kept, redaction.clearance)
    # Added after the scan so the scan's own time is in it: numbers and fixed names, written by code.
    record.usage["stages"] = meter.stages
    if problems:
        blocked = _failed(_BLOCKED + ": " + "; ".join(problems))
        return blocked.model_copy(update={"mode": "full" if base is None else "incremental"})
    state = CaptureState(
        pipeline_version=PIPELINE_VERSION, events_seen=len(session.events),
        events_hash=_events_hash(session.events), verdicts=redaction.verdicts,
    )
    return PipelineResult(record=record, evidence=kept, failure=None, state=state,
                          mode="full" if base is None else "incremental")


class _Meter:
    """How long each stage took and how much it asked of Jev."""

    def __init__(self, jev: Jev):
        self._jev = jev
        self.stages = {name: {"seconds": 0.0, "jev_requests": 0, "jev_tokens": 0} for name in _STAGES}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        started, requests, tokens = time.perf_counter(), self._jev.requests_made, self._jev.tokens_used
        try:
            yield
        finally:
            measured = self.stages[name]
            measured["seconds"] = round(measured["seconds"] + time.perf_counter() - started, 3)
            measured["jev_requests"] += self._jev.requests_made - requests
            measured["jev_tokens"] += self._jev.tokens_used - tokens


def _continues(state: CaptureState, events: list[Event]) -> bool:
    """Whether `events` still begins with exactly the events the earlier capture covered."""
    return state.events_seen <= len(events) and _events_hash(events[:state.events_seen]) == state.events_hash


def _events_hash(events: list[Event]) -> str:
    digest = hashlib.sha256()
    for event in events:
        digest.update(f"{event.id}\x1f{event.kind}\x1f{event.path or ''}\x1f{event.text}\x1e".encode())
    return digest.hexdigest()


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
