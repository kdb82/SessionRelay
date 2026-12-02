"""Checking every claim in a handoff before it can be shared (spec §5.5, anti-goal 2).

For each decision, dead end and finding:
  1. Citation (code): it cites at least one event, and every cited ID is a kept event.
  2. Support (Jev): its cited events back it up, P >= SUPPORT_MIN.
  3. A claim failing 1 or 2 is rewritten once from its valid cited events and checked
     again. Still failing, it moves to `unverified` (Option C). A claim with no valid
     citations at all has nothing to be rewritten from, so it goes straight to `unverified`.
  4. Currency (Jev), decisions only: did a later event replace it? If so it is removed,
     with no retry and no `unverified` entry, and the removal is noted in diagnostics.

Jev and distiller errors are not caught here: they fail the whole capture.
"""

from pydantic import BaseModel

from relay.common.events import Event
from relay.common.models import ClaimKind, DeadEnd, Decision, Finding, Handoff, UnverifiedClaim, claim_key
from relay.local.distill.base import Distiller, Usage
from relay.local.distill.session import rewrite_claim
from relay.local.judge import REPLACED_AT, SUPPORT_MIN, Judge

Claim = Decision | DeadEnd | Finding
_LISTS: list[tuple[ClaimKind, str]] = [("decision", "decisions"), ("dead_end", "dead_ends"), ("finding", "findings")]


class Verified(BaseModel):
    handoff: Handoff  # verified claims only
    unverified: list[UnverifiedClaim]
    claim_confidence: dict[str, float]  # claim_key(kind, index in the final list) -> support
    diagnostics: list[str]
    retry_usage: list[Usage]


class _Failure(BaseModel):
    reason: str  # "citation" or "support"
    support: float | None


def verify(handoff: Handoff, kept: list[Event], judge: Judge, distiller: Distiller) -> Verified:
    checker = _Checker(kept, judge, distiller)
    updates: dict[str, list[Claim]] = {}
    confidence: dict[str, float] = {}

    for kind, list_name in _LISTS:
        survivors = [checker.check_with_retry(kind, claim) for claim in getattr(handoff, list_name)]
        survivors = [s for s in survivors if s is not None]
        if kind == "decision":
            survivors = [s for s in survivors if checker.is_current(s[0])]
        updates[list_name] = [claim for claim, _ in survivors]
        confidence |= {claim_key(kind, i): support for i, (_, support) in enumerate(survivors)}

    return Verified(
        handoff=handoff.model_copy(update=updates),
        unverified=checker.unverified,
        claim_confidence=confidence,
        diagnostics=checker.diagnostics,
        retry_usage=checker.retry_usage,
    )


class _Checker:
    def __init__(self, kept: list[Event], judge: Judge, distiller: Distiller):
        self.by_id = {e.id: e for e in kept}
        self.position = {e.id: i for i, e in enumerate(kept)}
        self.kept = kept
        self.judge = judge
        self.distiller = distiller
        self.unverified: list[UnverifiedClaim] = []
        self.diagnostics: list[str] = []
        self.retry_usage: list[Usage] = []

    def check_with_retry(self, kind: ClaimKind, claim: Claim) -> tuple[Claim, float] | None:
        """(claim, support) when it passes, possibly after one rewrite; None when it moved to unverified."""
        outcome = self._check(claim)
        if isinstance(outcome, float):
            return claim, outcome

        valid_cited = self._cited(claim)
        if valid_cited:
            rewritten, usage = rewrite_claim(kind, claim, valid_cited, self.distiller)
            self.retry_usage.append(usage)
            if rewritten is not None:
                claim = rewritten
                outcome = self._check(claim)
                if isinstance(outcome, float):
                    return claim, outcome

        self.unverified.append(
            UnverifiedClaim(kind=kind, claim=claim, reason=outcome.reason, support=outcome.support)
        )
        return None

    def is_current(self, decision: Decision) -> bool:
        last = max(self.position[i] for i in decision.evidence)
        later = self.kept[last + 1:]
        if self.judge.replaced(decision, later) < REPLACED_AT:
            return True
        self.diagnostics.append(f"removed a decision a later event replaced: {decision.what}")
        return False

    def _check(self, claim: Claim) -> float | _Failure:
        if not claim.evidence or any(i not in self.by_id for i in claim.evidence):
            return _Failure(reason="citation", support=None)
        support = self.judge.support(_claim_text(claim), self._cited(claim))
        return support if support >= SUPPORT_MIN else _Failure(reason="support", support=support)

    def _cited(self, claim: Claim) -> list[Event]:
        ids = sorted({i for i in claim.evidence if i in self.by_id}, key=self.position.__getitem__)
        return [self.by_id[i] for i in ids]


def _claim_text(claim: Claim) -> str:
    if isinstance(claim, Decision):
        return f"Decision: {claim.what}. Reason: {claim.why}"
    if isinstance(claim, DeadEnd):
        return f"Tried and dropped: {claim.approach}. Why it was dropped: {claim.why_dropped}"
    return f"Finding: {claim.fact}"
