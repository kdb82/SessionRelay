"""Checking every claim in a handoff before it can be shared (spec §5.5, anti-goal 2).

For each decision, dead end and finding:
  1. Citation (code): it cites at least one event, and every cited ID is a kept event.
  2. Support (Jev): its cited events back it up, P >= SUPPORT_MIN.
  3. A claim failing 1 or 2 is rewritten once from its valid cited events and checked
     again. Still failing, it moves to `unverified` (Option C). A claim with no valid
     citations at all has nothing to be rewritten from, so it goes straight to `unverified`.
  4. Currency (Jev), decisions only: did a later event replace it? If so it is removed,
     with no retry and no `unverified` entry, and the removal is noted in diagnostics.
     The supported decisions are asked about together, so Jev reads the events once.

A later capture of the same session uses verify_increment (plan D20): claims verified
earlier are kept exactly as they were, with no new support check; an earlier decision is
removed only if Jev judges that one of the new events replaced it; and only the new claims
go through steps 1 to 4.

Jev and distiller errors are not caught here: they fail the whole capture.
"""

from pydantic import BaseModel

from relay.common.events import Event
from relay.common.models import (
    ClaimKind, DeadEnd, Decision, Finding, Handoff, HandoffRecord, UnverifiedClaim, claim_key,
)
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
            survivors = checker.current(survivors)
        updates[list_name] = [claim for claim, _ in survivors]
        confidence |= {claim_key(kind, i): support for i, (_, support) in enumerate(survivors)}

    return Verified(
        handoff=handoff.model_copy(update=updates),
        unverified=checker.unverified,
        claim_confidence=confidence,
        diagnostics=checker.diagnostics,
        retry_usage=checker.retry_usage,
    )


def verify_increment(
    previous: HandoffRecord, update: Handoff, kept: list[Event], new_kept: list[Event],
    judge: Judge, distiller: Distiller,
) -> Verified:
    """`update` holds the session-wide fields and only the NEW claims; `kept` is every kept
    event, earlier and new; `new_kept` is the part that arrived since `previous`.

    Earlier claims are kept as verified unless a new event overturns them: a decision that
    was replaced, or a dead end or finding that a new event contradicts. A new claim that
    only repeats an earlier one, verified or not, is dropped before it costs a check.
    """
    checker = _Checker(kept, judge, distiller)
    overturned = checker.overturned(previous.handoff, new_kept)
    lists: dict[str, list[Claim]] = {}
    confidence: dict[str, float] = {}

    for kind, list_name in _LISTS:
        earlier = [
            (claim, previous.claim_confidence.get(claim_key(kind, i)))
            for i, claim in enumerate(getattr(previous.handoff, list_name))
            if (kind, i) not in overturned
        ]
        seen = {_words(claim) for claim in getattr(previous.handoff, list_name)}
        seen |= {_words(u.claim) for u in previous.unverified if u.kind == kind}
        added = []
        for claim in getattr(update, list_name):
            if _words(claim) in seen:
                continue  # said before: nothing new to verify or add
            seen.add(_words(claim))
            checked = checker.check_with_retry(kind, claim)
            if checked is not None:
                added.append(checked)
        if kind == "decision":
            added = checker.current(added)
        survivors = earlier + added
        lists[list_name] = [claim for claim, _ in survivors]
        confidence |= {claim_key(kind, i): support for i, (_, support) in enumerate(survivors) if support is not None}

    return Verified(
        handoff=update.model_copy(update=lists),
        unverified=previous.unverified + checker.unverified,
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

    def current(self, checked: list[tuple[Decision, float]]) -> list[tuple[Decision, float]]:
        """The supported decisions that no kept event after their evidence replaced."""
        asks = [(decision, max(self.position[i] for i in decision.evidence) + 1) for decision, _ in checked]
        return [pair for pair, holds in zip(checked, self._hold(asks, self.kept)) if holds]

    def overturned(self, earlier: Handoff, new_kept: list[Event]) -> set[tuple[ClaimKind, int]]:
        """The (kind, index) of each earlier claim a new event overturned, noting each removal."""
        if not new_kept:
            return set()
        holds = self._hold([(decision, 0) for decision in earlier.decisions], new_kept)
        gone: set[tuple[ClaimKind, int]] = {("decision", i) for i, held in enumerate(holds) if not held}
        others = [(kind, i, claim) for kind, name in _LISTS[1:] for i, claim in enumerate(getattr(earlier, name))]
        answers = self.judge.outdated([_claim_text(claim) for _, _, claim in others], new_kept)
        for (kind, i, claim), answer in zip(others, answers):
            if answer >= REPLACED_AT:
                gone.add((kind, i))
                label = "dead end" if kind == "dead_end" else "finding"
                self.diagnostics.append(f"removed a {label} a later event contradicted: {_headline(claim)}")
        return gone

    def _hold(self, asks: list[tuple[Decision, int]], events: list[Event]) -> list[bool]:
        """Whether each decision still holds after `events[start:]`, noting each one that does not."""
        holds = [answer < REPLACED_AT for answer in self.judge.replaced(asks, events)]
        self.diagnostics += [
            f"removed a decision a later event replaced: {decision.what}"
            for (decision, _), held in zip(asks, holds) if not held
        ]
        return holds

    def _check(self, claim: Claim) -> float | _Failure:
        if not claim.evidence or any(i not in self.by_id for i in claim.evidence):
            return _Failure(reason="citation", support=None)
        support = self.judge.support(_claim_text(claim), self._cited(claim))
        return support if support >= SUPPORT_MIN else _Failure(reason="support", support=support)

    def _cited(self, claim: Claim) -> list[Event]:
        ids = sorted({i for i in claim.evidence if i in self.by_id}, key=self.position.__getitem__)
        return [self.by_id[i] for i in ids]


def _headline(claim: Claim) -> str:
    if isinstance(claim, Decision):
        return claim.what
    return claim.approach if isinstance(claim, DeadEnd) else claim.fact


def _words(claim: Claim) -> str:
    """A claim's headline with case and spacing ignored, to spot one that was said before."""
    return " ".join(_headline(claim).casefold().split())


def _claim_text(claim: Claim) -> str:
    if isinstance(claim, Decision):
        return f"Decision: {claim.what}. Reason: {claim.why}"
    if isinstance(claim, DeadEnd):
        return f"Tried and dropped: {claim.approach}. Why it was dropped: {claim.why_dropped}"
    return f"Finding: {claim.fact}"
