"""Checking every claim in a handoff before it can be shared (spec §5.5, anti-goal 2).

For each decision, dead end and finding:
  1. Citation (code): it cites at least one event, and every cited ID is a kept event.
  2. Support (Jev): its cited events back it up, P >= SUPPORT_MIN.
  3. A claim failing 1 or 2 is rewritten once from its valid cited events and checked
     again. Still failing, it moves to `unverified` (Option C). A claim with no valid
     citations at all has nothing to be rewritten from, so it goes straight to `unverified`.
  4. Currency (Jev): did an event after its evidence replace the decision, or change what
     the dead end or finding describes? If so it leaves the verified handoff with no retry
     and moves to `unverified` with the reason `replaced` or `outdated`, so the reader still
     gets it, labelled (plan D33). The removal is also noted in diagnostics. The supported
     claims are asked about together, so Jev reads the events once (plan D24, D25).

A later capture of the same session uses verify_increment (plan D20): claims verified
earlier are kept exactly as they were, with no new support check; an earlier claim leaves
the verified handoff only if Jev judges that one of the new events overturned it; and only
the new claims go through steps 1 to 4.

Steps 1 to 3 for one claim do not depend on any other claim, so the claims are checked side
by side and the results are put back in the claims' order (plan D36).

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
from relay.local.parallel import run_all

Claim = Decision | DeadEnd | Finding
_Ask = tuple[ClaimKind, int, Claim, int, float | None]  # kind, index, claim, where its later events start, support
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

    supported = checker.supported({kind: getattr(handoff, list_name) for kind, list_name in _LISTS})
    current = checker.current(supported)
    for kind, list_name in _LISTS:
        updates[list_name] = [claim for claim, _ in current[kind]]
        confidence |= {claim_key(kind, i): support for i, (_, support) in enumerate(current[kind])}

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
    only repeats an earlier one, verified or failed, is dropped before it costs a check. One
    that repeats an overturned claim is checked like any other: it can be true again.
    """
    checker = _Checker(kept, judge, distiller)
    overturned = checker.overturned(previous, new_kept)
    lists: dict[str, list[Claim]] = {}
    confidence: dict[str, float] = {}

    new: dict[ClaimKind, list[Claim]] = {}
    for kind, list_name in _LISTS:
        seen = {_words(claim) for claim in getattr(previous.handoff, list_name)}
        seen |= {_words(u.claim) for u in previous.unverified if u.kind == kind and u.reason in _FAILED}
        new[kind] = []
        for claim in getattr(update, list_name):
            if _words(claim) in seen:
                continue  # said before: nothing new to verify or add
            seen.add(_words(claim))
            new[kind].append(claim)
    added = checker.current(checker.supported(new))

    for kind, list_name in _LISTS:
        earlier = [
            (claim, previous.claim_confidence.get(claim_key(kind, i)))
            for i, claim in enumerate(getattr(previous.handoff, list_name))
            if (kind, i) not in overturned
        ]
        survivors = earlier + added[kind]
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

    def supported(self, claims: dict[ClaimKind, list[Claim]]) -> dict[ClaimKind, list[tuple[Claim, float]]]:
        """The claims that pass citation and support, each with its support, possibly after one
        rewrite. The rest move to `unverified`. Every claim is checked at the same time; what
        they add to `unverified` and `retry_usage` is in the claims' order."""
        asks = [(kind, claim) for kind, _ in _LISTS for claim in claims[kind]]
        checks = run_all([lambda kind=kind, claim=claim: self._check_with_retry(kind, claim) for kind, claim in asks])
        passed: dict[ClaimKind, list[tuple[Claim, float]]] = {kind: [] for kind, _ in _LISTS}
        for (kind, _), (claim, outcome, usage) in zip(asks, checks):
            if usage is not None:
                self.retry_usage.append(usage)
            if isinstance(outcome, float):
                passed[kind].append((claim, outcome))
            else:
                self.unverified.append(UnverifiedClaim(kind=kind, claim=claim, reason=outcome.reason, support=outcome.support))
        return passed

    def current(self, checked: dict[ClaimKind, list[tuple[Claim, float]]]) -> dict[ClaimKind, list[tuple[Claim, float]]]:
        """The supported claims that no kept event after their evidence overturned."""
        asks = [
            (kind, i, claim, max(self.position[e] for e in claim.evidence) + 1, support)
            for kind, _ in _LISTS for i, (claim, support) in enumerate(checked[kind])
        ]
        gone = self._overturned(asks, self.kept)
        return {kind: [pair for i, pair in enumerate(pairs) if (kind, i) not in gone] for kind, pairs in checked.items()}

    def overturned(self, earlier: HandoffRecord, new_kept: list[Event]) -> set[tuple[ClaimKind, int]]:
        """The (kind, index) of each earlier claim a new event overturned, noting each removal."""
        asks = [
            (kind, i, claim, 0, earlier.claim_confidence.get(claim_key(kind, i)))
            for kind, name in _LISTS for i, claim in enumerate(getattr(earlier.handoff, name))
        ]
        return self._overturned(asks, new_kept)

    def _overturned(self, asks: list[_Ask], events: list[Event]) -> set[tuple[ClaimKind, int]]:
        """The (kind, index) of each claim that `events[start:]` overturned: a decision that was
        replaced, or a dead end or finding that was contradicted. Each one is noted in diagnostics
        and kept in `unverified` with that reason and the support it was verified at."""
        decisions = [ask for ask in asks if ask[0] == "decision"]
        others = [ask for ask in asks if ask[0] != "decision"]
        answers = self.judge.replaced([(claim, start) for _, _, claim, start, _ in decisions], events)
        answers += self.judge.outdated([(_claim_text(claim), start) for _, _, claim, start, _ in others], events)
        gone: set[tuple[ClaimKind, int]] = set()
        for (kind, i, claim, _, support), answer in zip(decisions + others, answers):
            if answer >= REPLACED_AT:
                gone.add((kind, i))
                self.diagnostics.append(_REMOVED[kind] + _headline(claim))
                self.unverified.append(UnverifiedClaim(kind=kind, claim=claim, reason=_OVERTURNED[kind], support=support))
        return gone

    def _check_with_retry(self, kind: ClaimKind, claim: Claim) -> tuple[Claim, float | _Failure, Usage | None]:
        """The claim as it ended up, its support or why it failed, and the rewrite's usage if
        there was one. Runs beside other claims' checks, so it changes nothing on the checker."""
        outcome = self._check(claim)
        valid_cited = self._cited(claim)
        if isinstance(outcome, float) or not valid_cited:
            return claim, outcome, None
        rewritten, usage = rewrite_claim(kind, claim, valid_cited, self.distiller)
        if rewritten is not None:
            claim = rewritten
            outcome = self._check(claim)
        return claim, outcome, usage

    def _check(self, claim: Claim) -> float | _Failure:
        if not claim.evidence or any(i not in self.by_id for i in claim.evidence):
            return _Failure(reason="citation", support=None)
        support = self.judge.support(_claim_text(claim), self._cited(claim))
        return support if support >= SUPPORT_MIN else _Failure(reason="support", support=support)

    def _cited(self, claim: Claim) -> list[Event]:
        ids = sorted({i for i in claim.evidence if i in self.by_id}, key=self.position.__getitem__)
        return [self.by_id[i] for i in ids]


_REMOVED: dict[ClaimKind, str] = {
    "decision": "removed a decision a later event replaced: ",
    "dead_end": "removed a dead end a later event contradicted: ",
    "finding": "removed a finding a later event contradicted: ",
}


_OVERTURNED: dict[ClaimKind, str] = {"decision": "replaced", "dead_end": "outdated", "finding": "outdated"}
_FAILED = ("citation", "support")  # the reasons that mean a claim failed verification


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
