"""Turning a session's events into one Handoff, whatever its length (spec §5.4).

  distill_session    one call when the events fit one piece; otherwise each part is distilled
                     on its own, all at once, and one call writes the session-wide fields
  distill_increment  continue a handoff with the events that came after it
  rewrite_claim      rewrite a single failed claim from its cited events (verification's retry)
  make_distiller     the provider the config picks
"""

import os

from relay.common.events import Event, estimate_tokens
from relay.common.models import ClaimKind, DeadEnd, Decision, Finding, Handoff
from relay.local.config import Config
from relay.local.distill import prompts
from relay.local.distill.base import Distiller, DistillError, DistillRequest, Usage
from relay.local.parallel import run_all

HEADROOM = 0.8  # use at most 80% of the model's input limit (plan decision D11)
# A long session is distilled in pieces of at most this many tokens: the golden runs showed one
# 200k-token input loses most of its early and middle decisions.
CHUNK_TOKENS = 60_000

_MIN_INCREMENT_TOKENS = 4_000  # room left for new events even when the handoff so far is large

_LIST_FOR_KIND = {"decision": "decisions", "dead_end": "dead_ends", "finding": "findings"}
_GROWING_LISTS = ("files", "commands", "constraints", "gotchas", "references")  # merged by code, never rewritten


def make_distiller(config: Config) -> Distiller:
    """The configured provider. Its SDK is imported only when chosen."""
    if config.distiller_provider == "anthropic":
        from relay.local.distill.anthropic import AnthropicDistiller

        return AnthropicDistiller(_key("ANTHROPIC_API_KEY"), config.anthropic_model)
    from relay.local.distill.openai import OpenAIDistiller

    return OpenAIDistiller(_key("OPENAI_API_KEY"), config.openai_model)


def distill_session(events: list[Event], distiller: Distiller) -> tuple[Handoff, list[Usage]]:
    """The handoff for a whole session.

    A session too long for one call is read in parts. Each part is distilled on its own, all of
    them at the same time, and its claims stay as it wrote them: no call rewrites the parts'
    claims into one list, because that merge condensed them and lost specific facts (plan D31).
    Code joins the claims in session order and merges the lists that only grow. One last call
    writes the session-wide fields (title, goal, status, summary, next step, open tasks and
    questions) from the parts' own, so they describe the whole session (plan D37).
    """
    if not events:
        raise ValueError("no events to distill")
    budget = min(_budget(distiller, prompts.SESSION_SYSTEM), CHUNK_TOKENS)
    rendered = [prompts.render_event(e) for e in events]
    fits = sum(estimate_tokens(r) for r in rendered) <= budget
    pieces = [rendered] if fits else _chunks(rendered, budget - 100)  # 100 tokens for each part's note
    if len(pieces) == 1:
        usages: list[Usage] = []
        return _call(distiller, prompts.SESSION_SYSTEM, "\n\n".join(pieces[0]), usages), usages

    requests = [
        DistillRequest(
            system=prompts.SESSION_SYSTEM,
            user=prompts.PART_NOTE.format(part=n, parts=len(pieces)) + "\n\n" + "\n\n".join(piece),
        )
        for n, piece in enumerate(pieces, start=1)
    ]
    results = run_all([lambda request=request: distiller.distill(request) for request in requests])
    parts = [result.handoff for result in results]
    overview = distiller.distill(DistillRequest(system=prompts.OVERVIEW_SYSTEM, user=prompts.render_parts(parts)))

    lists = parts[0]
    for part in parts[1:]:
        lists = _carry_lists(lists, part)
    kept = {name: [claim for part in parts for claim in getattr(part, name)] for name in _LIST_FOR_KIND.values()}
    kept |= {name: getattr(lists, name) for name in _GROWING_LISTS}
    return overview.handoff.model_copy(update=kept), [result.usage for result in results] + [overview.usage]


def distill_increment(
    previous: Handoff, new_events: list[Event], distiller: Distiller
) -> tuple[Handoff, list[Usage]]:
    """Continue a handoff with the events that came after it (plan D19, D20).

    Returns a handoff whose decisions, dead ends and findings are only the NEW claims; the
    caller keeps the earlier, already verified ones. Its other fields describe the whole
    session: the model updates the summary, status and open items, and code merges the lists
    that only grow (files, commands, constraints, gotchas, references), so nothing recorded
    earlier is lost. A large batch of events is taken in pieces, each seeing the claims the
    earlier pieces added. The model is shown the handoff so far in short form
    (`prompts.render_so_far`), limited to half of a piece, so the events always have room.
    """
    if not new_events:
        raise ValueError("no new events to distill")
    usages: list[Usage] = []
    so_far = previous  # what the model is shown: earlier claims plus the ones added so far
    added: dict[str, list] = {name: [] for name in _LIST_FOR_KIND.values()}
    session_fields = previous

    rendered = [prompts.render_event(e) for e in new_events]
    room = min(_budget(distiller, prompts.INCREMENT_SYSTEM), CHUNK_TOKENS)
    taken = 0
    while taken < len(rendered):
        # Sized from the handoff as it stands now: earlier pieces may have added claims to it.
        # It is shown in short form and never takes more than half the piece (plan D34).
        shown = prompts.render_so_far(so_far, room // 2)
        budget = max(room - estimate_tokens(shown) - 200, _MIN_INCREMENT_TOKENS)
        chunk = _chunks(rendered[taken:], budget)[0]
        taken += len(chunk)
        user = f"Handoff so far:\n{shown}\n\nNew events:\n\n" + "\n\n".join(chunk)
        update = _call(distiller, prompts.INCREMENT_SYSTEM, user, usages)
        session_fields = _carry_lists(session_fields, update)
        for name in added:
            added[name] += getattr(update, name)
        so_far = session_fields.model_copy(update={name: getattr(previous, name) + added[name] for name in added})
    return session_fields.model_copy(update=added), usages


def rewrite_claim(
    kind: ClaimKind, claim: Decision | DeadEnd | Finding, cited: list[Event], distiller: Distiller
) -> tuple[Decision | DeadEnd | Finding | None, Usage]:
    list_name = _LIST_FOR_KIND[kind]
    user = (
        f"Claim ({kind}):\n{claim.model_dump_json()}\n\n"
        f"Its cited events:\n\n{prompts.render_events(cited)}"
    )
    usages: list[Usage] = []
    handoff = _call(distiller, prompts.REWRITE_SYSTEM.format(list_name=list_name), user, usages)
    items = getattr(handoff, list_name)
    return (items[0] if items else None), usages[0]


# --- private -------------------------------------------------------------------

def _key(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise DistillError(f"{name} is not set")
    return value


def _budget(distiller: Distiller, system: str) -> int:
    return int(distiller.max_input_tokens * HEADROOM) - estimate_tokens(system)


def _call(distiller: Distiller, system: str, user: str, usages: list[Usage]) -> Handoff:
    result = distiller.distill(DistillRequest(system=system, user=user))
    usages.append(result.usage)
    return result.handoff


def _chunks(rendered: list[str], budget: int) -> list[list[str]]:
    """Consecutive groups of events that each fit the budget. Events never split across chunks;
    one event too large for any chunk is cut to fit on its own."""
    chunks: list[list[str]] = []
    current: list[str] = []
    used = 0
    for text in rendered:
        size = estimate_tokens(text)
        if size > budget:
            text = text[: budget * 3 - 40] + "\n[... cut to fit ...]"
            size = estimate_tokens(text)
        if current and used + size > budget:
            chunks.append(current)
            current, used = [], 0
        current.append(text)
        used += size
    if current:
        chunks.append(current)
    return chunks


def _carry_lists(earlier: Handoff, update: Handoff) -> Handoff:
    """The update's session-wide fields, with the lists that only grow merged in code: an entry
    for the same file or command is replaced by the newer one, and nothing else is dropped."""
    def by_key(old: list, new: list, key) -> list:
        merged = {key(item): item for item in old} | {key(item): item for item in new}
        return list(merged.values())

    return update.model_copy(update={
        "files": by_key(earlier.files, update.files, lambda f: f.path),
        "commands": by_key(earlier.commands, update.commands, lambda c: c.command),
        "constraints": by_key(earlier.constraints, update.constraints, lambda x: x),
        "gotchas": by_key(earlier.gotchas, update.gotchas, lambda x: x),
        "references": by_key(earlier.references, update.references, lambda x: x),
    })
