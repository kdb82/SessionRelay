"""Turning a session's events into one Handoff, whatever its length (spec §5.4).

  distill_session  one call when the events fit the model; otherwise one call per
                   chunk, then merge calls until one handoff is left
  rewrite_claim    rewrite a single failed claim from its cited events (verification's retry)
  make_distiller   the provider the config picks
"""

import json
import os

from relay.common.events import Event, estimate_tokens
from relay.common.models import ClaimKind, DeadEnd, Decision, Finding, Handoff
from relay.local.config import Config
from relay.local.distill import prompts
from relay.local.distill.base import Distiller, DistillError, DistillRequest, Usage

HEADROOM = 0.8  # use at most 80% of the model's input limit (plan decision D11)
# A long session is distilled in pieces of at most this many tokens and then merged: the golden
# runs showed one 200k-token input loses most of its early and middle decisions.
CHUNK_TOKENS = 60_000

_LIST_FOR_KIND = {"decision": "decisions", "dead_end": "dead_ends", "finding": "findings"}


def make_distiller(config: Config) -> Distiller:
    """The configured provider. Its SDK is imported only when chosen."""
    if config.distiller_provider == "anthropic":
        from relay.local.distill.anthropic import AnthropicDistiller

        return AnthropicDistiller(_key("ANTHROPIC_API_KEY"), config.anthropic_model)
    from relay.local.distill.openai import OpenAIDistiller

    return OpenAIDistiller(_key("OPENAI_API_KEY"), config.openai_model)


def distill_session(events: list[Event], distiller: Distiller) -> tuple[Handoff, list[Usage]]:
    if not events:
        raise ValueError("no events to distill")
    usages: list[Usage] = []
    budget = min(_budget(distiller, prompts.SESSION_SYSTEM), CHUNK_TOKENS)
    rendered = [prompts.render_event(e) for e in events]

    if sum(estimate_tokens(r) for r in rendered) <= budget:
        return _call(distiller, prompts.SESSION_SYSTEM, "\n\n".join(rendered), usages), usages

    chunks = _chunks(rendered, budget - 100)
    partials = [
        _call(
            distiller,
            prompts.SESSION_SYSTEM,
            prompts.CHUNK_NOTE.format(part=i + 1, total=len(chunks)) + "\n\n" + "\n\n".join(chunk),
            usages,
        )
        for i, chunk in enumerate(chunks)
    ]
    return _merge(partials, distiller, usages), usages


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


def _merge(partials: list[Handoff], distiller: Distiller, usages: list[Usage]) -> Handoff:
    """Merge partial handoffs in rounds until one is left, keeping session order."""
    budget = _budget(distiller, prompts.MERGE_SYSTEM) - 100
    while len(partials) > 1:
        groups = _chunks([_partial_json(i, p) for i, p in enumerate(partials)], budget)
        if len(groups) == len(partials) and len(groups) > 1:
            groups = [groups[i:i + 2] for i in range(0, len(groups), 2)]  # always make progress
            groups = [[text for chunk in pair for text in chunk] for pair in groups]
        partials = [
            _call(distiller, prompts.MERGE_SYSTEM, "Partial handoffs, in session order:\n\n" + "\n\n".join(g), usages)
            for g in groups
        ]
    return partials[0]


def _partial_json(index: int, handoff: Handoff) -> str:
    return f"Part {index + 1}:\n" + json.dumps(handoff.model_dump(mode="json"), ensure_ascii=False)
