"""Removing secrets before anything leaves the machine (spec §5.2) and the last
check before publishing (spec §5.6).

redact(events, judge, known)
  0. The user's home folder in any path becomes "~", so no username is shared.
  1. A tool result that read a sensitive file (.env, keys, credential files) is dropped whole.
  2. Known secret formats are replaced with [REDACTED:<kind>].
  3. Unclear tokens are sent to Jev as masked descriptions. Tokens Jev clears stay and
     go on the clearance list; everything else is redacted. If Jev fails, all of them
     are redacted: when unsure, redact.
  Jev's verdicts come back keyed by the token's SHA-256, never the token. A later capture
  of the same session passes them in as `known`, and those tokens are not asked about again.

redact_record(record, clearance)
  The distiller writes the handoff from redacted events, but it can still put together a
  value nobody judged, such as a file path joined from harmless pieces. Every unclear
  value in the record that Jev did not clear is replaced with a marker, with no Jev
  call: when unsure, redact. Known secret formats are left alone, so the final scan
  still stops them (plan D26).

  In both this and the final scan, a file path in the handoff's file list is judged one
  folder or file name at a time, so one unclear name costs only that name and a path of
  harmless names is published whole. A name is also clear if it is part of a path Jev
  cleared, since that path is published in the evidence anyway (plan D27).

final_scan(record, evidence, clearance)
  Reruns the rules over everything about to be published, with no Jev call. A hit
  passes only if Jev cleared that exact token, or it is a value code wrote (commit
  hash, session ID, relay ID). Any other hit, or a home folder left in a path, blocks
  the publish.
"""

import hashlib
import re
from typing import Any

from pydantic import BaseModel

from relay.common.events import Event
from relay.common.models import HandoffRecord
from relay.local.jev import JevError
from relay.local.judge import SECRET_CLEAR_BELOW, Judge, MaskedCandidate
from relay.local.redaction.rules import Hit, find_hits, has_home, hide_home, is_sensitive_path, mask, redaction_marker

_CONTEXT_CHARS = 200
_WORD = re.compile(r"[^\s\"'`<>|;&()]+")
_LINE_PATH = re.compile(r"^([^\s:]+):")
_FILE_PATH_FIELD = re.compile(r"record\.handoff\.files\[\d+\]\.path")


class RedactionResult(BaseModel):
    events: list[Event]
    clearance: frozenset[str]  # exact tokens Jev cleared; kept in memory, never sent anywhere
    verdicts: dict[str, bool] = {}  # sha256(token) -> cleared, for every token Jev has judged


def redact(events: list[Event], judge: Judge, known: dict[str, bool] | None = None) -> RedactionResult:
    events = [_hide_home(e) for e in events]
    events = _drop_sensitive_file_contents(events)
    # Both an event's text and its file path are checked: either can end up published.
    found = [(event, {field: find_hits(value) for field, value in _fields(event).items()}) for event in events]

    unclear: dict[str, MaskedCandidate] = {}
    for event, hits_by_field in found:
        for field, hits in hits_by_field.items():
            value = _fields(event)[field]
            for hit in hits:
                token = value[hit.start:hit.end]
                if not hit.certain and token not in unclear:
                    unclear[token] = MaskedCandidate(description=mask(token), context=_masked_context(value, hits, hit))

    verdicts = dict(known or {})
    to_ask = {token: candidate for token, candidate in unclear.items() if _digest(token) not in verdicts}
    if to_ask:
        try:
            probabilities = judge.secret_probabilities(list(to_ask.values()))
            verdicts |= {_digest(token): p < SECRET_CLEAR_BELOW for token, p in zip(to_ask, probabilities)}
        except JevError:
            pass  # no verdict: when unsure, redact (and ask again next time)
    cleared = {token for token in unclear if verdicts.get(_digest(token))}

    redacted = [
        event.model_copy(update={
            field: _replace(_fields(event)[field], hits, cleared) for field, hits in hits_by_field.items() if hits
        })
        for event, hits_by_field in found
    ]
    return RedactionResult(events=redacted, clearance=frozenset(cleared), verdicts=verdicts)


def redact_record(record: HandoffRecord, clearance: frozenset[str]) -> tuple[HandoffRecord, list[str]]:
    """The record with its uncleared unclear values replaced, and the name of each field changed."""
    allowed = _allowed(record, clearance)
    changed: list[str] = []

    def clean(value: Any, path: str) -> Any:
        if isinstance(value, dict):
            return {key: clean(item, f"{path}.{key}") for key, item in value.items()}
        if isinstance(value, list):
            return [clean(item, f"{path}[{index}]") for index, item in enumerate(value)]
        if not isinstance(value, str):
            return value
        unclear = [h for h in _unjudged(path, value, allowed) if not h.certain]
        if not unclear:
            return value
        changed.append(path)
        return _replace(value, unclear, set())

    cleaned = clean(record.model_dump(mode="json"), "record")
    return HandoffRecord.model_validate(cleaned), changed


def final_scan(record: HandoffRecord, evidence: list[Event], clearance: frozenset[str]) -> list[str]:
    allowed = _allowed(record, clearance)
    reasons: list[str] = []
    for field, text in _strings(record.model_dump(mode="json"), "record"):
        reasons += _problems(field, text, allowed)
    for event in evidence:
        reasons += _problems(f"evidence.{event.id}.text", event.text, allowed)
        if event.path:
            reasons += _problems(f"evidence.{event.id}.path", event.path, allowed)
    return reasons


# --- private -------------------------------------------------------------------

def _allowed(record: HandoffRecord, clearance: frozenset[str]) -> set[str]:
    """Values that may be published as they are: what Jev cleared, and what code wrote."""
    return set(clearance) | {
        value for value in (record.repo.commit, record.source.session_id, record.owner_relay_id) if value
    }


def _unjudged(field: str, text: str, allowed: set[str]) -> list[Hit]:
    """The hits in a value about to be published that nothing allows."""
    hits = find_hits(text)
    if _FILE_PATH_FIELD.fullmatch(field):
        # Known formats are still looked for across the whole path; only unclear values go name by name.
        hits = [h for h in hits if h.certain] + _unclear_names(text)
        allowed = allowed | {name for value in allowed for name in value.split("/")}
    return [h for h in hits if text[h.start:h.end] not in allowed]


def _unclear_names(path: str) -> list[Hit]:
    """The unclear hits inside each folder or file name of a path, placed where they are in the path."""
    hits, start = [], 0
    for name in path.split("/"):
        hits += [h.model_copy(update={"start": h.start + start, "end": h.end + start})
                 for h in find_hits(name) if not h.certain]
        start += len(name) + 1
    return hits


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _hide_home(event: Event) -> Event:
    return event.model_copy(update={"text": hide_home(event.text), "path": hide_home(event.path) if event.path else None})


def _fields(event: Event) -> dict[str, str]:
    return {"text": event.text, "path": event.path} if event.path else {"text": event.text}


def _drop_sensitive_file_contents(events: list[Event]) -> list[Event]:
    """Drop every call, edit and result that names a sensitive file, and every search-result
    line that comes from one. A call can arrive as several events (a multi-file patch is one
    file_edit per file), so a result is dropped if any event of its call named one."""
    sensitive_calls = {
        e.call_id for e in events
        if e.call_id and e.kind in ("tool_call", "file_edit") and _touches_sensitive_file(e)
    }
    out = []
    for event in events:
        if event.kind in ("tool_call", "file_edit"):
            sensitive = _touches_sensitive_file(event)
        elif event.kind == "tool_result":
            sensitive = (event.path is not None and is_sensitive_path(event.path)) or event.call_id in sensitive_calls
        else:
            sensitive = False
        if sensitive:
            event = event.model_copy(update={"text": redaction_marker("sensitive_file")})
        elif event.kind == "tool_result":
            event = event.model_copy(update={"text": _drop_sensitive_lines(event.text)})
        out.append(event)
    return out


def _drop_sensitive_lines(text: str) -> str:
    """Search output names each match's file at the start of its line ("path:line:text")."""
    lines = text.split("\n")
    for index, line in enumerate(lines):
        match = _LINE_PATH.match(line)
        if match and is_sensitive_path(match.group(1)):
            lines[index] = redaction_marker("sensitive_file")
    return "\n".join(lines)


def _touches_sensitive_file(call: Event) -> bool:
    if call.path is not None and is_sensitive_path(call.path):
        return True
    return any(is_sensitive_path(word) for word in _WORD.findall(call.text))


def _masked_context(text: str, hits: list[Hit], target: Hit) -> str:
    """The text around one hit, with every hit in it replaced so no raw value shows."""
    start = max(0, target.start - _CONTEXT_CHARS)
    end = min(len(text), target.end + _CONTEXT_CHARS)
    pieces, position = [], start
    for hit in hits:
        if hit.end <= start or hit.start >= end:
            continue
        pieces.append(text[position:max(position, hit.start)])
        token = text[hit.start:hit.end]
        pieces.append(redaction_marker(hit.kind) if hit.certain else mask(token))
        position = hit.end
    pieces.append(text[position:end])
    return "".join(pieces)


def _replace(text: str, hits: list[Hit], cleared: set[str]) -> str:
    pieces, position = [], 0
    for hit in hits:
        token = text[hit.start:hit.end]
        if not hit.certain and token in cleared:
            continue
        pieces.append(text[position:hit.start])
        pieces.append(redaction_marker(hit.kind))
        position = hit.end
    pieces.append(text[position:])
    return "".join(pieces)


def _strings(value: Any, path: str):
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _strings(item, f"{path}[{index}]")


def _problems(field: str, text: str, allowed: set[str]) -> list[str]:
    # Names the field and the kind, never the value.
    reasons = [f"{field}: {hit.kind}" for hit in _unjudged(field, text, allowed)]
    if has_home(text):
        reasons.append(f"{field}: home_path")
    return reasons
