"""Reads Codex rollout files into the common event format (spec §5.1).

Where they live: ~/.codex/sessions/YYYY/MM/DD/rollout-<timestamp>-<id>.jsonl

Shapes checked against real rollouts on 2026-12-01 (more than the spec lists):
  - session_meta: id, session_id, cwd, model_provider. A file can hold several
    (resumed or forked sessions); the first one describes the file, and its
    "id" matches the file name.
  - turn_context: model.
  - response_item payloads:
      message            roles user / assistant / developer. Developer messages are
                         instructions, not conversation, and are skipped. User messages
                         also carry injected context (environment, AGENTS.md, browser
                         tabs); newer files label each item in
                         internal_chat_message_metadata_passthrough.content_item_kinds,
                         and only "user.text" items are kept. Older files have no labels,
                         so items that start with a known injected tag are skipped.
      reasoning          usually only encrypted_content (skipped); a readable summary when present.
      custom_tool_call   name + free-text input. The coding tool is "exec"; file edits
                         happen inside it as apply_patch, so a call whose input holds a
                         patch becomes a file_edit. A patch that touches several files
                         becomes one file_edit per file, each with its own path, so a
                         sensitive file inside a larger patch is dropped like any other.
      custom_tool_call_output   output is a string or a list of {type, text} items.
      function_call / function_call_output   name + JSON arguments, string output.
  - event_msg, compacted, token_usage_record and the rest are bookkeeping and are skipped.
  - Older rollouts send injected context as unlabeled user text (checked 2026-12-06):
    "# AGENTS.md instructions ..." is skipped, and from "# Context from my IDE setup:" or
    "# Files mentioned by the user:" only the part under "## My request...:" is kept.
  - Sessions whose session_meta.source names a subagent (the approval reviewer, "guardian")
    are Codex's own, so find() leaves them out.
  - Rollouts older than about a week are compressed to .jsonl.zst; both forms are read.
"""

import re
from pathlib import Path

from relay.common.events import CapturedSession
from relay.local.adapters.base import (
    EventLog,
    SessionCandidate,
    first_line,
    modified_at,
    parse_time,
    read_jsonl,
)

_PATCH_FILE = re.compile(r"^\*\*\* (?:Add|Update|Delete) File: (.+)$", re.MULTILINE)
_PATCH_END = re.compile(r"^\*\*\* End Patch", re.MULTILINE)
_REQUEST_HEADING = re.compile(r"^## My request[^\n]*:[ \t]*\n", re.MULTILINE)
_CONTEXT_WRAPPERS = ("# Context from my IDE setup:", "# Files mentioned by the user:")
_ROLLOUT_GLOBS = ("rollout-*.jsonl", "rollout-*.jsonl.zst")
_INJECTED_TAGS = re.compile(
    r"^\s*<(environment_context|user_instructions|turn_aborted|external_browser_tabs|"
    r"ide_opened_file|ide_selection|artifact-view-context|system-reminder)\b"
)


class CodexAdapter:
    tool = "codex"

    def __init__(self, root: Path | None = None):
        self.root = root or Path.home() / ".codex" / "sessions"

    def find(self, cwd: Path) -> list[SessionCandidate]:
        wanted = cwd.resolve()
        found = []
        for transcript in (t for pattern in _ROLLOUT_GLOBS for t in self.root.rglob(pattern)):
            candidate = _candidate(transcript, wanted)
            if candidate is not None:
                found.append(candidate)
        return sorted(found, key=lambda c: c.modified_at, reverse=True)

    def read(self, transcript: Path) -> CapturedSession:
        lines = list(read_jsonl(transcript))
        meta = _first_meta(lines)
        cwd = meta.get("cwd")
        log = EventLog(Path(cwd) if isinstance(cwd, str) else None)
        calls: dict[str, tuple[str, str | None]] = {}  # call_id -> (tool name, path)

        for line in lines:
            when = parse_time(line.get("timestamp"))
            payload = line.get("payload") or {}
            if line.get("type") == "turn_context":
                log.saw_model(payload.get("model"))
            elif line.get("type") == "response_item":
                _add_item(log, calls, payload, when)

        session_id = meta.get("id") or meta.get("session_id") or transcript.stem
        return log.finish("codex", str(session_id), transcript)


def _add_item(log: EventLog, calls: dict, item: dict, when) -> None:
    kind = item.get("type")
    if kind == "message":
        role = item.get("role")
        if role == "user":
            for text in _user_texts(item):
                log.add("user_message", when, text)
        elif role == "assistant":
            for part in item.get("content") or []:
                log.add("assistant_message", when, part.get("text") or "")
    elif kind == "reasoning":
        summary = "\n".join(s.get("text", "") for s in item.get("summary") or [] if isinstance(s, dict))
        log.add("reasoning", when, summary)
    elif kind in ("custom_tool_call", "function_call"):
        name = item.get("name") or "tool"
        body = item.get("input") if kind == "custom_tool_call" else item.get("arguments")
        body = body if isinstance(body, str) else ""
        patched = _PATCH_FILE.findall(body)
        path = patched[0].strip() if patched else None
        calls[item.get("call_id")] = (name, path)
        if len(patched) > 1:
            for file_path, section in _patch_sections(body):
                log.add("file_edit", when, f"{name} {section}", tool_name=name,
                        call_id=item.get("call_id"), path=file_path)
            return
        log.add(
            "file_edit" if patched else "tool_call",
            when,
            f"{name} {body}",
            tool_name=name,
            call_id=item.get("call_id"),
            path=path,
        )
    elif kind in ("custom_tool_call_output", "function_call_output"):
        call_id = item.get("call_id")
        name, path = calls.get(call_id, (None, None))
        log.add("tool_result", when, _output_text(item.get("output")), tool_name=name, call_id=call_id, path=path)


def _patch_sections(body: str) -> list[tuple[str, str]]:
    """(path, text) for each file in a patch: its header line up to the next file or the end."""
    headers = list(_PATCH_FILE.finditer(body))
    sections = []
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(body)
        text = _PATCH_END.split(body[header.start():end])[0]
        sections.append((header.group(1).strip(), text.rstrip("\n")))
    return sections


def _user_texts(item: dict) -> list[str]:
    content = item.get("content") or []
    labels = ((item.get("internal_chat_message_metadata_passthrough") or {}).get("content_item_kinds")) or []
    texts = []
    for index, part in enumerate(content):
        if not isinstance(part, dict) or not isinstance(part.get("text"), str):
            continue  # images and other non-text items
        label = labels[index] if index < len(labels) else None
        if label is not None and label != "user.text":
            continue
        if label is None and _INJECTED_TAGS.match(part["text"]):
            continue
        words = _users_words(part["text"])
        if words:
            texts.append(words)
    return texts


def _users_words(text: str) -> str | None:
    """The part of a user item the person typed: None for injected instructions, and only the
    request under "## My request...:" when the item wraps it in IDE or file context."""
    stripped = text.lstrip()
    if stripped.startswith("# AGENTS.md instructions"):
        return None
    if stripped.startswith(_CONTEXT_WRAPPERS):
        headings = list(_REQUEST_HEADING.finditer(text))
        return text[headings[-1].end():].strip() or None if headings else None
    return text


def _output_text(output: object) -> str:
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        return "\n".join(o.get("text", "") for o in output if isinstance(o, dict))
    return ""


def _first_meta(lines: list[dict]) -> dict:
    return next((line.get("payload") or {} for line in lines if line.get("type") == "session_meta"), {})


def _candidate(transcript: Path, wanted_cwd: Path) -> SessionCandidate | None:
    meta = None
    first_message = ""
    for line in read_jsonl(transcript):
        if meta is None:
            if line.get("type") != "session_meta":
                continue
            meta = line.get("payload") or {}
            cwd = meta.get("cwd")
            if not isinstance(cwd, str) or Path(cwd).resolve() != wanted_cwd:
                return None
            if isinstance(meta.get("source"), dict) and "subagent" in meta["source"]:
                return None  # Codex's own reviewer or helper session, not the user's
            continue
        payload = line.get("payload") or {}
        if line.get("type") == "response_item" and payload.get("type") == "message" and payload.get("role") == "user":
            texts = _user_texts(payload)
            if texts:
                first_message = texts[0]
                break
    if meta is None:
        return None
    return SessionCandidate(
        tool="codex",
        session_id=str(meta.get("id") or meta.get("session_id") or transcript.stem),
        transcript_path=transcript,
        started_at=parse_time(meta.get("timestamp")) or modified_at(transcript),
        modified_at=modified_at(transcript),
        first_user_message=first_line(first_message),
    )
