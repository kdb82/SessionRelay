"""Reads Claude Code transcripts into the common event format (spec §5.1).

Where they live: ~/.claude/projects/<cwd with non-alphanumerics as "-">/<session-id>.jsonl

Shapes checked against real transcripts on 2026-12-01:
  - Conversation lines have type "user" or "assistant" and a "message".
    Every other line type (queue-operation, file-history-snapshot, api-request,
    attachment, ...) is bookkeeping and is skipped.
  - message.content is either a plain string or a list of blocks:
    text, thinking, tool_use (assistant) and text, tool_result (user).
  - tool_result content is a string or a list of blocks; only text blocks are kept.
  - thinking text is often empty (the model's reasoning is hidden by default); empty blocks are skipped.
  - Lines with isSidechain (subagents, plan decision D5) or isMeta (injected
    context such as skill text, not something the user typed) are skipped.
  - Other user lines the person didn't type are not user messages either (checked 2026-12-06):
    compaction summaries (isCompactSummary), task notifications and other agents' notes
    (origin.kind "task-notification" or "peer"; any other kind is kept), slash commands, their output and interruptions (rowSource "local", "harness" or
    "recorded"). Older transcripts lack those fields, so text that starts with one of the
    tool's own tags (<task-notification>, <command-name>, <system-reminder>, ...) is skipped
    too. Tool results on such a line are still read.
"""

import json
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

FILE_EDIT_TOOLS = {"Edit", "MultiEdit", "Write", "NotebookEdit"}
_PATH_KEYS = ("file_path", "notebook_path", "path")
_INJECTED_ROWS = {"local", "harness", "recorded"}
_INJECTED_ORIGINS = {"task-notification", "peer"}  # the kinds seen in real transcripts; unknown kinds are kept
_INJECTED_TEXT = re.compile(
    r"^\s*(?:<(?:task-notification|command-name|command-message|command-args|local-command-stdout|"
    r"local-command-stderr|local-command-caveat|system-reminder)\b|\[Request interrupted)"
)


class ClaudeCodeAdapter:
    tool = "claude_code"

    def __init__(self, root: Path | None = None):
        self.root = root or Path.home() / ".claude" / "projects"

    def find(self, cwd: Path) -> list[SessionCandidate]:
        wanted = cwd.resolve()
        found = []
        for folder in _project_folders(self.root, cwd):
            for transcript in folder.glob("*.jsonl"):
                candidate = _candidate(transcript, wanted)
                if candidate is not None:
                    found.append(candidate)
        return sorted(found, key=lambda c: c.modified_at, reverse=True)

    def read(self, transcript: Path) -> CapturedSession:
        lines = [line for line in read_jsonl(transcript) if _is_conversation(line)]
        cwd = next((line["cwd"] for line in lines if isinstance(line.get("cwd"), str)), None)
        log = EventLog(Path(cwd) if cwd else None)
        calls: dict[str, tuple[str, str | None]] = {}  # tool_use id -> (tool name, path)

        for line in lines:
            when = parse_time(line.get("timestamp"))
            message = line.get("message") or {}
            role = line["type"]
            if role == "assistant":
                log.saw_model(message.get("model"))
            content = message.get("content")
            injected = role == "user" and _injected(line)
            if isinstance(content, str):
                if not (injected or _typed_by_tool(role, content)):
                    log.add("user_message" if role == "user" else "assistant_message", when, content)
                continue
            for block in content if isinstance(content, list) else []:
                if injected and block.get("type") != "tool_result":
                    continue
                _add_block(log, calls, role, block, when)

        return log.finish("claude_code", transcript.stem, transcript)


def _add_block(log: EventLog, calls: dict, role: str, block: dict, when) -> None:
    kind = block.get("type")
    if kind == "text":
        text = block.get("text") or ""
        if not _typed_by_tool(role, text):
            log.add("user_message" if role == "user" else "assistant_message", when, text)
    elif kind == "thinking":
        log.add("reasoning", when, block.get("thinking") or "")
    elif kind == "tool_use":
        name = block.get("name") or "tool"
        tool_input = block.get("input") or {}
        path = next((tool_input[k] for k in _PATH_KEYS if isinstance(tool_input.get(k), str)), None)
        calls[block.get("id")] = (name, path)
        log.add(
            "file_edit" if name in FILE_EDIT_TOOLS else "tool_call",
            when,
            f"{name} {json.dumps(tool_input, ensure_ascii=False)}",
            tool_name=name,
            call_id=block.get("id"),
            path=path,
        )
    elif kind == "tool_result":
        call_id = block.get("tool_use_id")
        name, path = calls.get(call_id, (None, None))
        text = _result_text(block.get("content"))
        if block.get("is_error"):
            text = f"[error] {text}"
        log.add("tool_result", when, text, tool_name=name, call_id=call_id, path=path)


def _result_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return ""


def _is_conversation(line: dict) -> bool:
    return (
        line.get("type") in ("user", "assistant")
        and not line.get("isSidechain")
        and not line.get("isMeta")
    )


def _injected(line: dict) -> bool:
    """A user line the person didn't type, going by the line's own metadata."""
    origin = line.get("origin")
    if isinstance(origin, dict) and origin.get("kind") in _INJECTED_ORIGINS:
        return True
    return line.get("rowSource") in _INJECTED_ROWS or bool(line.get("isCompactSummary"))


def _typed_by_tool(role: str, text: str) -> bool:
    """User text that is the tool's own markup (for transcripts too old to carry metadata)."""
    return role == "user" and bool(_INJECTED_TEXT.match(text))


def _project_folders(root: Path, cwd: Path) -> list[Path]:
    """Folder names for cwd. Claude Code replaces "/" (and other non-alphanumerics) with "-"."""
    names = {re.sub(r"[^a-zA-Z0-9]", "-", str(cwd)), str(cwd).replace("/", "-")}
    return [root / name for name in names if (root / name).is_dir()]


def _candidate(transcript: Path, wanted_cwd: Path) -> SessionCandidate | None:
    started = None
    first_message = None
    for line in read_jsonl(transcript):
        if not _is_conversation(line):
            continue
        if started is None:
            recorded = line.get("cwd")
            if not isinstance(recorded, str) or Path(recorded).resolve() != wanted_cwd:
                return None
            started = parse_time(line.get("timestamp"))
        content = (line.get("message") or {}).get("content")
        if line["type"] != "user" or _injected(line):
            continue
        if isinstance(content, str) and content.strip() and not _typed_by_tool("user", content):
            first_message = content
            break
        if isinstance(content, list):
            text = next((b.get("text") for b in content if isinstance(b, dict) and b.get("type") == "text"
                         and not _typed_by_tool("user", b.get("text") or "")), None)
            if text:
                first_message = text
                break
    if started is None:
        return None
    return SessionCandidate(
        tool="claude_code",
        session_id=transcript.stem,
        transcript_path=transcript,
        started_at=started,
        modified_at=modified_at(transcript),
        first_user_message=first_line(first_message or ""),
    )
