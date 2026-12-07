"""The Adapter interface, and helpers both adapters share.

An adapter knows one tool's transcript format. It does two things:
  find(cwd)   -> the tool's transcripts for a working folder, newest first
  read(path)  -> one transcript as a CapturedSession in the common event format
"""

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from relay.common.events import CapturedSession, Event, EventKind
from relay.common.models import RepoInfo, SourceInfo, Tool
from relay.local.git import RepoSnapshot, read_repo

FIRST_MESSAGE_CHARS = 120


class SessionCandidate(BaseModel):
    tool: Tool
    session_id: str
    transcript_path: Path
    started_at: datetime
    modified_at: datetime
    first_user_message: str  # cut to FIRST_MESSAGE_CHARS, to help a person tell sessions apart


class Adapter(Protocol):
    tool: Tool

    def find(self, cwd: Path) -> list[SessionCandidate]: ...

    def read(self, transcript: Path) -> CapturedSession: ...


def get_adapter(tool: Tool) -> Adapter:
    # Imported here so base.py has no import cycle with the adapters that use its helpers.
    if tool == "claude_code":
        from relay.local.adapters.claude_code import ClaudeCodeAdapter

        return ClaudeCodeAdapter()
    if tool == "codex":
        from relay.local.adapters.codex import CodexAdapter

        return CodexAdapter()
    raise ValueError(f"unknown tool: {tool}")


# --- helpers for adapter implementations (not used outside this package) ---------

def read_jsonl(path: Path) -> Iterator[dict]:
    """Yield each JSON object line. Lines that don't parse are skipped, which
    covers a transcript still being written (its last line cut off). A ".zst"
    file is decompressed first (Codex compresses rollouts older than about a week); a
    damaged one yields the lines before the damage and then stops."""
    if path.suffix == ".zst":
        import io

        import zstandard

        try:
            with path.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as reader:
                yield from _json_objects(io.TextIOWrapper(reader, encoding="utf-8", errors="replace"))
        except (zstandard.ZstdError, EOFError):
            pass  # a damaged or half-written file: keep the lines read so far
        return
    with path.open(encoding="utf-8", errors="replace") as f:
        yield from _json_objects(f)


def _json_objects(lines) -> Iterator[dict]:
    for line in lines:
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            yield value


def parse_time(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def modified_at(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)


def first_line(text: str) -> str:
    return " ".join(text.split())[:FIRST_MESSAGE_CHARS]


class EventLog:
    """Collects events in order, numbering them e0001, e0002, ... and storing
    file paths relative to the repo root when the file is inside it."""

    def __init__(self, cwd: Path | None):
        self.cwd = cwd
        self.repo = read_repo(cwd) if cwd is not None else _no_repo()
        self.events: list[Event] = []
        self.models: list[str] = []
        self._first_time: datetime | None = None
        self._last_time: datetime | None = None

    def add(
        self,
        kind: EventKind,
        timestamp: datetime | None,
        text: str,
        *,
        tool_name: str | None = None,
        call_id: str | None = None,
        path: str | None = None,
    ) -> None:
        if not text.strip():
            return
        when = timestamp or self._last_time or datetime.now(UTC)
        self.saw_time(when)
        self.events.append(Event(
            id=f"e{len(self.events) + 1:04d}",
            kind=kind,
            timestamp=when,
            text=text,
            tool_name=tool_name,
            call_id=call_id,
            path=self.relative(path) if path else None,
        ))

    def saw_time(self, when: datetime | None) -> None:
        if when is None:
            return
        self._first_time = min(self._first_time or when, when)
        self._last_time = max(self._last_time or when, when)

    def saw_model(self, model: object) -> None:
        if isinstance(model, str) and model and not model.startswith("<") and model not in self.models:
            self.models.append(model)  # "<synthetic>" and similar are placeholders, not models

    def relative(self, path: str) -> str:
        """A path relative to the repo root when it is inside the repo, else unchanged."""
        candidate = Path(path)
        if not candidate.is_absolute() and self.cwd is not None:
            candidate = self.cwd / candidate
        root = self.repo.root
        if root is not None:
            try:
                return candidate.resolve().relative_to(root).as_posix()
            except ValueError:
                pass
        return path

    def finish(self, tool: Tool, session_id: str, transcript: Path) -> CapturedSession:
        fallback = modified_at(transcript)
        repo = self.repo
        return CapturedSession(
            events=self.events,
            repo=repo.info,
            source=SourceInfo(
                tool=tool,
                session_id=session_id,
                models=self.models,
                author=repo.author,
                started_at=self._first_time or fallback,
                ended_at=self._last_time or fallback,
            ),
            repo_root=str(repo.root) if repo.root else None,
        )


def _no_repo() -> RepoSnapshot:
    info = RepoInfo(remote=None, branch=None, commit=None, captured_at=datetime.now(UTC))
    return RepoSnapshot(info=info, root=None, author=None)
