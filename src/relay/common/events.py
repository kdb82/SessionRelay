"""The common event format every transcript is converted into (spec §5.1)."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from relay.common.models import RepoInfo, SourceInfo

EventKind = Literal[
    "user_message",
    "assistant_message",
    "reasoning",
    "tool_call",
    "tool_result",
    "file_edit",
]


class Event(BaseModel):
    id: str  # "e0001", "e0002", ... in transcript order
    kind: EventKind
    timestamp: datetime
    text: str
    tool_name: str | None = None
    call_id: str | None = None  # links a tool_result to its tool_call
    path: str | None = None  # file read or edited; relative to the repo root when inside it


class CapturedSession(BaseModel):
    """Everything an adapter reads from one transcript."""

    events: list[Event]
    repo: RepoInfo
    source: SourceInfo
    repo_root: str | None  # local only: used to relativize paths, never published


def estimate_tokens(text: str) -> int:
    """Rough token count (plan decision D11). Good enough for budgeting requests."""
    return len(text) // 3
