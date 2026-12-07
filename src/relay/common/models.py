"""The handoff schema (spec §6) and the record that wraps it.

`Handoff` is what the distiller writes, so it uses only what both providers'
structured output accepts: strings, lists, enums and nested objects, with
optional values written as `X | None`. Everything else here is written by code.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

SCHEMA_VERSION = 1

Tool = Literal["claude_code", "codex"]
ClaimKind = Literal["decision", "dead_end", "finding"]


# --- Written by the distiller -------------------------------------------------

class Decision(BaseModel):
    what: str
    why: str
    evidence: list[str]  # event IDs


class DeadEnd(BaseModel):
    approach: str
    why_dropped: str
    evidence: list[str]


class Finding(BaseModel):
    fact: str
    evidence: list[str]


class OpenTask(BaseModel):
    task: str
    blocked_by: str | None


class FileTouched(BaseModel):
    path: str  # relative to repo root
    change: Literal["created", "edited", "deleted", "read"]
    role: str


class CommandRun(BaseModel):
    command: str
    purpose: str
    outcome: str


class Handoff(BaseModel):
    title: str
    goal: str
    status: Literal["in_progress", "blocked", "done", "abandoned"]
    summary: str
    decisions: list[Decision]
    dead_ends: list[DeadEnd]
    findings: list[Finding]
    open_tasks: list[OpenTask]
    next_step: str | None
    open_questions: list[str]
    constraints: list[str]
    files: list[FileTouched]
    commands: list[CommandRun]
    gotchas: list[str]
    references: list[str]


# --- Written by code ------------------------------------------------------------

class RepoInfo(BaseModel):
    remote: str | None  # normalized, e.g. "github.com/owner/name", never with credentials
    branch: str | None
    commit: str | None
    captured_at: datetime


class SourceInfo(BaseModel):
    tool: Tool
    session_id: str
    models: list[str]
    author: str | None
    started_at: datetime
    ended_at: datetime


class UnverifiedClaim(BaseModel):
    """A claim kept out of the verified handoff, and why. `citation` and `support`: it still failed
    verification after one rewrite (spec §5.5, Option C). `replaced` (a decision) and `outdated`
    (a dead end or finding): its evidence supported it, but a later event overturned it (plan D33)."""

    kind: ClaimKind
    claim: Decision | DeadEnd | Finding
    reason: Literal["citation", "support", "replaced", "outdated"]
    support: float | None  # Jev's support probability, when the support check ran


class HandoffRecord(BaseModel):
    schema_version: int
    handoff: Handoff  # verified claims only
    unverified: list[UnverifiedClaim]
    claim_confidence: dict[str, float]  # claim_key(...) -> support probability
    repo: RepoInfo
    source: SourceInfo
    distiller: str  # "openai:<model>" or "anthropic:<model>"
    capture_version: int  # increments on each re-capture of the same session
    usage: dict  # tokens per pipeline stage
    owner_relay_id: str  # plan decision D1 (spec §9)
    diagnostics: list[str]  # plan decision D1, e.g. decisions removed as replaced


class SearchResult(BaseModel):
    """One line of search output: enough to decide whether to fetch the handoff."""

    id: str
    title: str
    goal: str
    status: str
    summary_line: str
    author: str | None
    date: datetime
    score: float | None  # None when the search had no query text


def claim_key(kind: ClaimKind, index: int) -> str:
    """Stable key for a claim in `claim_confidence`, e.g. "dead_end:2"."""
    return f"{kind}:{index}"
