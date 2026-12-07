"""The local relay's state: <home>/state.sqlite and <home>/relay_id (spec §7, §9).

All SQLite access in the local relay goes through SessionStore. It keeps:
  - sessions: tool, transcript path, cwd and capture mode, keyed by session ID
  - captures: one row per capture attempt, with its status, failure reason,
    published handoff ID, and (when there is one) the verified record and its
    redacted evidence, so a local-only handoff can be published later, plus the
    pipeline's checkpoint, so the next capture can continue from this one
  - the relay ID: random, made once, marking which published handoffs this relay owns

Several processes use the store at once (the MCP server, hooks, background
captures), so every call opens its own short connection and the database runs
in WAL mode, which lets readers and a writer work at the same time.
"""

import secrets
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, TypeAdapter

from relay.common.events import Event
from relay.common.models import HandoffRecord, Tool
from relay.local.adapters.base import Adapter, SessionCandidate

Mode = Literal["manual", "auto"]
CaptureStatus = Literal["running", "done", "failed"]

RECENT = timedelta(minutes=30)  # plan decision D11: "changed recently" when resolving a session
_EVENTS = TypeAdapter(list[Event])

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id      TEXT PRIMARY KEY,
    tool            TEXT NOT NULL,
    transcript_path TEXT NOT NULL,
    cwd             TEXT NOT NULL,
    mode            TEXT NOT NULL DEFAULT 'manual'
);
CREATE TABLE IF NOT EXISTS captures (
    id            TEXT PRIMARY KEY,
    session_id    TEXT NOT NULL,
    version       INTEGER NOT NULL,
    local         INTEGER NOT NULL,
    status        TEXT NOT NULL,
    reason        TEXT,
    handoff_id    TEXT,
    record_json   TEXT,
    evidence_json TEXT,
    state_json    TEXT,
    UNIQUE (session_id, version)
);
"""


class Session(BaseModel):
    tool: Tool
    session_id: str
    transcript_path: Path
    cwd: Path
    mode: Mode


class Capture(BaseModel):
    id: str
    session_id: str
    version: int
    local: bool
    status: CaptureStatus
    reason: str | None
    handoff_id: str | None


class NoSessionFound(Exception):
    pass


class SessionStore:
    def __init__(self, home: Path):
        self.home = home
        home.mkdir(parents=True, exist_ok=True)
        self._db_path = home / "state.sqlite"
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(_SCHEMA)
            if not _has_state_column(db):  # a store from before checkpoints
                try:
                    db.execute("ALTER TABLE captures ADD COLUMN state_json TEXT")
                except sqlite3.OperationalError as error:
                    # The hook and the MCP server start together; the other one got there first.
                    if "duplicate column" not in str(error):
                        raise

    @property
    def relay_id(self) -> str:
        path = self.home / "relay_id"
        try:
            with path.open("x") as f:  # "x" fails if the file exists, so two processes can't both create it
                new_id = secrets.token_hex(16)
                f.write(new_id)
                return new_id
        except FileExistsError:
            return path.read_text().strip()

    # --- sessions -----------------------------------------------------------------

    def register(self, tool: Tool, session_id: str, transcript_path: Path, cwd: Path) -> Session:
        """Add a session, or refresh its paths. Never changes the mode of a known session."""
        with self._connect() as db:
            db.execute(
                """INSERT INTO sessions (session_id, tool, transcript_path, cwd) VALUES (?, ?, ?, ?)
                   ON CONFLICT (session_id) DO UPDATE SET
                       transcript_path = excluded.transcript_path, cwd = excluded.cwd""",
                (session_id, tool, str(transcript_path), str(cwd)),
            )
        session = self.get(session_id)
        assert session is not None
        return session

    def get(self, session_id: str) -> Session | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        return Session(**row) if row else None

    def resolve(
        self, tool: Tool, cwd: Path, session_id: str | None, adapter: Adapter, now: datetime
    ) -> Session | list[SessionCandidate]:
        """Work out which session a tool call means (spec §7).

        With an ID: the registered session, or the adapter's transcript with that ID.
        Without one: the only transcript for cwd that changed in the last 30 minutes.
        Several recent ones: the candidates, for the agent to choose from.
        Raises NoSessionFound when nothing matches.
        """
        if session_id is not None:
            known = self.get(session_id)
            if known is not None:
                return known
            match = next((c for c in adapter.find(cwd) if c.session_id == session_id), None)
            if match is None:
                raise NoSessionFound(f"no {tool} session {session_id} for {cwd}")
            return self.register(tool, match.session_id, match.transcript_path, cwd)

        recent = [c for c in adapter.find(cwd) if now - c.modified_at <= RECENT]
        if not recent:
            raise NoSessionFound(f"no {tool} session in {cwd} changed in the last 30 minutes")
        if len(recent) > 1:
            return recent
        return self.register(tool, recent[0].session_id, recent[0].transcript_path, cwd)

    def set_mode(self, session_id: str, mode: Mode) -> None:
        with self._connect() as db:
            db.execute("UPDATE sessions SET mode = ? WHERE session_id = ?", (mode, session_id))

    # --- captures -----------------------------------------------------------------

    def begin_capture(self, session_id: str, local: bool) -> Capture:
        capture_id = uuid.uuid4().hex
        with self._connect() as db:
            db.execute(
                """INSERT INTO captures (id, session_id, version, local, status)
                   SELECT ?, ?, COALESCE(MAX(version), 0) + 1, ?, 'running'
                   FROM captures WHERE session_id = ?""",
                (capture_id, session_id, int(local), session_id),
            )
        capture = self.get_capture(capture_id)
        assert capture is not None
        return capture

    def finish_capture(
        self,
        capture_id: str,
        status: CaptureStatus,
        *,
        reason: str | None = None,
        record: HandoffRecord | None = None,
        evidence: list[Event] | None = None,
        handoff_id: str | None = None,
        state: str | None = None,
    ) -> None:
        """`state` is the pipeline's checkpoint, kept as given: this store does not read it."""
        with self._connect() as db:
            db.execute(
                """UPDATE captures SET status = ?, reason = ?, handoff_id = ?,
                       record_json = ?, evidence_json = ?, state_json = ? WHERE id = ?""",
                (
                    status,
                    reason,
                    handoff_id,
                    record.model_dump_json() if record else None,
                    _EVENTS.dump_json(evidence).decode() if evidence is not None else None,
                    state,
                    capture_id,
                ),
            )

    def get_capture(self, capture_id: str) -> Capture | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM captures WHERE id = ?", (capture_id,)).fetchone()
        return _capture(row) if row else None

    def last_capture(self, session_id: str) -> Capture | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM captures WHERE session_id = ? ORDER BY version DESC LIMIT 1", (session_id,)
            ).fetchone()
        return _capture(row) if row else None

    def local_handoff(self, session_id: str) -> tuple[HandoffRecord, list[Event]] | None:
        """The newest capture of this session that produced a verified record."""
        with self._connect() as db:
            row = db.execute(
                """SELECT record_json, evidence_json FROM captures
                   WHERE session_id = ? AND record_json IS NOT NULL
                   ORDER BY version DESC LIMIT 1""",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return HandoffRecord.model_validate_json(row["record_json"]), _EVENTS.validate_json(row["evidence_json"] or "[]")

    def checkpoint(self, session_id: str) -> tuple[HandoffRecord, list[Event], str] | None:
        """The newest capture of this session a later capture can continue from: its record,
        its evidence and the pipeline's checkpoint. None when no capture has all three."""
        with self._connect() as db:
            row = db.execute(
                """SELECT record_json, evidence_json, state_json FROM captures
                   WHERE session_id = ? AND record_json IS NOT NULL AND state_json IS NOT NULL
                   ORDER BY version DESC LIMIT 1""",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return (HandoffRecord.model_validate_json(row["record_json"]),
                _EVENTS.validate_json(row["evidence_json"] or "[]"), row["state_json"])

    def mark_published(self, session_id: str, handoff_id: str) -> None:
        with self._connect() as db:
            db.execute(
                """UPDATE captures SET handoff_id = ? WHERE id = (
                       SELECT id FROM captures WHERE session_id = ? AND record_json IS NOT NULL
                       ORDER BY version DESC LIMIT 1)""",
                (handoff_id, session_id),
            )

    # --- private --------------------------------------------------------------------

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self._db_path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:  # commits on success, rolls back on error
                yield db
        finally:
            db.close()


def _has_state_column(db: sqlite3.Connection) -> bool:
    return "state_json" in {row["name"] for row in db.execute("PRAGMA table_info(captures)")}


def _capture(row: sqlite3.Row) -> Capture:
    return Capture(
        id=row["id"],
        session_id=row["session_id"],
        version=row["version"],
        local=bool(row["local"]),
        status=row["status"],
        reason=row["reason"],
        handoff_id=row["handoff_id"],
    )
