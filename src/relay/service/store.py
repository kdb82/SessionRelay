"""All SQL in Session Relay. Stores, replaces, removes, searches and fetches handoffs.

Rules (spec §7, §9; plan D4, D9):
  - one row per (tool, session_id); publishing again replaces it and keeps its id,
    unless the stored capture is newer
  - only the relay that first published a row may replace or remove it
  - each handoff gets one embedding, built from its title, goal, summary and claims;
    searches embed the query with the same embedder
"""

import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from importlib.resources import files
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from relay.common.events import Event
from relay.common.models import HandoffRecord, SearchResult
from relay.service.embeddings import Embedder

_FIRST_SENTENCE = re.compile(r"^(.+?[.!?])(\s|$)", re.DOTALL)


class NotFound(Exception):
    pass


class NotOwner(Exception):
    pass


class HandoffStore:
    def __init__(self, dsn: str, embedder: Embedder):
        self.dsn = dsn
        self.embedder = embedder

    def init_schema(self) -> None:
        sql = files("relay.service").joinpath("schema.sql").read_text()
        with psycopg.connect(self.dsn, autocommit=True) as db:
            db.execute(sql.replace("{dimensions}", str(self.embedder.dimensions)))

    def publish(self, record: HandoffRecord, evidence: list[Event]) -> str:
        """Save a handoff and return its id. Raises NotOwner if another relay owns this session.

        Captures of one session can finish out of order, so a record replaces the stored one
        only when its capture_version is the same or newer; an older one leaves the row as it
        is. Two first publishes of one session at once are safe: the insert does nothing on
        conflict, and the loser then takes the replace path.
        """
        embedding = self.embedder.embed([_embedding_text(record)])[0]
        source = record.source
        values = (
            record.owner_relay_id, record.capture_version, record.repo.remote, source.author,
            record.repo.captured_at, Jsonb(record.model_dump(mode="json")), embedding,
        )
        with self._connect() as db:
            while True:
                inserted = db.execute(
                    """INSERT INTO handoffs (owner_relay_id, capture_version, repo_remote, author, captured_at,
                           record, embedding, id, tool, session_id)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                       ON CONFLICT (tool, session_id) DO NOTHING RETURNING id""",
                    (*values, str(uuid.uuid4()), source.tool, source.session_id),
                ).fetchone()
                if inserted:
                    handoff_id = str(inserted["id"])
                    break
                existing = db.execute(
                    """SELECT id, owner_relay_id, capture_version FROM handoffs
                       WHERE tool = %s AND session_id = %s FOR UPDATE""",
                    (source.tool, source.session_id),
                ).fetchone()
                if existing is None:
                    continue  # removed between the two statements; insert again
                if existing["owner_relay_id"] != record.owner_relay_id:
                    raise NotOwner(f"{source.tool} session {source.session_id} belongs to another relay")
                handoff_id = str(existing["id"])
                if existing["capture_version"] > record.capture_version:
                    return handoff_id  # a newer capture is already published
                db.execute(
                    """UPDATE handoffs SET owner_relay_id = %s, capture_version = %s, repo_remote = %s,
                           author = %s, captured_at = %s, record = %s, embedding = %s WHERE id = %s""",
                    (*values, handoff_id),
                )
                db.execute("DELETE FROM handoff_files WHERE handoff_id = %s", (handoff_id,))
                db.execute("DELETE FROM evidence_events WHERE handoff_id = %s", (handoff_id,))
                break

            paths = sorted({f.path for f in record.handoff.files})
            with db.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO handoff_files (handoff_id, path) VALUES (%s, %s)",
                    [(handoff_id, p) for p in paths],
                )
                cursor.executemany(
                    "INSERT INTO evidence_events (handoff_id, event_id, event) VALUES (%s, %s, %s)",
                    [(handoff_id, e.id, Jsonb(e.model_dump(mode="json"))) for e in evidence],
                )
        return handoff_id

    def unpublish(self, tool: str, session_id: str, owner_relay_id: str) -> None:
        with self._connect() as db:
            row = db.execute(
                "SELECT owner_relay_id FROM handoffs WHERE tool = %s AND session_id = %s FOR UPDATE",
                (tool, session_id),
            ).fetchone()
            if row is None:
                raise NotFound(f"no handoff for {tool} session {session_id}")
            if row["owner_relay_id"] != owner_relay_id:
                raise NotOwner(f"{tool} session {session_id} belongs to another relay")
            db.execute("DELETE FROM handoffs WHERE tool = %s AND session_id = %s", (tool, session_id))

    def search(
        self, query: str | None, files: list[str] | None, repo: str | None, limit: int = 10
    ) -> list[SearchResult]:
        conditions, params = [], []
        if files:
            conditions.append("id IN (SELECT handoff_id FROM handoff_files WHERE path = ANY(%s))")
            params.append(list(files))
        if repo:
            conditions.append("repo_remote = %s")
            params.append(repo)
        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        limit = max(1, min(limit, 100))

        if query and query.strip():
            vector = self.embedder.embed([query])[0]
            sql = f"""SELECT id, record, author, captured_at, 1 - (embedding <=> %s::vector) AS score
                      FROM handoffs {where} ORDER BY embedding <=> %s::vector LIMIT %s"""
            params = [vector, *params, vector, limit]
        else:
            sql = f"""SELECT id, record, author, captured_at, NULL::float AS score
                      FROM handoffs {where} ORDER BY captured_at DESC LIMIT %s"""
            params = [*params, limit]

        with self._connect() as db:
            rows = db.execute(sql, params).fetchall()
        return [_search_result(row) for row in rows]

    def get(self, handoff_id: str) -> HandoffRecord:
        with self._connect() as db:
            row = db.execute("SELECT record FROM handoffs WHERE id = %s", (_uuid(handoff_id),)).fetchone()
        if row is None:
            raise NotFound(f"no handoff {handoff_id}")
        return HandoffRecord.model_validate(row["record"])

    def evidence(self, handoff_id: str, event_ids: list[str]) -> list[Event]:
        with self._connect() as db:
            if db.execute("SELECT 1 FROM handoffs WHERE id = %s", (_uuid(handoff_id),)).fetchone() is None:
                raise NotFound(f"no handoff {handoff_id}")
            rows = db.execute(
                "SELECT event FROM evidence_events WHERE handoff_id = %s AND event_id = ANY(%s) ORDER BY event_id",
                (_uuid(handoff_id), list(event_ids)),
            ).fetchall()
        return [Event.model_validate(row["event"]) for row in rows]

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection]:
        with psycopg.connect(self.dsn, row_factory=dict_row) as db:  # commits on success, rolls back on error
            register_vector(db)
            yield db


# --- private -------------------------------------------------------------------

def _uuid(value: str) -> uuid.UUID:
    try:
        return uuid.UUID(value)
    except ValueError as error:
        raise NotFound(f"no handoff {value}") from error


def _embedding_text(record: HandoffRecord) -> str:
    h = record.handoff
    parts = [h.title, h.goal, h.summary]
    parts += [d.what for d in h.decisions]
    parts += [d.approach for d in h.dead_ends]
    parts += [f.fact for f in h.findings]
    return "\n".join(p for p in parts if p)


def _search_result(row: dict[str, Any]) -> SearchResult:
    record = HandoffRecord.model_validate(row["record"])
    match = _FIRST_SENTENCE.match(record.handoff.summary.strip())
    summary_line = match.group(1) if match else record.handoff.summary.strip()[:200]
    captured: datetime = row["captured_at"]
    return SearchResult(
        id=str(row["id"]),
        title=record.handoff.title,
        goal=record.handoff.goal,
        status=record.handoff.status,
        summary_line=summary_line,
        author=row["author"],
        date=captured,
        score=row["score"],
    )
