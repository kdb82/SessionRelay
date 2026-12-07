"""All SQL in Session Relay. Stores, replaces, removes, searches and fetches handoffs.

Rules (spec §7, §9; plan D4, D9, D12 to D14):
  - every call is made by a member, and sees and changes only that member's team's handoffs;
    another team's handoff is "not found", never "forbidden"
  - one row per (team, tool, session_id); publishing again replaces it and keeps its id,
    unless the stored capture is newer
  - only the relay that first published a row may replace or remove it
  - a member signs in with a token; only the token's SHA-256 hash is stored
  - each handoff gets one embedding, built from its title, goal, summary and claims;
    a handoff too long for one embedding request is embedded in pieces and stored as their
    mean (plan D38); searches embed the query with the same embedder
"""

import hashlib
import re
import secrets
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
from pydantic import BaseModel

from relay.common.events import Event
from relay.common.models import HandoffRecord, SearchResult
from relay.service.embeddings import Embedder

_FIRST_SENTENCE = re.compile(r"^(.+?[.!?])(\s|$)", re.DOTALL)
_LIST_MARKER = re.compile(r"^(\d+[.)]|[-*\u2022])\s+")  # "1. ", "2) ", "- ": the start of a list item (plan D41)
# text-embedding-3-small accepts 8,192 tokens per input (OpenAI embeddings guide, checked
# 2026-12-07). Pieces are kept well under it, since the estimate runs low for dense text.
EMBEDDING_INPUT_TOKENS = 5_000


class NotFound(Exception):
    pass


class NotOwner(Exception):
    pass


class NameTaken(Exception):
    pass


class Member(BaseModel):
    id: str
    team_id: str
    team: str  # the team's name
    name: str


TOKEN_PREFIX = "relay_"
_MEMBER_COLUMNS = "m.id::text AS id, m.team_id::text AS team_id, t.name AS team, m.name AS name"


class HandoffStore:
    def __init__(self, dsn: str, embedder: Embedder):
        self.dsn = dsn
        self.embedder = embedder

    def init_schema(self) -> None:
        sql = files("relay.service").joinpath("schema.sql").read_text()
        with psycopg.connect(self.dsn, autocommit=True) as db:
            db.execute(sql.replace("{dimensions}", str(self.embedder.dimensions)))

    def publish(self, member: Member, record: HandoffRecord, evidence: list[Event]) -> str:
        """Save a handoff and return its id. Raises NotOwner if another relay owns this session.

        Captures of one session can finish out of order, so a record replaces the stored one
        only when its capture_version is the same or newer; an older one leaves the row as it
        is. Two first publishes of one session at once are safe: the insert does nothing on
        conflict, and the loser then takes the replace path.
        """
        texts = _embedding_texts(record)
        embedding = _weighted_mean(self.embedder.embed(texts), [len(text) for text in texts])
        source = record.source
        values = (
            record.owner_relay_id, record.capture_version, record.repo.remote, source.author,
            record.repo.captured_at, Jsonb(record.model_dump(mode="json")), embedding,
        )
        try:
            return self._save(member, record, evidence, values)
        except psycopg.errors.ForeignKeyViolation as error:
            # The member was removed after their token was checked and before this write.
            raise NotFound(f"{member.name} is no longer a member of team {member.team}") from error

    def _save(self, member: Member, record: HandoffRecord, evidence: list[Event], values: tuple) -> str:
        source = record.source
        with self._connect() as db:
            while True:
                inserted = db.execute(
                    """INSERT INTO handoffs (owner_relay_id, capture_version, repo_remote, author, captured_at,
                           record, embedding, id, tool, session_id, team_id, member_id)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                       ON CONFLICT (team_id, tool, session_id) DO NOTHING RETURNING id""",
                    (*values, str(uuid.uuid4()), source.tool, source.session_id, member.team_id, member.id),
                ).fetchone()
                if inserted:
                    handoff_id = str(inserted["id"])
                    break
                existing = db.execute(
                    """SELECT id, owner_relay_id, capture_version FROM handoffs
                       WHERE team_id = %s AND tool = %s AND session_id = %s FOR UPDATE""",
                    (member.team_id, source.tool, source.session_id),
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
                           author = %s, captured_at = %s, record = %s, embedding = %s, member_id = %s WHERE id = %s""",
                    (*values, member.id, handoff_id),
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

    def unpublish(self, member: Member, tool: str, session_id: str, owner_relay_id: str) -> None:
        with self._connect() as db:
            row = db.execute(
                "SELECT id, owner_relay_id FROM handoffs WHERE team_id = %s AND tool = %s AND session_id = %s FOR UPDATE",
                (member.team_id, tool, session_id),
            ).fetchone()
            if row is None:
                raise NotFound(f"no handoff for {tool} session {session_id}")
            if row["owner_relay_id"] != owner_relay_id:
                raise NotOwner(f"{tool} session {session_id} belongs to another relay")
            db.execute("DELETE FROM handoffs WHERE id = %s", (row["id"],))

    def search(
        self, member: Member, query: str | None, files: list[str] | None, repo: str | None, limit: int = 10
    ) -> list[SearchResult]:
        conditions, params = ["team_id = %s"], [member.team_id]
        if files:
            conditions.append("id IN (SELECT handoff_id FROM handoff_files WHERE path = ANY(%s))")
            params.append(list(files))
        if repo:
            # The whole remote, or its last parts: "name" and "owner/name" both find
            # "github.com/owner/name", whatever the case (plan D42).
            conditions.append("(lower(repo_remote) = lower(%s) OR right(lower(repo_remote), length(%s) + 1) = lower('/' || %s))")
            params += [repo, repo, repo]
        where = "WHERE " + " AND ".join(conditions)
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

    def get(self, member: Member, handoff_id: str) -> HandoffRecord:
        with self._connect() as db:
            row = db.execute(
                "SELECT record FROM handoffs WHERE id = %s AND team_id = %s", (_uuid(handoff_id), member.team_id)
            ).fetchone()
        if row is None:
            raise NotFound(f"no handoff {handoff_id}")
        return HandoffRecord.model_validate(row["record"])

    def evidence(self, member: Member, handoff_id: str, event_ids: list[str]) -> list[Event]:
        with self._connect() as db:
            if db.execute(
                "SELECT 1 FROM handoffs WHERE id = %s AND team_id = %s", (_uuid(handoff_id), member.team_id)
            ).fetchone() is None:
                raise NotFound(f"no handoff {handoff_id}")
            rows = db.execute(
                "SELECT event FROM evidence_events WHERE handoff_id = %s AND event_id = ANY(%s) ORDER BY event_id",
                (_uuid(handoff_id), list(event_ids)),
            ).fetchall()
        return [Event.model_validate(row["event"]) for row in rows]

    # --- teams, members and tokens ---------------------------------------------------

    def create_team(self, name: str) -> str:
        team_id = str(uuid.uuid4())
        with self._connect() as db:
            made = db.execute(
                "INSERT INTO teams (id, name) VALUES (%s, %s) ON CONFLICT (name) DO NOTHING RETURNING id", (team_id, name)
            ).fetchone()
        if made is None:
            raise NameTaken(f"team {name} already exists")
        return team_id

    def add_member(self, team: str, name: str) -> tuple[Member, str]:
        """Add a member and return them with their token. The token is shown here once and never stored."""
        token = _new_token()
        with self._connect() as db:
            team_id = self._team_id(db, team)
            made = db.execute(
                """INSERT INTO members (id, team_id, name, token_hash) VALUES (%s, %s, %s, %s)
                   ON CONFLICT (team_id, name) DO NOTHING RETURNING id""",
                (str(uuid.uuid4()), team_id, name, _hash(token)),
            ).fetchone()
        if made is None:
            raise NameTaken(f"{name} is already a member of {team}")
        return Member(id=str(made["id"]), team_id=team_id, team=team, name=name), token

    def remove_member(self, team: str, name: str) -> None:
        """Their token stops working at once. Handoffs they published stay with the team."""
        with self._connect() as db:
            gone = db.execute(
                "DELETE FROM members WHERE team_id = %s AND name = %s RETURNING id", (self._team_id(db, team), name)
            ).fetchone()
        if gone is None:
            raise NotFound(f"no member {name} in team {team}")

    def rotate_token(self, team: str, name: str) -> str:
        token = _new_token()
        with self._connect() as db:
            changed = db.execute(
                "UPDATE members SET token_hash = %s WHERE team_id = %s AND name = %s RETURNING id",
                (_hash(token), self._team_id(db, team), name),
            ).fetchone()
        if changed is None:
            raise NotFound(f"no member {name} in team {team}")
        return token

    def list_members(self, team: str | None = None) -> list[Member]:
        with self._connect() as db:
            rows = db.execute(
                f"""SELECT {_MEMBER_COLUMNS} FROM members m JOIN teams t ON t.id = m.team_id
                    WHERE %s::text IS NULL OR t.name = %s ORDER BY t.name, m.name""",
                (team, team),
            ).fetchall()
        return [Member(**row) for row in rows]

    def authenticate(self, token: str) -> Member | None:
        if not token.startswith(TOKEN_PREFIX) or len(token) <= len(TOKEN_PREFIX):
            return None
        with self._connect() as db:
            row = db.execute(
                f"SELECT {_MEMBER_COLUMNS} FROM members m JOIN teams t ON t.id = m.team_id WHERE m.token_hash = %s",
                (_hash(token),),
            ).fetchone()
        return Member(**row) if row else None

    def _team_id(self, db: psycopg.Connection, team: str) -> str:
        row = db.execute("SELECT id::text AS id FROM teams WHERE name = %s", (team,)).fetchone()
        if row is None:
            raise NotFound(f"no team {team}")
        return row["id"]

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection]:
        with psycopg.connect(self.dsn, row_factory=dict_row) as db:  # commits on success, rolls back on error
            register_vector(db)
            yield db


# --- private -------------------------------------------------------------------

def _new_token() -> str:
    return TOKEN_PREFIX + secrets.token_urlsafe(32)


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _uuid(value: str) -> uuid.UUID:
    try:
        return uuid.UUID(value)
    except ValueError as error:
        raise NotFound(f"no handoff {value}") from error


def _embedding_texts(record: HandoffRecord) -> list[str]:
    """The text a handoff is found by: its title, goal, summary and each claim's headline, one
    per line. A detailed handoff is longer than the embedding model accepts, so the lines are
    grouped into pieces that each fit, and a single line too long for a piece is split (plan D38)."""
    h = record.handoff
    lines = [h.title, h.goal, h.summary]
    lines += [d.what for d in h.decisions]
    lines += [d.approach for d in h.dead_ends]
    lines += [f.fact for f in h.findings]
    limit = EMBEDDING_INPUT_TOKENS * 3  # estimate_tokens counts three characters as a token
    pieces, current = [], ""
    for line in (line for line in lines if line):
        for part in (line[start:start + limit] for start in range(0, len(line), limit)):
            joined = f"{current}\n{part}" if current else part
            if len(joined) > limit:
                pieces.append(current)
                current = part
            else:
                current = joined
    return pieces + [current]


def _weighted_mean(vectors: list[list[float]], weights: list[int]) -> list[float]:
    """One vector for several pieces: their mean, each weighted by its piece's length. Search
    ranks by cosine distance, which the mean's length does not affect."""
    if len(vectors) == 1:
        return vectors[0]
    total = sum(weights)
    return [sum(vector[i] * weight for vector, weight in zip(vectors, weights)) / total for i in range(len(vectors[0]))]


def _search_result(row: dict[str, Any]) -> SearchResult:
    record = HandoffRecord.model_validate(row["record"])
    summary = _LIST_MARKER.sub("", record.handoff.summary.strip())
    match = _FIRST_SENTENCE.match(summary)
    summary_line = match.group(1) if match else summary[:200]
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
