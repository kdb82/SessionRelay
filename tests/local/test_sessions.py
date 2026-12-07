from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from relay.common.events import Event
from relay.common.models import Handoff, HandoffRecord, RepoInfo, SourceInfo
from relay.local.adapters.base import SessionCandidate
from relay.local.sessions import NoSessionFound, Session, SessionStore

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
CWD = Path("/work/project")


class StubAdapter:
    tool = "claude_code"

    def __init__(self, candidates: list[SessionCandidate]):
        self.candidates = candidates

    def find(self, cwd: Path) -> list[SessionCandidate]:
        return self.candidates if cwd == CWD else []  # only CWD has transcripts

    def read(self, transcript: Path):
        raise NotImplementedError


def candidate(session_id: str, minutes_ago: int) -> SessionCandidate:
    return SessionCandidate(
        tool="claude_code", session_id=session_id, transcript_path=Path(f"/t/{session_id}.jsonl"),
        started_at=NOW - timedelta(hours=1), modified_at=NOW - timedelta(minutes=minutes_ago),
        first_user_message=f"first message of {session_id}",
    )


def make_record() -> HandoffRecord:
    return HandoffRecord(
        schema_version=1,
        handoff=Handoff(title="t", goal="g", status="done", summary="s", decisions=[], dead_ends=[],
                        findings=[], open_tasks=[], next_step=None, open_questions=[], constraints=[],
                        files=[], commands=[], gotchas=[], references=[]),
        unverified=[], claim_confidence={},
        repo=RepoInfo(remote=None, branch=None, commit=None, captured_at=NOW),
        source=SourceInfo(tool="claude_code", session_id="s1", models=[], author=None, started_at=NOW, ended_at=NOW),
        distiller="fake:model", capture_version=1, usage={}, owner_relay_id="r1", diagnostics=[],
    )


@pytest.fixture
def store(tmp_path: Path) -> SessionStore:
    return SessionStore(tmp_path / "relay-home")


def test_relay_id_is_stable(tmp_path: Path):
    first = SessionStore(tmp_path).relay_id
    assert len(first) >= 32
    assert SessionStore(tmp_path).relay_id == first


def test_new_session_is_manual(store: SessionStore):
    session = store.register("claude_code", "s1", Path("/t/s1.jsonl"), CWD)
    assert session.mode == "manual"
    assert store.get("s1") == session


def test_get_unknown_session(store: SessionStore):
    assert store.get("nope") is None


def test_register_twice_keeps_mode(store: SessionStore):
    store.register("claude_code", "s1", Path("/t/s1.jsonl"), CWD)
    store.set_mode("s1", "auto")
    assert store.register("claude_code", "s1", Path("/t/s1.jsonl"), CWD).mode == "auto"


def test_resolve_registered_id(store: SessionStore):
    store.register("claude_code", "s1", Path("/t/s1.jsonl"), CWD)
    result = store.resolve("claude_code", CWD, "s1", StubAdapter([]), NOW)
    assert isinstance(result, Session) and result.session_id == "s1"


def test_resolve_unregistered_id_through_adapter(store: SessionStore):
    adapter = StubAdapter([candidate("s1", 500), candidate("s2", 1)])
    result = store.resolve("claude_code", CWD, "s1", adapter, NOW)
    assert isinstance(result, Session)
    assert (result.transcript_path, result.cwd) == (Path("/t/s1.jsonl"), CWD)
    assert store.get("s1") == result


def test_resolve_unknown_id_raises(store: SessionStore):
    with pytest.raises(NoSessionFound, match="missing"):
        store.resolve("claude_code", CWD, "missing", StubAdapter([candidate("s1", 1)]), NOW)


def test_resolve_single_recent_candidate(store: SessionStore):
    result = store.resolve("claude_code", CWD, None, StubAdapter([candidate("s1", 5), candidate("old", 120)]), NOW)
    assert isinstance(result, Session) and result.session_id == "s1"
    assert (result.transcript_path, result.cwd) == (Path("/t/s1.jsonl"), CWD)


def test_resolve_several_returns_candidates(store: SessionStore):
    result = store.resolve("claude_code", CWD, None, StubAdapter([candidate("s1", 5), candidate("s2", 10)]), NOW)
    assert [c.session_id for c in result] == ["s1", "s2"]
    assert store.get("s1") is None and store.get("s2") is None


def test_resolve_ignores_stale_transcripts(store: SessionStore):
    with pytest.raises(NoSessionFound, match=str(CWD)):
        store.resolve("claude_code", CWD, None, StubAdapter([candidate("old", 120)]), NOW)


def test_capture_version_increments(store: SessionStore):
    store.register("claude_code", "s1", Path("/t/s1.jsonl"), CWD)
    first = store.begin_capture("s1", local=False)
    second = store.begin_capture("s1", local=True)
    assert (first.version, second.version) == (1, 2)
    assert first.id != second.id
    assert store.get_capture(first.id).status == "running"
    assert store.last_capture("s1").id == second.id


def test_last_capture_without_any(store: SessionStore):
    assert store.last_capture("s1") is None


def test_local_handoff_round_trip(store: SessionStore):
    store.register("claude_code", "s1", Path("/t/s1.jsonl"), CWD)
    capture = store.begin_capture("s1", local=True)
    evidence = [Event(id="e0001", kind="user_message", timestamp=NOW, text="hi")]
    store.finish_capture(capture.id, "done", record=make_record(), evidence=evidence)
    assert store.local_handoff("s1") == (make_record(), evidence)
    assert store.get_capture(capture.id).status == "done"


def test_local_handoff_is_latest_with_a_record(store: SessionStore):
    store.register("claude_code", "s1", Path("/t/s1.jsonl"), CWD)
    good = store.begin_capture("s1", local=True)
    store.finish_capture(good.id, "done", record=make_record(), evidence=[])
    failed = store.begin_capture("s1", local=True)
    store.finish_capture(failed.id, "failed", reason="jev failed: timeout")
    assert store.local_handoff("s1") is not None


def test_failed_capture_keeps_reason(store: SessionStore):
    store.register("claude_code", "s1", Path("/t/s1.jsonl"), CWD)
    capture = store.begin_capture("s1", local=False)
    store.finish_capture(capture.id, "failed", reason="nothing to hand off")
    stored = store.get_capture(capture.id)
    assert (stored.status, stored.reason) == ("failed", "nothing to hand off")


def test_mark_published(store: SessionStore):
    store.register("claude_code", "s1", Path("/t/s1.jsonl"), CWD)
    capture = store.begin_capture("s1", local=True)
    store.finish_capture(capture.id, "done", record=make_record(), evidence=[])
    store.mark_published("s1", "handoff-uuid")
    assert store.last_capture("s1").handoff_id == "handoff-uuid"


def test_store_creates_missing_parent_folders(tmp_path: Path):
    home = tmp_path / "not" / "yet" / "relay-home"
    SessionStore(home).register("claude_code", "s1", Path("/t/s1.jsonl"), CWD)
    assert home.is_dir()


def test_register_keeps_paths(store: SessionStore):
    session = store.register("claude_code", "s1", Path("/t/s1.jsonl"), CWD)
    assert (session.tool, session.transcript_path, session.cwd) == ("claude_code", Path("/t/s1.jsonl"), CWD)


def test_resolve_window_includes_its_edge(store: SessionStore):
    # RECENT is 30 minutes: a transcript changed exactly 30 minutes ago still counts, 31 does not.
    result = store.resolve("claude_code", CWD, None, StubAdapter([candidate("edge", 30), candidate("past", 31)]), NOW)
    assert isinstance(result, Session) and result.session_id == "edge"


def test_capture_records_local_flag(store: SessionStore):
    store.register("claude_code", "s1", Path("/t/s1.jsonl"), CWD)
    assert store.begin_capture("s1", local=True).local is True
    assert store.begin_capture("s1", local=False).local is False


def test_get_unknown_capture(store: SessionStore):
    assert store.get_capture("nope") is None


def test_local_handoff_without_evidence(store: SessionStore):
    store.register("claude_code", "s1", Path("/t/s1.jsonl"), CWD)
    capture = store.begin_capture("s1", local=True)
    store.finish_capture(capture.id, "done", record=make_record())
    assert store.local_handoff("s1") == (make_record(), [])


# --- checkpoints for incremental capture (plan D18) -----------------------------------

def test_checkpoint_is_the_newest_capture_that_has_a_record_and_a_state(store: SessionStore):
    store.register("claude_code", "abc", Path("/t/abc.jsonl"), CWD)
    assert store.checkpoint("abc") is None
    first = store.begin_capture("abc", local=True)
    store.finish_capture(first.id, "done", record=make_record(), evidence=[], state='{"n": 1}')
    second = store.begin_capture("abc", local=True)
    store.finish_capture(second.id, "failed", reason="jev failed: timeout")
    record, evidence, state = store.checkpoint("abc")
    assert (record, evidence, state) == (make_record(), [], '{"n": 1}')
    third = store.begin_capture("abc", local=True)
    store.finish_capture(third.id, "failed", reason="publish failed: down", record=make_record(), evidence=[], state='{"n": 3}')
    assert store.checkpoint("abc")[2] == '{"n": 3}'


def test_capture_without_a_state_is_not_a_checkpoint(store: SessionStore):
    store.register("claude_code", "abc", Path("/t/abc.jsonl"), CWD)
    capture = store.begin_capture("abc", local=True)
    store.finish_capture(capture.id, "done", record=make_record(), evidence=[])
    assert store.checkpoint("abc") is None and store.local_handoff("abc") is not None


def test_store_made_before_checkpoints_is_upgraded(tmp_path: Path):
    import sqlite3

    home = tmp_path / "old-home"
    home.mkdir()
    with sqlite3.connect(home / "state.sqlite") as db:
        db.executescript("""
            CREATE TABLE sessions (session_id TEXT PRIMARY KEY, tool TEXT NOT NULL, transcript_path TEXT NOT NULL,
                                   cwd TEXT NOT NULL, mode TEXT NOT NULL DEFAULT 'manual');
            CREATE TABLE captures (id TEXT PRIMARY KEY, session_id TEXT NOT NULL, version INTEGER NOT NULL,
                                   local INTEGER NOT NULL, status TEXT NOT NULL, reason TEXT, handoff_id TEXT,
                                   record_json TEXT, evidence_json TEXT, UNIQUE (session_id, version));
            INSERT INTO captures VALUES ('old', 'abc', 1, 1, 'done', NULL, NULL, NULL, NULL);
        """)
    upgraded = SessionStore(home)
    SessionStore(home)  # opening it again is safe
    assert upgraded.get_capture("old").status == "done" and upgraded.checkpoint("abc") is None
    upgraded.register("claude_code", "abc", Path("/t/abc.jsonl"), CWD)
    capture = upgraded.begin_capture("abc", local=True)
    upgraded.finish_capture(capture.id, "done", record=make_record(), evidence=[], state="{}")
    assert (capture.version, upgraded.checkpoint("abc")[2]) == (2, "{}")


def test_two_processes_upgrading_an_old_store_at_once_both_succeed(tmp_path: Path, monkeypatch):
    import sqlite3

    home = tmp_path / "old-home"
    home.mkdir()
    with sqlite3.connect(home / "state.sqlite") as db:
        db.executescript("""
            CREATE TABLE sessions (session_id TEXT PRIMARY KEY, tool TEXT NOT NULL, transcript_path TEXT NOT NULL,
                                   cwd TEXT NOT NULL, mode TEXT NOT NULL DEFAULT 'manual');
            CREATE TABLE captures (id TEXT PRIMARY KEY, session_id TEXT NOT NULL, version INTEGER NOT NULL,
                                   local INTEGER NOT NULL, status TEXT NOT NULL, reason TEXT, handoff_id TEXT,
                                   record_json TEXT, evidence_json TEXT, UNIQUE (session_id, version));
        """)
    # The other process adds the column after this one has looked and before it adds it.
    import relay.local.sessions as sessions_module

    monkeypatch.setattr(sessions_module, "_has_state_column", lambda db: (
        db.execute("ALTER TABLE captures ADD COLUMN state_json TEXT"), False)[1])
    store = SessionStore(home)
    assert store.checkpoint("abc") is None
