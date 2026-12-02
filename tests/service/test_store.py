"""Needs Postgres with pgvector: docker compose up -d db, then uv run pytest -m db"""

import os
from datetime import UTC, datetime, timedelta

import psycopg
import pytest

from relay.common.events import Event
from relay.common.models import Decision, FileTouched, HandoffRecord, RepoInfo, SourceInfo
from relay.service.store import HandoffStore, NotFound, NotOwner
from tests.fakes import FakeEmbedder, make_handoff

pytestmark = pytest.mark.db

# A separate database: these tests drop and recreate tables, so they must never touch the service's data.
ADMIN_DSN = os.environ.get("RELAY_TEST_ADMIN_URL", "postgresql://relay:relay@localhost:5432/relay")
DSN = os.environ.get("RELAY_TEST_DATABASE_URL", "postgresql://relay:relay@localhost:5432/relay_test")
NOW = datetime(2026, 12, 1, tzinfo=UTC)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture(scope="session", autouse=True)
def test_database():
    with psycopg.connect(ADMIN_DSN, autocommit=True) as db:
        if not db.execute("SELECT 1 FROM pg_database WHERE datname = 'relay_test'").fetchone():
            db.execute("CREATE DATABASE relay_test")


@pytest.fixture
def store(embedder: FakeEmbedder) -> HandoffStore:
    with psycopg.connect(DSN, autocommit=True) as db:
        db.execute("DROP TABLE IF EXISTS evidence_events, handoff_files, handoffs CASCADE")
    store = HandoffStore(DSN, embedder)
    store.init_schema()
    return store


def record(session_id: str = "s1", *, owner: str = "relay-a", version: int = 1, title: str = "Add retry",
           files: list[str] = (), remote: str = "github.com/o/n", minutes: int = 0) -> HandoffRecord:
    return HandoffRecord(
        schema_version=1,
        handoff=make_handoff(
            title=title, summary=f"{title} done. More detail follows.",
            decisions=[Decision(what=f"{title} decision", why="w", evidence=["e0001"])],
            files=[FileTouched(path=p, change="edited", role="r") for p in files],
        ),
        unverified=[], claim_confidence={"decision:0": 0.9},
        repo=RepoInfo(remote=remote, branch="main", commit="a" * 40, captured_at=NOW + timedelta(minutes=minutes)),
        source=SourceInfo(tool="codex", session_id=session_id, models=["m"], author="Ana", started_at=NOW, ended_at=NOW),
        distiller="fake:model", capture_version=version, usage={}, owner_relay_id=owner, diagnostics=[],
    )


def events(*ids: str) -> list[Event]:
    return [Event(id=i, kind="tool_result", timestamp=NOW, text=f"output {i}") for i in ids]


def test_publish_then_get_round_trips(store: HandoffStore):
    handoff_id = store.publish(record(), events("e0001"))
    assert store.get(handoff_id) == record()


def test_republish_replaces_and_keeps_id(store: HandoffStore):
    first = store.publish(record(version=1, title="Old"), events("e0001", "e0002"))
    second = store.publish(record(version=2, title="New"), events("e0003"))
    assert first == second
    assert store.get(first).handoff.title == "New"
    assert store.evidence(first, ["e0001", "e0002", "e0003"]) == events("e0003")
    assert len(store.search(None, None, None)) == 1


def test_republish_by_other_relay_is_refused(store: HandoffStore):
    handoff_id = store.publish(record(owner="relay-a", title="Mine"), [])
    with pytest.raises(NotOwner):
        store.publish(record(owner="relay-b", title="Theirs"), [])
    assert store.get(handoff_id).handoff.title == "Mine"


def test_unpublish_removes_handoff_and_evidence(store: HandoffStore):
    handoff_id = store.publish(record(), events("e0001"))
    store.unpublish("codex", "s1", "relay-a")
    with pytest.raises(NotFound):
        store.get(handoff_id)
    with psycopg.connect(DSN) as db:
        assert db.execute("SELECT count(*) FROM evidence_events").fetchone()[0] == 0


def test_unpublish_by_other_relay_is_refused(store: HandoffStore):
    store.publish(record(), [])
    with pytest.raises(NotOwner):
        store.unpublish("codex", "s1", "relay-b")


def test_unpublish_unknown_is_not_found(store: HandoffStore):
    with pytest.raises(NotFound):
        store.unpublish("codex", "nope", "relay-a")


def test_search_ranks_closest_first(store: HandoffStore, embedder: FakeEmbedder):
    store.publish(record("s1", title="Alpha"), [])
    target = store.publish(record("s2", title="Beta"), [])
    store.publish(record("s3", title="Gamma"), [])
    beta_text = next(t for t in embedder.texts if t.startswith("Beta"))
    results = store.search(beta_text, None, None)
    assert results[0].id == target
    assert results[0].score == pytest.approx(1.0)
    assert results[0].summary_line == "Beta done."
    assert results[0].author == "Ana"


def test_search_filters_by_file(store: HandoffStore):
    store.publish(record("s1", files=["src/a.py"]), [])
    wanted = store.publish(record("s2", files=["src/b.py", "src/c.py"]), [])
    assert [r.id for r in store.search(None, ["src/c.py"], None)] == [wanted]


def test_search_filters_by_repo(store: HandoffStore):
    store.publish(record("s1", remote="github.com/o/one"), [])
    wanted = store.publish(record("s2", remote="github.com/o/two"), [])
    assert [r.id for r in store.search("anything", None, "github.com/o/two")] == [wanted]


def test_search_without_query_is_newest_first(store: HandoffStore):
    old = store.publish(record("s1", minutes=0), [])
    new = store.publish(record("s2", minutes=5), [])
    results = store.search(None, None, None)
    assert [r.id for r in results] == [new, old]
    assert all(r.score is None for r in results)


def test_evidence_returns_only_requested_ids(store: HandoffStore):
    handoff_id = store.publish(record(), events("e0001", "e0002", "e0003"))
    assert store.evidence(handoff_id, ["e0003", "e0001"]) == events("e0001", "e0003")


def test_get_unknown_id_raises_not_found(store: HandoffStore):
    with pytest.raises(NotFound):
        store.get("00000000-0000-0000-0000-000000000000")
    with pytest.raises(NotFound):
        store.get("not-a-uuid")
