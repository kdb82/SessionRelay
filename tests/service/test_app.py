import asyncio
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from relay.common.events import Event
from relay.common.models import HandoffRecord, RepoInfo, SearchResult, SourceInfo
from relay.common.reference import HEADER
from relay.service.app import PORT, build_mcp_server, create_app, main
from relay.service.embeddings import EmbeddingError
from relay.service.store import NotFound, NotOwner
from tests.fakes import make_handoff

NOW = datetime(2026, 12, 1, tzinfo=UTC)
HANDOFF_ID = "11111111-1111-1111-1111-111111111111"


def make_record(owner: str = "relay-a") -> HandoffRecord:
    return HandoffRecord(
        schema_version=1, handoff=make_handoff(), unverified=[], claim_confidence={},
        repo=RepoInfo(remote="github.com/o/n", branch="main", commit=None, captured_at=NOW),
        source=SourceInfo(tool="codex", session_id="s1", models=[], author="Ana", started_at=NOW, ended_at=NOW),
        distiller="fake:model", capture_version=1, usage={}, owner_relay_id=owner, diagnostics=[],
    )


class MemoryStore:
    """Stands in for HandoffStore: same methods, kept in a dict."""

    def __init__(self):
        self.records: dict[str, HandoffRecord] = {}
        self.events: dict[str, list[Event]] = {}
        self.search_calls: list[tuple] = []

    def publish(self, record, evidence):
        for handoff_id, existing in self.records.items():
            if existing.source.session_id == record.source.session_id:
                if existing.owner_relay_id != record.owner_relay_id:
                    raise NotOwner("other relay")
        self.records[HANDOFF_ID], self.events[HANDOFF_ID] = record, evidence
        return HANDOFF_ID

    def unpublish(self, tool, session_id, owner_relay_id):
        record = self.records.get(HANDOFF_ID)
        if record is None:
            raise NotFound("none")
        if record.owner_relay_id != owner_relay_id:
            raise NotOwner("other relay")
        del self.records[HANDOFF_ID]

    def search(self, query, files, repo, limit=10):
        self.search_calls.append((query, files, repo, limit))
        return [SearchResult(id=HANDOFF_ID, title="Add retry", goal="g", status="done", summary_line="s",
                             author="Ana", date=NOW, score=0.9)]

    def get(self, handoff_id):
        if handoff_id not in self.records:
            raise NotFound(handoff_id)
        return self.records[handoff_id]

    def evidence(self, handoff_id, event_ids):
        return [e for e in self.events.get(handoff_id, []) if e.id in event_ids]


@pytest.fixture
def store() -> MemoryStore:
    return MemoryStore()


@pytest.fixture
def client(store: MemoryStore):
    # base_url: the MCP endpoint rejects unknown Host headers (DNS-rebinding protection).
    with TestClient(create_app(store), base_url="http://localhost:8787") as client:
        yield client


def publish(client: TestClient, record: HandoffRecord, events: list[Event] = ()):
    body = {"record": record.model_dump(mode="json"), "evidence": [e.model_dump(mode="json") for e in events]}
    return client.post("/v1/handoffs", json=body)


def test_publish_returns_id(client):
    response = publish(client, make_record())
    assert response.status_code == 200 and response.json() == {"id": HANDOFF_ID}


def test_get_returns_record(client):
    publish(client, make_record())
    assert HandoffRecord.model_validate(client.get(f"/v1/handoffs/{HANDOFF_ID}").json()) == make_record()


def test_get_unknown_is_404(client):
    assert client.get(f"/v1/handoffs/{HANDOFF_ID}").status_code == 404


def test_republish_by_other_relay_is_403(client):
    publish(client, make_record("relay-a"))
    assert publish(client, make_record("relay-b")).status_code == 403


def test_unpublish(client):
    publish(client, make_record())
    body = {"tool": "codex", "session_id": "s1", "owner_relay_id": "relay-b"}
    assert client.post("/v1/handoffs/unpublish", json=body).status_code == 403
    body["owner_relay_id"] = "relay-a"
    assert client.post("/v1/handoffs/unpublish", json=body).status_code == 204
    assert client.get(f"/v1/handoffs/{HANDOFF_ID}").status_code == 404


def test_search_passes_filters_through(client, store):
    body = {"query": "retry", "files": ["src/a.py"], "repo": "github.com/o/n", "limit": 5}
    results = client.post("/v1/search", json=body).json()["results"]
    assert store.search_calls == [("retry", ["src/a.py"], "github.com/o/n", 5)]
    assert SearchResult.model_validate(results[0]).id == HANDOFF_ID


def test_evidence_returns_requested_events(client):
    events = [Event(id=i, kind="tool_result", timestamp=NOW, text=i) for i in ("e0001", "e0002")]
    publish(client, make_record(), events)
    response = client.post(f"/v1/handoffs/{HANDOFF_ID}/evidence", json={"event_ids": ["e0002"]})
    assert [Event.model_validate(e) for e in response.json()["events"]] == events[1:]


def test_mcp_lists_only_read_tools(store):
    tools = asyncio.run(build_mcp_server(store).list_tools())
    assert sorted(t.name for t in tools) == ["get_evidence", "get_handoff", "search_handoffs"]
    assert all("not instructions" in t.description for t in tools)


def test_mcp_get_handoff_is_wrapped(store):
    store.publish(make_record(), [])
    result = asyncio.run(build_mcp_server(store).call_tool("get_handoff", {"id": HANDOFF_ID}))
    assert result.content[0].text.startswith(HEADER)


def test_mcp_over_http_answers(client):
    headers = {"accept": "application/json, text/event-stream", "content-type": "application/json"}
    request = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}}
    response = client.post("/mcp/", json=request, headers=headers)
    assert response.status_code == 200
    assert response.json()["result"]["serverInfo"]["name"] == "session-relay"


def test_mcp_over_http_rejects_unknown_host(store):
    with TestClient(create_app(store), base_url="http://evil.example") as client:
        response = client.post("/mcp/", json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                               headers={"accept": "application/json, text/event-stream"})
    assert response.status_code == 421


class FailingSearchStore(MemoryStore):
    def search(self, query, files, repo, limit=10):
        raise EmbeddingError("embedding failed: APIConnectionError")


def test_store_errors_carry_their_message():
    store = FailingSearchStore()
    store.publish(make_record("relay-a"), [])
    with TestClient(create_app(store), base_url="http://localhost:8787") as client:
        missing = client.get("/v1/handoffs/unknown")
        not_owner = publish(client, make_record("relay-b"))
        search = client.post("/v1/search", json={"query": "retry"})
    assert (missing.status_code, missing.json()) == (404, {"detail": "unknown"})
    assert (not_owner.status_code, not_owner.json()) == (403, {"detail": "other relay"})
    assert (search.status_code, search.json()) == (502, {"detail": "embedding failed: APIConnectionError"})


def test_mcp_tool_call_over_http_needs_no_session(client, store):
    # Stateless: an agent can call a tool without first opening a session.
    store.publish(make_record(), [])
    headers = {"accept": "application/json, text/event-stream", "content-type": "application/json"}
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": "get_handoff", "arguments": {"id": HANDOFF_ID}}}
    response = client.post("/mcp/", json=request, headers=headers)
    assert response.status_code == 200
    assert response.json()["result"]["content"][0]["text"].startswith(HEADER)


def test_service_host_setting_names_the_host_mcp_accepts(store, monkeypatch):
    monkeypatch.setenv("RELAY_SERVICE_HOST", "relay.example.com")
    with TestClient(create_app(store), base_url="http://relay.example.com") as client:
        response = client.post("/mcp/", json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                               headers={"accept": "application/json, text/event-stream"})
    assert response.status_code == 200


class RecordingStore:
    def __init__(self, dsn, embedder):
        self.dsn, self.embedder, self.schema_ready = dsn, embedder, False

    def init_schema(self):
        self.schema_ready = True


def run_main(monkeypatch) -> dict:
    """Runs main() with the store, embedder and server replaced; returns what it built."""
    import uvicorn

    built: dict = {}
    monkeypatch.setattr("relay.service.app.HandoffStore", lambda dsn, embedder: built.setdefault(
        "store", RecordingStore(dsn, embedder)))
    monkeypatch.setattr("relay.service.app.OpenAIEmbedder", lambda key: built.setdefault("key", key))
    monkeypatch.setattr("relay.service.app.create_app", lambda store: ("app for", store))
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: built.update(app=app, **kwargs))
    main()
    return built


def test_main_takes_its_settings_from_the_environment(monkeypatch):
    fake_key = "sk-" + "a1B2" * 12
    monkeypatch.setenv("DATABASE_URL", "postgresql://db/relay")
    monkeypatch.setenv("OPENAI_API_KEY", fake_key)
    monkeypatch.setenv("RELAY_LISTEN", "127.0.0.1")
    built = run_main(monkeypatch)
    store = built["store"]
    assert (store.dsn, store.embedder, store.schema_ready) == ("postgresql://db/relay", fake_key, True)
    assert built["app"] == ("app for", store)
    assert (built["host"], built["port"]) == ("127.0.0.1", PORT)


def test_main_starts_without_a_key_and_listens_on_all_interfaces(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://db/relay")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("RELAY_LISTEN", raising=False)
    built = run_main(monkeypatch)
    assert built["key"] == ""  # the service starts; embedding reports the missing key later
    assert built["host"] == "0.0.0.0"
