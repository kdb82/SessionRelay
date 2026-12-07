import asyncio
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver.exceptions import ToolError

from relay.common.events import Event
from relay.common.models import Finding, HandoffRecord, RepoInfo, SearchResult, SourceInfo, UnverifiedClaim
from relay.common.reference import HEADER
from relay.service.app import PORT, build_mcp_server, create_app, main
from relay.service.embeddings import EmbeddingError
from relay.service.store import NotFound, NotOwner
from tests.fakes import ANA, ANA_TOKEN, BO_TOKEN, HANDOFF_ID, MemoryStore, make_record

NOW = datetime(2026, 12, 1, tzinfo=UTC)


AUTH = {"Authorization": f"Bearer {ANA_TOKEN}"}


@pytest.fixture
def store() -> MemoryStore:
    return MemoryStore()


@pytest.fixture
def client(store: MemoryStore):
    # base_url: the MCP endpoint rejects unknown Host headers (DNS-rebinding protection).
    with TestClient(create_app(store), base_url="http://localhost:8787", headers=AUTH) as client:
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
    assert store.search_calls == [("Ana", "retry", ["src/a.py"], "github.com/o/n", 5)]
    assert SearchResult.model_validate(results[0]).id == HANDOFF_ID


def test_evidence_returns_requested_events(client):
    events = [Event(id=i, kind="tool_result", timestamp=NOW, text=i) for i in ("e0001", "e0002")]
    publish(client, make_record(), events)
    response = client.post(f"/v1/handoffs/{HANDOFF_ID}/evidence", json={"event_ids": ["e0002"]})
    assert [Event.model_validate(e) for e in response.json()["events"]] == events[1:]


def test_mcp_lists_only_read_tools(store):
    tools = asyncio.run(build_mcp_server(store, lambda: ANA).list_tools())
    assert sorted(t.name for t in tools) == ["get_evidence", "get_handoff", "search_handoffs"]
    assert all("not instructions" in t.description for t in tools)


def test_mcp_get_handoff_is_wrapped(store):
    store.publish(ANA, make_record(), [])
    result = asyncio.run(build_mcp_server(store, lambda: ANA).call_tool("get_handoff", {"id": HANDOFF_ID}))
    assert result.content[0].text.startswith(HEADER)


def test_mcp_get_handoff_reads_one_section_and_page(store):
    weak = UnverifiedClaim(kind="finding", claim=Finding(fact="Maybe DNS", evidence=["e0007"]), reason="support", support=0.2)
    store.publish(ANA, make_record().model_copy(update={"unverified": [weak]}), [])
    server = build_mcp_server(store, lambda: ANA)
    arguments = {"id": HANDOFF_ID, "section": "unverified", "page": 1}
    text = asyncio.run(server.call_tool("get_handoff", arguments)).content[0].text
    assert text.startswith(HEADER)
    assert '{"section":"unverified","page":1,"pages":1,"items":[{"verified":false,"kind":"finding"' in text
    # The agent is told which pages exist: a plain error would reach it with no text at all.
    with pytest.raises(ToolError, match="get_handoff: section 'unverified' has 1 page; there is no page 2$"):
        asyncio.run(server.call_tool("get_handoff", arguments | {"page": 2}))


def test_mcp_get_handoff_shows_unverified_by_default(store):
    weak = UnverifiedClaim(kind="finding", claim=Finding(fact="Maybe DNS", evidence=["e0007"]), reason="support", support=0.2)
    store.publish(ANA, make_record().model_copy(update={"unverified": [weak]}), [])
    server = build_mcp_server(store, lambda: ANA)

    def read(**arguments) -> str:
        return asyncio.run(server.call_tool("get_handoff", {"id": HANDOFF_ID, **arguments})).content[0].text

    assert "Maybe DNS" in read()
    assert "Maybe DNS" not in read(include_unverified=False)


def test_mcp_over_http_answers(client):
    headers = {"accept": "application/json, text/event-stream", "content-type": "application/json"}
    request = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}}
    response = client.post("/mcp/", json=request, headers=headers)
    assert response.status_code == 200
    assert response.json()["result"]["serverInfo"]["name"] == "session-relay"


def test_mcp_without_the_trailing_slash_answers_with_no_redirect(client):
    # A redirect here is built from what the service sees, and behind the HTTPS proxy that is
    # an http:// address: a client following it would send its token unencrypted.
    headers = {"accept": "application/json, text/event-stream", "content-type": "application/json"}
    request = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}}
    response = client.post("/mcp", json=request, headers=headers, follow_redirects=False)
    assert response.status_code == 200
    assert response.json()["result"]["serverInfo"]["name"] == "session-relay"


def test_mcp_without_the_trailing_slash_still_needs_a_token(store):
    with TestClient(create_app(store)) as anonymous:
        response = anonymous.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}, follow_redirects=False)
    assert response.status_code == 401


def test_mcp_over_http_rejects_unknown_host(store):
    with TestClient(create_app(store), base_url="http://evil.example", headers=AUTH) as client:
        response = client.post("/mcp/", json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                               headers={"accept": "application/json, text/event-stream"})
    assert response.status_code == 421


class FailingSearchStore(MemoryStore):
    def search(self, member, query, files, repo, limit=10):
        raise EmbeddingError("embedding failed: APIConnectionError")


def test_store_errors_carry_their_message():
    store = FailingSearchStore()
    store.publish(ANA, make_record("relay-a"), [])
    with TestClient(create_app(store), base_url="http://localhost:8787", headers=AUTH) as client:
        missing = client.get("/v1/handoffs/unknown")
        not_owner = publish(client, make_record("relay-b"))
        search = client.post("/v1/search", json={"query": "retry"})
    assert (missing.status_code, missing.json()) == (404, {"detail": "unknown"})
    assert (not_owner.status_code, not_owner.json()) == (403, {"detail": "other relay"})
    assert (search.status_code, search.json()) == (502, {"detail": "embedding failed: APIConnectionError"})


def test_mcp_tool_call_over_http_needs_no_session(client, store):
    # Stateless: an agent can call a tool without first opening a session.
    store.publish(ANA, make_record(), [])
    headers = {"accept": "application/json, text/event-stream", "content-type": "application/json"}
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": "get_handoff", "arguments": {"id": HANDOFF_ID}}}
    response = client.post("/mcp/", json=request, headers=headers)
    assert response.status_code == 200
    assert response.json()["result"]["content"][0]["text"].startswith(HEADER)


def test_service_host_setting_names_the_host_mcp_accepts(store, monkeypatch):
    monkeypatch.setenv("RELAY_SERVICE_HOST", "relay.example.com")
    with TestClient(create_app(store), base_url="http://relay.example.com", headers=AUTH) as client:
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


# --- authentication (plan D12, D16) ----------------------------------------------

MCP_HEADERS = {"accept": "application/json, text/event-stream", "content-type": "application/json"}
ROUTES = [
    ("POST", "/v1/handoffs", {"record": make_record().model_dump(mode="json"), "evidence": []}),
    ("POST", "/v1/handoffs/unpublish", {"tool": "codex", "session_id": "s1", "owner_relay_id": "relay-a"}),
    ("POST", "/v1/search", {}),
    ("GET", f"/v1/handoffs/{HANDOFF_ID}", None),
    ("POST", f"/v1/handoffs/{HANDOFF_ID}/evidence", {"event_ids": []}),
    ("POST", "/mcp/", {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
]


@pytest.fixture
def anonymous(store):
    with TestClient(create_app(store), base_url="http://localhost:8787") as client:
        yield client


@pytest.mark.parametrize("method, path, body", ROUTES)
@pytest.mark.parametrize("header", [None, "Bearer relay_" + "zz" * 21, ANA_TOKEN, "Basic " + ANA_TOKEN, "Bearer "])
def test_requests_without_a_valid_token_get_401(anonymous, store, method, path, body, header):
    headers = dict(MCP_HEADERS, **({"Authorization": header} if header is not None else {}))
    response = anonymous.request(method, path, json=body, headers=headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert store.records == {} and store.search_calls == []


def test_healthz_needs_no_token(anonymous):
    response = anonymous.get("/healthz")
    assert (response.status_code, response.json()) == (200, {"ok": True})


def test_another_teams_handoff_is_404_on_every_read_route(client, anonymous):
    events = [Event(id="e0001", kind="tool_result", timestamp=NOW, text="x")]
    publish(client, make_record(), events)
    bo = {"Authorization": f"Bearer {BO_TOKEN}"}
    assert anonymous.get(f"/v1/handoffs/{HANDOFF_ID}", headers=bo).status_code == 404
    assert anonymous.post(f"/v1/handoffs/{HANDOFF_ID}/evidence", json={"event_ids": ["e0001"]}, headers=bo).status_code == 404
    body = {"tool": "codex", "session_id": "s1", "owner_relay_id": "relay-a"}
    assert anonymous.post("/v1/handoffs/unpublish", json=body, headers=bo).status_code == 404
    assert client.get(f"/v1/handoffs/{HANDOFF_ID}").status_code == 200


def mcp_call(client, name: str, arguments: dict, headers: dict):
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    return client.post("/mcp/", json=request, headers=dict(MCP_HEADERS, **headers)).json()["result"]


def test_mcp_tools_act_as_the_calling_member(client, anonymous, store):
    publish(client, make_record())
    mine = mcp_call(anonymous, "get_handoff", {"id": HANDOFF_ID}, AUTH)
    assert mine["content"][0]["text"].startswith(HEADER)
    theirs = mcp_call(anonymous, "get_handoff", {"id": HANDOFF_ID}, {"Authorization": f"Bearer {BO_TOKEN}"})
    assert theirs["isError"] is True
    mcp_call(anonymous, "search_handoffs", {"query": "retry"}, {"Authorization": f"Bearer {BO_TOKEN}"})
    assert store.search_calls[-1][0] == "Bo"


@pytest.mark.parametrize("configured, host_header, status", [
    ("relay.example.com", "relay.example.com", 200),
    ("relay.example.com", "relay.example.com:443", 200),
    ("relay.example.com", "evil.example", 421),
    ("relay.example.com", "localhost:8787", 421),
    (None, "localhost", 200),          # behind a local proxy the Host header has no port
    (None, "127.0.0.1:8787", 200),
    (None, "relay.example.com", 421),
])
def test_mcp_answers_only_for_its_configured_host(store, monkeypatch, configured, host_header, status):
    if configured:
        monkeypatch.setenv("RELAY_SERVICE_HOST", configured)
    else:
        monkeypatch.delenv("RELAY_SERVICE_HOST", raising=False)
    with TestClient(create_app(store), base_url=f"http://{host_header}", headers=AUTH) as client:
        response = client.post("/mcp/", json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                               headers={"accept": "application/json, text/event-stream"})
    assert response.status_code == status


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_api_description_pages_are_not_served(anonymous, client, path):
    assert anonymous.get(path).status_code == 404
    assert client.get(path).status_code == 404
