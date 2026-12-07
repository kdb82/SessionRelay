from datetime import UTC, datetime

import httpx
import pytest
from fastapi.testclient import TestClient

from relay.common.events import Event
from relay.local.service_client import ServiceClient, ServiceError
from relay.service.app import create_app
from tests.fakes import ANA_TOKEN, BO_TOKEN, HANDOFF_ID, MemoryStore, make_record

NOW = datetime(2026, 12, 1, tzinfo=UTC)
EVENTS = [Event(id=f"e000{n}", kind="tool_result", timestamp=NOW, text=f"out {n}") for n in (1, 2)]


@pytest.fixture
def store() -> MemoryStore:
    return MemoryStore()


@pytest.fixture
def client(store: MemoryStore):
    """The client talking to the real service app, so a mismatch with its endpoints fails here."""
    with TestClient(create_app(store), base_url="http://localhost:8787") as http:
        yield ServiceClient("http://localhost:8787", token=ANA_TOKEN, http=http)


def stub(handler) -> ServiceClient:
    return ServiceClient("http://relay.test", http=httpx.Client(transport=httpx.MockTransport(handler)))


def test_publish_posts_record_and_returns_id(client: ServiceClient, store: MemoryStore):
    assert client.publish(make_record(), EVENTS) == HANDOFF_ID
    assert store.records[HANDOFF_ID] == make_record()
    assert store.events[HANDOFF_ID] == EVENTS


def test_search_parses_results(client: ServiceClient, store: MemoryStore):
    [result] = client.search("retry", ["src/a.py"], "github.com/o/n", 5)
    assert result.id == HANDOFF_ID and result.score == 0.9
    assert store.search_calls == [("Ana", "retry", ["src/a.py"], "github.com/o/n", 5)]


def test_get_handoff_parses_record(client: ServiceClient):
    client.publish(make_record(), EVENTS)
    assert client.get_handoff(HANDOFF_ID) == make_record()


def test_get_evidence_returns_requested_events(client: ServiceClient):
    client.publish(make_record(), EVENTS)
    assert client.get_evidence(HANDOFF_ID, ["e0002"]) == EVENTS[1:]


def test_unpublish_removes_the_handoff(client: ServiceClient, store: MemoryStore):
    client.publish(make_record("relay-a"), [])
    client.unpublish("codex", "s1", "relay-a")
    assert store.records == {}


def test_404_and_403_become_service_error(client: ServiceClient):
    with pytest.raises(ServiceError, match=f"not found: {HANDOFF_ID}"):
        client.get_handoff(HANDOFF_ID)
    client.publish(make_record("relay-a"), [])
    with pytest.raises(ServiceError, match="owned by another relay: other relay"):
        client.unpublish("codex", "s1", "relay-b")


def test_server_error_names_the_status():
    client = stub(lambda request: httpx.Response(502, json={"detail": "embedding failed: APIConnectionError"}))
    with pytest.raises(ServiceError, match="service error 502: embedding failed: APIConnectionError"):
        client.search("q", None, None, 10)


def test_connection_refused_becomes_service_error():
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(ServiceError, match=r"can't reach the shared service at http://relay.test \(ConnectError\)"):
        stub(refuse).search("q", None, None, 10)


def test_requests_go_under_the_base_url():
    seen: list[str] = []

    def record(request: httpx.Request):
        seen.append(f"{request.method} {request.url}")
        return httpx.Response(200, json={"results": []})

    ServiceClient("http://relay.test/", http=httpx.Client(transport=httpx.MockTransport(record))).search(
        None, None, None, 10)
    assert seen == ["POST http://relay.test/v1/search"]


def test_client_sends_the_bearer_token():
    seen: list[str | None] = []

    def record(request: httpx.Request):
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"results": []})

    transport = httpx.MockTransport(record)
    ServiceClient("http://relay.test", token=ANA_TOKEN, http=httpx.Client(transport=transport)).search(None, None, None, 10)
    ServiceClient("http://relay.test", http=httpx.Client(transport=transport)).search(None, None, None, 10)
    assert seen == [f"Bearer {ANA_TOKEN}", None]


def test_missing_token_is_a_readable_error(store: MemoryStore):
    with TestClient(create_app(store), base_url="http://localhost:8787") as http:
        with pytest.raises(ServiceError, match="not signed in to the team's service: set RELAY_TOKEN to your member token"):
            ServiceClient("http://localhost:8787", http=http).search("q", None, None, 10)


def test_rejected_token_says_it_was_not_accepted(store: MemoryStore):
    with TestClient(create_app(store), base_url="http://localhost:8787") as http:
        with pytest.raises(ServiceError, match="the team's service did not accept your member token; it may have been "
                                               "removed or rotated. Ask for a new one and set RELAY_TOKEN"):
            ServiceClient("http://localhost:8787", token="relay_" + "zz" * 21, http=http).search("q", None, None, 10)


def test_another_teams_handoff_reads_as_not_found(client: ServiceClient, store: MemoryStore):
    client.publish(make_record(), EVENTS)
    with TestClient(create_app(store), base_url="http://localhost:8787") as http:
        with pytest.raises(ServiceError, match="not found"):
            ServiceClient("http://localhost:8787", token=BO_TOKEN, http=http).get_handoff(HANDOFF_ID)
