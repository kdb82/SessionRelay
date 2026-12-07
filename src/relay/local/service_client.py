"""The only local file that talks to the shared service (plan D2, Task 15's endpoints).

Every request carries the member's token (plan D12), which callers read from the
RELAY_TOKEN environment variable. Every failure becomes a ServiceError whose message a
person or an agent can read: the service can't be reached, the token is missing or wrong,
the handoff isn't there (or belongs to another team), another relay owns it, or the
service itself failed.
"""

from typing import Any

import httpx
from pydantic import TypeAdapter

from relay.common.events import Event
from relay.common.models import HandoffRecord, SearchResult

_RESULTS = TypeAdapter(list[SearchResult])
_EVENTS = TypeAdapter(list[Event])
_STATUS_LABELS = {403: "owned by another relay", 404: "not found"}


class ServiceError(Exception):
    pass


class ServiceClient:
    def __init__(self, base_url: str, timeout: float = 30.0, *, token: str | None = None,
                 http: httpx.Client | None = None):
        self.base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._http = http or httpx.Client(timeout=timeout)

    def publish(self, record: HandoffRecord, evidence: list[Event]) -> str:
        body = {"record": record.model_dump(mode="json"), "evidence": _EVENTS.dump_python(evidence, mode="json")}
        return self._call("POST", "/v1/handoffs", body)["id"]

    def unpublish(self, tool: str, session_id: str, owner_relay_id: str) -> None:
        body = {"tool": tool, "session_id": session_id, "owner_relay_id": owner_relay_id}
        self._call("POST", "/v1/handoffs/unpublish", body)

    def search(self, query: str | None, files: list[str] | None, repo: str | None, limit: int) -> list[SearchResult]:
        body = {"query": query, "files": files, "repo": repo, "limit": limit}
        return _RESULTS.validate_python(self._call("POST", "/v1/search", body)["results"])

    def get_handoff(self, handoff_id: str) -> HandoffRecord:
        return HandoffRecord.model_validate(self._call("GET", f"/v1/handoffs/{handoff_id}"))

    def get_evidence(self, handoff_id: str, event_ids: list[str]) -> list[Event]:
        body = {"event_ids": event_ids}
        return _EVENTS.validate_python(self._call("POST", f"/v1/handoffs/{handoff_id}/evidence", body)["events"])

    def _call(self, method: str, path: str, body: dict | None = None) -> Any:
        try:
            response = self._http.request(method, self.base_url + path, json=body, headers=self._headers)
        except httpx.HTTPError as error:
            raise ServiceError(
                f"can't reach the shared service at {self.base_url} ({type(error).__name__})"
            ) from error
        if response.is_success:
            return response.json() if response.content else None
        if response.status_code == 401:
            if self._headers:
                raise ServiceError(
                    "the team's service did not accept your member token; it may have been removed or "
                    "rotated. Ask for a new one and set RELAY_TOKEN"
                )
            raise ServiceError("not signed in to the team's service: set RELAY_TOKEN to your member token")
        detail = _detail(response)
        label = _STATUS_LABELS.get(response.status_code, f"service error {response.status_code}")
        raise ServiceError(f"{label}: {detail}")


def _detail(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    return str(detail) if detail else response.text[:300]
