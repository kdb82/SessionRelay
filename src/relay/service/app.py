"""The shared service: JSON endpoints for local relays, plus MCP over HTTP for agents.

JSON endpoints (plan D2), used only by local relays:
  POST /v1/handoffs                 publish   {"record", "evidence"} -> {"id"}
  POST /v1/handoffs/unpublish       remove    {"tool", "session_id", "owner_relay_id"} -> 204
  POST /v1/search                   search    {"query", "files", "repo", "limit"} -> {"results"}
  GET  /v1/handoffs/{id}            fetch     -> HandoffRecord
  POST /v1/handoffs/{id}/evidence   evidence  {"event_ids"} -> {"events"}

MCP over HTTP at /mcp, with the three read tools only. Publishing and removing are not
agent tools (spec §4).
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel

from relay.common.events import Event
from relay.common.models import HandoffRecord, SearchResult
from relay.common.reference import (
    GET_EVIDENCE_DESCRIPTION,
    GET_HANDOFF_DESCRIPTION,
    SEARCH_HANDOFFS_DESCRIPTION,
    render_evidence,
    render_handoff,
    render_search,
)
from relay.service.embeddings import EmbeddingError, OpenAIEmbedder
from relay.service.store import HandoffStore, NotFound, NotOwner

PORT = 8787


class PublishBody(BaseModel):
    record: HandoffRecord
    evidence: list[Event]


class UnpublishBody(BaseModel):
    tool: str
    session_id: str
    owner_relay_id: str


class SearchBody(BaseModel):
    query: str | None = None
    files: list[str] | None = None
    repo: str | None = None
    limit: int = 10


class EvidenceBody(BaseModel):
    event_ids: list[str]


def build_mcp_server(store: HandoffStore) -> MCPServer:
    server = MCPServer("session-relay")

    @server.tool(description=SEARCH_HANDOFFS_DESCRIPTION)
    def search_handoffs(
        query: str | None = None, files: list[str] | None = None, repo: str | None = None, limit: int = 10
    ) -> str:
        return render_search(store.search(query, files, repo, limit))

    @server.tool(description=GET_HANDOFF_DESCRIPTION)
    def get_handoff(id: str, include_unverified: bool = False) -> str:
        return render_handoff(id, store.get(id), include_unverified=include_unverified)

    @server.tool(description=GET_EVIDENCE_DESCRIPTION)
    def get_evidence(handoff_id: str, event_ids: list[str]) -> str:
        return render_evidence(handoff_id, store.get(handoff_id), store.evidence(handoff_id, event_ids))

    return server


def create_app(store: HandoffStore) -> FastAPI:
    mcp_server = build_mcp_server(store)
    mcp_app = mcp_server.streamable_http_app(
        streamable_http_path="/",
        stateless_http=True,
        json_response=True,
        host=os.environ.get("RELAY_SERVICE_HOST", "127.0.0.1"),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with mcp_server.session_manager.run():
            yield

    app = FastAPI(title="Session Relay", lifespan=lifespan)

    @app.post("/v1/handoffs")
    def publish(body: PublishBody) -> dict:
        return {"id": _call(store.publish, body.record, body.evidence)}

    @app.post("/v1/handoffs/unpublish", status_code=204)
    def unpublish(body: UnpublishBody) -> Response:
        _call(store.unpublish, body.tool, body.session_id, body.owner_relay_id)
        return Response(status_code=204)

    @app.post("/v1/search")
    def search(body: SearchBody) -> dict[str, list[SearchResult]]:
        return {"results": _call(store.search, body.query, body.files, body.repo, body.limit)}

    @app.get("/v1/handoffs/{handoff_id}")
    def get(handoff_id: str) -> HandoffRecord:
        return _call(store.get, handoff_id)

    @app.post("/v1/handoffs/{handoff_id}/evidence")
    def evidence(handoff_id: str, body: EvidenceBody) -> dict[str, list[Event]]:
        return {"events": _call(store.evidence, handoff_id, body.event_ids)}

    app.mount("/mcp", mcp_app)
    return app


def main() -> None:
    import uvicorn

    dsn = os.environ["DATABASE_URL"]
    store = HandoffStore(dsn, OpenAIEmbedder(os.environ.get("OPENAI_API_KEY", "")))
    store.init_schema()
    uvicorn.run(create_app(store), host=os.environ.get("RELAY_LISTEN", "0.0.0.0"), port=PORT)


def _call(method, *args):
    """Store errors become HTTP errors the local relay can read."""
    try:
        return method(*args)
    except NotFound as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except NotOwner as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    except EmbeddingError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
