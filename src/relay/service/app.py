"""The shared service: JSON endpoints for local relays, plus MCP over HTTP for agents.

JSON endpoints (plan D2), used only by local relays:
  POST /v1/handoffs                 publish   {"record", "evidence"} -> {"id"}
  POST /v1/handoffs/unpublish       remove    {"tool", "session_id", "owner_relay_id"} -> 204
  POST /v1/search                   search    {"query", "files", "repo", "limit"} -> {"results"}
  GET  /v1/handoffs/{id}            fetch     -> HandoffRecord
  POST /v1/handoffs/{id}/evidence   evidence  {"event_ids"} -> {"events"}

MCP over HTTP at /mcp, with the three read tools only. Publishing and removing are not
agent tools (spec §4).

Every route above needs a member's token in "Authorization: Bearer <token>" (plan D12, D16),
and acts as that member: it sees and changes only their team's handoffs. GET /healthz is the
only open route.
"""

import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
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
from relay.service.store import HandoffStore, Member, NotFound, NotOwner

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


def build_mcp_server(store: HandoffStore, current_member: Callable[[], Member]) -> MCPServer:
    """The three read tools. Each call acts as current_member(), the member whose token the request carried."""
    server = MCPServer("session-relay")

    @server.tool(description=SEARCH_HANDOFFS_DESCRIPTION)
    def search_handoffs(
        query: str | None = None, files: list[str] | None = None, repo: str | None = None, limit: int = 10
    ) -> str:
        return render_search(store.search(current_member(), query, files, repo, limit))

    @server.tool(description=GET_HANDOFF_DESCRIPTION)
    def get_handoff(id: str, include_unverified: bool = True, section: str | None = None, page: int = 1) -> str:
        record = store.get(current_member(), id)
        try:
            return render_handoff(id, record, include_unverified=include_unverified, section=section, page=page)
        except LookupError as error:  # a section or page the handoff does not have: tell the agent which exist
            raise ToolError(str(error)) from error

    @server.tool(description=GET_EVIDENCE_DESCRIPTION)
    def get_evidence(handoff_id: str, event_ids: list[str]) -> str:
        member = current_member()
        return render_evidence(handoff_id, store.get(member, handoff_id), store.evidence(member, handoff_id, event_ids))

    return server


def create_app(store: HandoffStore) -> FastAPI:
    mcp_member: ContextVar[Member] = ContextVar("mcp_member")
    mcp_server = build_mcp_server(store, mcp_member.get)
    host = os.environ.get("RELAY_SERVICE_HOST", "127.0.0.1")
    mcp_app = mcp_server.streamable_http_app(
        streamable_http_path="/",
        stateless_http=True,
        json_response=True,
        host=host,
        transport_security=_host_check(host),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with mcp_server.session_manager.run():
            yield

    # No /docs, /redoc or /openapi.json: /healthz is the only route open without a token (plan D16).
    app = FastAPI(title="Session Relay", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    def signed_in(authorization: str | None = Header(default=None)) -> Member:
        member = _member_for(store, authorization)
        if member is None:
            raise HTTPException(status_code=401, detail=_NOT_SIGNED_IN, headers={"WWW-Authenticate": "Bearer"})
        return member

    async def mcp_with_auth(scope, receive, send):
        """The MCP app, reached only with a valid token; its tools then act as that member."""
        if scope["type"] != "http":
            return await mcp_app(scope, receive, send)
        headers = {name.lower(): value for name, value in scope.get("headers", [])}
        member = _member_for(store, headers.get(b"authorization", b"").decode("latin-1") or None)
        if member is None:
            response = Response(status_code=401, content=_NOT_SIGNED_IN, headers={"WWW-Authenticate": "Bearer"})
            return await response(scope, receive, send)
        mcp_member.set(member)
        await mcp_app(scope, receive, send)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True}

    @app.post("/v1/handoffs")
    def publish(body: PublishBody, member: Member = Depends(signed_in)) -> dict:
        return {"id": _call(store.publish, member, body.record, body.evidence)}

    @app.post("/v1/handoffs/unpublish", status_code=204)
    def unpublish(body: UnpublishBody, member: Member = Depends(signed_in)) -> Response:
        _call(store.unpublish, member, body.tool, body.session_id, body.owner_relay_id)
        return Response(status_code=204)

    @app.post("/v1/search")
    def search(body: SearchBody, member: Member = Depends(signed_in)) -> dict[str, list[SearchResult]]:
        return {"results": _call(store.search, member, body.query, body.files, body.repo, body.limit)}

    @app.get("/v1/handoffs/{handoff_id}")
    def get(handoff_id: str, member: Member = Depends(signed_in)) -> HandoffRecord:
        return _call(store.get, member, handoff_id)

    @app.post("/v1/handoffs/{handoff_id}/evidence")
    def evidence(handoff_id: str, body: EvidenceBody, member: Member = Depends(signed_in)) -> dict[str, list[Event]]:
        return {"events": _call(store.evidence, member, handoff_id, body.event_ids)}

    app.mount("/mcp", mcp_with_auth)
    app.add_middleware(_McpWithoutSlash)
    return app


class _McpWithoutSlash:
    """Serves `/mcp` as `/mcp/`. Left to the router, `/mcp` is answered with a redirect built
    from what the service sees, and behind the HTTPS proxy that is an http:// address: a client
    that followed it would send its token unencrypted (plan D39)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] == "/mcp":
            scope = {**scope, "path": "/mcp/", "raw_path": b"/mcp/"}
        await self.app(scope, receive, send)


def main() -> None:
    import uvicorn

    dsn = os.environ["DATABASE_URL"]
    store = HandoffStore(dsn, OpenAIEmbedder(os.environ.get("OPENAI_API_KEY", "")))
    store.init_schema()
    uvicorn.run(create_app(store), host=os.environ.get("RELAY_LISTEN", "0.0.0.0"), port=PORT)


_LOCAL_NAMES = ["127.0.0.1", "localhost", "[::1]"]


def _host_check(host: str) -> TransportSecuritySettings:
    """The MCP endpoint answers only for its own name: the configured public host, or this
    machine's local names when none is set. The port is optional, since a proxy in front
    forwards the Host header without one."""
    names = _LOCAL_NAMES if host in ("127.0.0.1", "localhost", "::1") else [host]
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[form for name in names for form in (name, f"{name}:*")],
        allowed_origins=[f"{scheme}://{form}" for name in names for form in (name, f"{name}:*")
                         for scheme in ("http", "https")],
    )


_NOT_SIGNED_IN = "a member token is required: send it as 'Authorization: Bearer <token>'"


def _member_for(store: HandoffStore, authorization: str | None) -> Member | None:
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return store.authenticate(token.strip())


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
