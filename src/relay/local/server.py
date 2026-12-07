"""The local relay: a stdio MCP server, one per coding tool (spec §4, §7, §8).

Five tools manage this machine's sessions (capture, status, mode, publish, unpublish);
three read the shared service (search_handoffs, get_handoff, get_evidence). The tool
descriptions are how agents learn when to call each one.

A tool called without a session_id works out the session from the folder: the only
transcript there that changed in the last 30 minutes. When there are several, it lists
them and asks for a call with an explicit session_id. Failures come back as one readable
line, never a stack trace.
"""

import argparse
import functools
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from relay.common.models import HandoffRecord, Tool
from relay.common.reference import (
    GET_EVIDENCE_DESCRIPTION,
    GET_HANDOFF_DESCRIPTION,
    SEARCH_HANDOFFS_DESCRIPTION,
    render_evidence,
    render_handoff,
    render_search,
)
from relay.local.adapters.base import Adapter, SessionCandidate, get_adapter
from relay.local.capture import publish_local, start_capture
from relay.local.config import load_config
from relay.local.git import changed_since
from relay.local.service_client import ServiceClient, ServiceError
from relay.local.sessions import Capture, NoSessionFound, Session, SessionStore

CAPTURE_DESCRIPTION = (
    "Turn this coding session into a handoff your teammates' agents can find. Call it when the "
    "user asks to hand off, share or save this session's context. Runs in the background and "
    "returns a capture ID at once. A later capture of the same session adds only what is new "
    "to the earlier handoff. Set local=true to keep the result on this machine until "
    "relay_publish is called. Set full=true to rebuild the handoff from the whole session."
)
STATUS_DESCRIPTION = (
    "Show this session's capture mode and whether its last capture is running, done or failed "
    "(with the reason)."
)
SET_MODE_DESCRIPTION = (
    "Set this session's capture mode. 'manual' captures only when relay_capture is called. "
    "'auto' also captures when the session ends or is compacted. Switch to 'auto' only when "
    "the user asks."
)
PUBLISH_DESCRIPTION = "Send a handoff that was captured with local=true to the shared service."
UNPUBLISH_DESCRIPTION = "Remove this session's handoff from the shared service."
LOCAL_GET_HANDOFF_DESCRIPTION = (
    GET_HANDOFF_DESCRIPTION + " Also notes how many of its files changed since it was captured."
)

_READABLE_ERRORS = (ServiceError, NoSessionFound, LookupError)


def build_server(tool: Tool, store: SessionStore, client: ServiceClient, cwd: Path, hooks_available: bool,
                 *, adapter: Adapter | None = None) -> MCPServer:
    adapter = adapter or get_adapter(tool)
    server = MCPServer("session-relay")

    def resolve(session_id: str | None) -> Session:
        found = store.resolve(tool, cwd, session_id, adapter, datetime.now(UTC))
        if isinstance(found, list):
            raise _Ambiguous(found)
        return found

    @server.tool(description=CAPTURE_DESCRIPTION)
    @_readable
    def relay_capture(session_id: str | None = None, local: bool = False, full: bool = False) -> str:
        session = resolve(session_id)
        capture_id = start_capture(store, session, local=local, full=full)
        where = "kept on this machine until relay_publish" if local else "published when it finishes"
        scope = " It is being rebuilt from the whole session." if full else ""
        return (f"Capture {capture_id} started for {tool} session {session.session_id}; the handoff will be "
                f"{where}.{scope} Call relay_status to check on it.")

    @server.tool(description=STATUS_DESCRIPTION)
    @_readable
    def relay_status(session_id: str | None = None) -> str:
        session = resolve(session_id)
        return f"Session {session.session_id}: mode {session.mode}. {_describe(store.last_capture(session.session_id))}"

    @server.tool(description=SET_MODE_DESCRIPTION)
    @_readable
    def relay_set_mode(mode: Literal["manual", "auto"], session_id: str | None = None) -> str:
        if mode == "auto" and not hooks_available:
            raise ToolError(
                f"auto mode needs session hooks, which aren't set up for {tool}. "
                "Capture with relay_capture instead."
            )
        session = resolve(session_id)
        store.set_mode(session.session_id, mode)
        return f"Session {session.session_id}: mode is now {mode}."

    @server.tool(description=PUBLISH_DESCRIPTION)
    @_readable
    def relay_publish(session_id: str) -> str:
        handoff_id = publish_local(store, client, session_id)
        return f"Published session {session_id} as handoff {handoff_id}."

    @server.tool(description=UNPUBLISH_DESCRIPTION)
    @_readable
    def relay_unpublish(session_id: str) -> str:
        known = store.get(session_id)
        client.unpublish(known.tool if known else tool, session_id, store.relay_id)
        return f"Removed the handoff for session {session_id} from the shared service."

    @server.tool(description=SEARCH_HANDOFFS_DESCRIPTION)
    @_readable
    def search_handoffs(query: str | None = None, files: list[str] | None = None, repo: str | None = None,
                        limit: int = 10) -> str:
        return render_search(client.search(query, files, repo, limit))

    @server.tool(description=LOCAL_GET_HANDOFF_DESCRIPTION)
    @_readable
    def get_handoff(id: str, include_unverified: bool = True, section: str | None = None, page: int = 1) -> str:
        record = client.get_handoff(id)
        return render_handoff(
            id, record, include_unverified=include_unverified, freshness=_freshness(cwd, record),
            section=section, page=page,
        )

    @server.tool(description=GET_EVIDENCE_DESCRIPTION)
    @_readable
    def get_evidence(handoff_id: str, event_ids: list[str]) -> str:
        return render_evidence(handoff_id, client.get_handoff(handoff_id), client.get_evidence(handoff_id, event_ids))

    return server


def main() -> None:
    parser = argparse.ArgumentParser(prog="relay-mcp", description="Session Relay's local MCP server")
    parser.add_argument("--tool", choices=["claude_code", "codex"], required=True)
    args = parser.parse_args()

    config = load_config()
    # Claude Code tells a stdio server its project folder; Codex starts it in the session's folder.
    cwd = Path(os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd())
    server = build_server(args.tool, SessionStore(config.home), ServiceClient(config.service_url, token=os.environ.get("RELAY_TOKEN")), cwd,
                          hooks_available=True)
    server.run("stdio")


# --- private -------------------------------------------------------------------

class _Ambiguous(Exception):
    def __init__(self, candidates: list[SessionCandidate]):
        self.candidates = candidates


def _readable(function):
    """Known failures become one plain line for the agent; ambiguity becomes a list to choose from."""

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except _Ambiguous as ambiguous:
            return _choices(ambiguous.candidates)
        except _READABLE_ERRORS as error:
            raise ToolError(str(error)) from error

    return wrapper


def _choices(candidates: list[SessionCandidate]) -> str:
    lines = [
        f"- {c.session_id} ({c.tool}, started {c.started_at:%Y-%m-%d %H:%M} UTC): \"{c.first_user_message}\""
        for c in candidates
    ]
    return ("Several sessions in this folder changed in the last 30 minutes. Nothing was done. "
            "Call again with session_id set to one of:\n" + "\n".join(lines))


def _describe(capture: Capture | None) -> str:
    if capture is None:
        return "There are no captures yet."
    head = f"Last capture ({capture.id}, version {capture.version})"
    if capture.status == "running":
        return f"{head} is running."
    if capture.status == "failed":
        return f"{head} failed: {capture.reason}"
    if capture.handoff_id:
        return f"{head} is done and published as handoff {capture.handoff_id}."
    return f"{head} is done and kept on this machine; call relay_publish to share it."


def _freshness(cwd: Path, record: HandoffRecord) -> str:
    paths = sorted({f.path for f in record.handoff.files})
    changed = changed_since(cwd, record.repo.remote, record.repo.commit, paths)
    if changed is None or record.repo.commit is None:
        return "unknown (different repo, or commit not found here)"
    return f"{changed} of {len(paths)} files changed since commit {record.repo.commit[:7]}"
