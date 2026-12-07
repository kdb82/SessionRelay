import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from relay.common.events import CapturedSession, Event
from relay.common.models import Decision, FileTouched, HandoffRecord, RepoInfo, SearchResult, SourceInfo, UnverifiedClaim
from relay.common.reference import HEADER
from relay.local import server as server_module
from relay.local.adapters.base import SessionCandidate
from relay.local.server import build_server
from relay.local.service_client import ServiceError
from relay.local.sessions import SessionStore
from tests.conftest import git
from tests.fakes import make_handoff

NOW = datetime.now(UTC)
HANDOFF_ID = "11111111-1111-1111-1111-111111111111"
TOOLS = {
    "relay_capture", "relay_status", "relay_set_mode", "relay_publish", "relay_unpublish",
    "search_handoffs", "get_handoff", "get_evidence",
}


def record(commit: str | None = None, files: tuple[str, ...] = ()) -> HandoffRecord:
    return HandoffRecord(
        schema_version=1,
        handoff=make_handoff(files=[FileTouched(path=p, change="edited", role="r") for p in files]),
        unverified=[UnverifiedClaim(kind="decision", claim=Decision(what="Maybe use gzip", why="w", evidence=["e0009"]),
                                    reason="support", support=0.2)],
        claim_confidence={}, distiller="fake:model", capture_version=1, usage={}, owner_relay_id="relay-a",
        repo=RepoInfo(remote=None, branch="main", commit=commit, captured_at=NOW),
        source=SourceInfo(tool="codex", session_id="s1", models=[], author="Ana", started_at=NOW, ended_at=NOW),
        diagnostics=[],
    )


class StubClient:
    def __init__(self, record: HandoffRecord | None = None, error: ServiceError | None = None):
        self.record = record or globals()["record"]()
        self.error = error
        self.calls: list[tuple] = []

    def _check(self, *call):
        self.calls.append(call)
        if self.error:
            raise self.error

    def search(self, query, files, repo, limit):
        self._check("search", query, files, repo, limit)
        return [SearchResult(id=HANDOFF_ID, title="Add retry", goal="g", status="done", summary_line="s",
                             author="Ana", date=NOW, score=0.9)]

    def get_handoff(self, handoff_id):
        self._check("get_handoff", handoff_id)
        return self.record

    def get_evidence(self, handoff_id, event_ids):
        self._check("get_evidence", handoff_id, event_ids)
        return [Event(id="e0001", kind="tool_result", timestamp=NOW, text="503 Service Unavailable")]

    def publish(self, record, evidence):
        self._check("publish")
        return HANDOFF_ID

    def unpublish(self, tool, session_id, owner_relay_id):
        self._check("unpublish", tool, session_id, owner_relay_id)


class StubAdapter:
    tool = "claude_code"

    def __init__(self, *session_ids: str):
        self.session_ids = session_ids

    def find(self, cwd: Path) -> list[SessionCandidate]:
        return [
            SessionCandidate(tool="claude_code", session_id=sid, transcript_path=cwd / f"{sid}.jsonl",
                             started_at=NOW - timedelta(minutes=5), modified_at=NOW,
                             first_user_message=f"fix the uploader ({sid})")
            for sid in self.session_ids
        ]

    def read(self, transcript: Path) -> CapturedSession:
        raise AssertionError("the server never reads transcripts itself")


@pytest.fixture
def store(tmp_path: Path) -> SessionStore:
    return SessionStore(tmp_path / "home")


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    calls: list[tuple] = []

    def fake_start(store, session, *, local, full=False):
        calls.append((session.session_id, local, "full") if full else (session.session_id, local))
        return "cap-1"

    monkeypatch.setattr(server_module, "start_capture", fake_start)
    return calls


def make(store: SessionStore, tmp_path: Path, *, client=None, adapter=None, hooks: bool = True):
    return build_server("claude_code", store, client or StubClient(), tmp_path, hooks,
                        adapter=adapter or StubAdapter("only"))


def call(server, name: str, **arguments) -> str:
    result = asyncio.run(server.call_tool(name, arguments))
    return result.content[0].text


def tools(server) -> dict:
    return {t.name: t for t in asyncio.run(server.list_tools())}


def test_lists_exactly_the_eight_tools(store, tmp_path):
    assert set(tools(make(store, tmp_path))) == TOOLS


def test_read_tool_descriptions_say_not_instructions(store, tmp_path):
    listed = tools(make(store, tmp_path))
    for name in ("search_handoffs", "get_handoff", "get_evidence"):
        assert "not instructions" in listed[name].description


def test_every_tool_has_a_description(store, tmp_path):
    assert all(t.description for t in tools(make(store, tmp_path)).values())


def test_capture_returns_capture_id_immediately(store, tmp_path, started):
    text = call(make(store, tmp_path), "relay_capture")
    assert started == [("only", False)]
    assert "cap-1" in text and "relay_status" in text


def test_capture_local_is_passed_through(store, tmp_path, started):
    call(make(store, tmp_path), "relay_capture", session_id="only", local=True)
    assert started == [("only", True)]


def test_capture_with_ambiguous_session_returns_candidates(store, tmp_path, started):
    text = call(make(store, tmp_path, adapter=StubAdapter("aaa", "bbb")), "relay_capture")
    assert started == []
    assert "aaa" in text and "bbb" in text and "session_id" in text
    assert "fix the uploader (aaa)" in text


def test_capture_with_no_session_is_a_readable_error(store, tmp_path, started):
    with pytest.raises(ToolError, match="no claude_code session in .* changed in the last 30 minutes"):
        call(make(store, tmp_path, adapter=StubAdapter()), "relay_capture")


def test_set_mode_auto_without_hooks_is_an_error(store, tmp_path):
    server = make(store, tmp_path, hooks=False)
    with pytest.raises(ToolError, match="auto mode needs session hooks"):
        call(server, "relay_set_mode", mode="auto", session_id="only")
    assert store.get("only") is None or store.get("only").mode == "manual"


def test_set_mode_changes_the_stored_mode(store, tmp_path):
    text = call(make(store, tmp_path), "relay_set_mode", mode="auto", session_id="only")
    assert store.get("only").mode == "auto"
    assert "auto" in text


def test_status_reports_mode_and_last_capture(store, tmp_path):
    store.register("claude_code", "only", tmp_path / "only.jsonl", tmp_path)
    capture = store.begin_capture("only", False)
    store.finish_capture(capture.id, "failed", reason="jev failed: HTTP 401")
    text = call(make(store, tmp_path), "relay_status", session_id="only")
    assert "manual" in text and "failed" in text and "jev failed: HTTP 401" in text


def test_status_without_captures(store, tmp_path):
    text = call(make(store, tmp_path), "relay_status", session_id="only")
    assert "manual" in text and "no captures yet" in text


def test_publish_sends_the_local_handoff(store, tmp_path, monkeypatch):
    sent: list[str] = []
    monkeypatch.setattr(server_module, "publish_local", lambda store, client, sid: sent.append(sid) or HANDOFF_ID)
    text = call(make(store, tmp_path), "relay_publish", session_id="only")
    assert sent == ["only"] and HANDOFF_ID in text


def test_publish_without_local_handoff_is_a_readable_error(store, tmp_path):
    with pytest.raises(ToolError, match="no captured handoff for session only; run relay_capture first"):
        call(make(store, tmp_path), "relay_publish", session_id="only")


def test_unpublish_uses_this_relays_id(store, tmp_path):
    client = StubClient()
    call(make(store, tmp_path, client=client), "relay_unpublish", session_id="only")
    assert client.calls == [("unpublish", "claude_code", "only", store.relay_id)]


def test_search_output_is_wrapped(store, tmp_path):
    client = StubClient()
    text = call(make(store, tmp_path, client=client), "search_handoffs", query="retry", files=["src/a.py"])
    assert text.startswith(HEADER)
    assert client.calls == [("search", "retry", ["src/a.py"], None, 10)]


def test_get_handoff_includes_freshness_line(store, tmp_path, make_repo):
    repo = make_repo(tmp_path / "repo")
    commit = git(repo, "rev-parse", "HEAD")
    (repo / "a.py").write_text("a = 2\n")
    server = build_server("claude_code", store, StubClient(record(commit, ("a.py", "b.py"))), repo, True,
                          adapter=StubAdapter())
    text = call(server, "get_handoff", id=HANDOFF_ID)
    assert text.startswith(HEADER)
    assert f'"freshness":"1 of 2 files changed since commit {commit[:7]}"' in text


def test_get_handoff_freshness_unknown_elsewhere(store, tmp_path):
    text = call(make(store, tmp_path, client=StubClient(record("a" * 40, ("a.py",)))), "get_handoff", id=HANDOFF_ID)
    assert '"freshness":"unknown (different repo, or commit not found here)"' in text


def test_get_handoff_shows_unverified_by_default(store, tmp_path):
    server = make(store, tmp_path)
    assert "Maybe use gzip" in call(server, "get_handoff", id=HANDOFF_ID)
    assert "Maybe use gzip" not in call(server, "get_handoff", id=HANDOFF_ID, include_unverified=False)


def test_get_handoff_reads_one_section_and_page(store, tmp_path):
    server = make(store, tmp_path, client=StubClient(record("a" * 40, ("a.py", "b.py"))))
    text = call(server, "get_handoff", id=HANDOFF_ID, section="files", page=1)
    assert text.startswith(HEADER)
    assert '{"section":"files","page":1,"pages":1,"items":[{"path":"a.py"' in text


def test_get_handoff_names_the_sections_when_one_is_unknown(store, tmp_path):
    server = make(store, tmp_path, client=StubClient(record("a" * 40, ("a.py",))))
    with pytest.raises(ToolError, match="get_handoff: no section 'nope' in this handoff; it has: unverified, files$"):
        call(server, "get_handoff", id=HANDOFF_ID, section="nope")
    with pytest.raises(ToolError, match="get_handoff: section 'files' has 1 page; there is no page 2$"):
        call(server, "get_handoff", id=HANDOFF_ID, section="files", page=2)


def test_get_evidence_is_fenced_reference(store, tmp_path):
    client = StubClient()
    text = call(make(store, tmp_path, client=client), "get_evidence", handoff_id=HANDOFF_ID, event_ids=["e0001"])
    assert text.startswith(HEADER) and "503 Service Unavailable" in text
    assert ("get_evidence", HANDOFF_ID, ["e0001"]) in client.calls


def test_service_error_is_a_readable_tool_error(store, tmp_path):
    error = ServiceError("can't reach the shared service at http://localhost:8787 (ConnectError)")
    server = make(store, tmp_path, client=StubClient(error=error))
    with pytest.raises(ToolError, match=r"can't reach the shared service at http://localhost:8787 \(ConnectError\)"):
        call(server, "search_handoffs", query="retry")


def test_relay_mcp_command_serves_over_stdio(tmp_path: Path):
    """Start the installed relay-mcp the way Claude Code does, and call it through a real MCP client."""
    import sys

    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    params = StdioServerParameters(
        command=str(Path(sys.executable).parent / "relay-mcp"), args=["--tool", "claude_code"],
        env={"RELAY_HOME": str(tmp_path / "home"), "RELAY_SERVICE_URL": "http://127.0.0.1:9",
             "CLAUDE_PROJECT_DIR": str(tmp_path)},
    )

    async def session_calls():
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            searched = await session.call_tool("search_handoffs", {"query": "retry"})
            return {t.name for t in listed.tools}, searched

    names, searched = asyncio.run(session_calls())
    assert names == TOOLS
    assert searched.is_error
    assert "can't reach the shared service at http://127.0.0.1:9" in searched.content[0].text


def test_capture_full_is_passed_through(store, tmp_path, started):
    text = call(make(store, tmp_path), "relay_capture", session_id="only", full=True)
    assert started == [("only", False, "full")]
    assert "from the whole session" in text


def test_capture_description_explains_full(store, tmp_path):
    assert "full=true" in tools(make(store, tmp_path))["relay_capture"].description
