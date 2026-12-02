import os
import re
from pathlib import Path

import pytest

from relay.local.adapters.base import get_adapter
from relay.local.adapters.claude_code import ClaudeCodeAdapter
from tests.conftest import FIXTURES, install_fixture

SID = "11111111-2222-3333-4444-555555555555"
FIXTURE = FIXTURES / "claude_code" / f"{SID}.jsonl"


def folder_name(cwd: Path) -> str:
    return re.sub(r"[^a-zA-Z0-9]", "-", str(cwd))


@pytest.fixture
def repo(tmp_path: Path, make_repo) -> Path:
    return make_repo(tmp_path / "repo")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "projects"


@pytest.fixture
def transcript(root: Path, repo: Path) -> Path:
    return install_fixture(FIXTURE, root / folder_name(repo) / f"{SID}.jsonl", repo)


def test_event_kinds_in_order(transcript: Path, root: Path):
    session = ClaudeCodeAdapter(root).read(transcript)
    assert [e.kind for e in session.events] == [
        "user_message", "reasoning", "assistant_message",
        "tool_call", "tool_result",
        "file_edit", "tool_result",
        "tool_call", "tool_result",
        "assistant_message", "assistant_message",
    ]


def test_ids_are_sequential(transcript: Path, root: Path):
    events = ClaudeCodeAdapter(root).read(transcript).events
    assert [e.id for e in events] == [f"e{i:04d}" for i in range(1, len(events) + 1)]


def test_bookkeeping_sidechain_and_meta_skipped(transcript: Path, root: Path):
    text = " ".join(e.text for e in ClaudeCodeAdapter(root).read(transcript).events)
    assert "BOOKKEEPING" not in text
    assert "SIDECHAIN TEXT" not in text
    assert "META CONTENT" not in text


def test_empty_thinking_is_skipped(transcript: Path, root: Path):
    events = ClaudeCodeAdapter(root).read(transcript).events
    assert [e.text for e in events if e.kind == "reasoning"] == ["The uploader fails on 503 responses."]


def test_tool_result_linked_to_call(transcript: Path, root: Path):
    events = ClaudeCodeAdapter(root).read(transcript).events
    call, result = events[3], events[4]
    assert (result.call_id, result.tool_name, result.path) == (call.call_id, "Read", call.path)
    assert result.text == "def upload(): send()"


def test_edit_tool_becomes_file_edit(transcript: Path, root: Path):
    edit = ClaudeCodeAdapter(root).read(transcript).events[5]
    assert edit.kind == "file_edit"
    assert edit.tool_name == "Edit"
    assert "retry(send)" in edit.text


def test_result_text_from_blocks_and_errors(transcript: Path, root: Path):
    events = ClaudeCodeAdapter(root).read(transcript).events
    assert events[6].text == "The file was updated."
    assert events[8].text == "[error] 1 failed"


def test_paths_relative_to_repo_root(transcript: Path, root: Path):
    events = ClaudeCodeAdapter(root).read(transcript).events
    assert events[3].path == "src/uploader.py"


def test_source_and_repo_info(transcript: Path, root: Path, repo: Path):
    session = ClaudeCodeAdapter(root).read(transcript)
    assert session.source.tool == "claude_code"
    assert session.source.session_id == SID
    assert session.source.models == ["claude-test-model"]  # "<synthetic>" is not a model
    assert session.source.author == "Test Author"
    assert session.source.started_at.isoformat() == "2026-11-20T10:01:00+00:00"
    assert session.source.ended_at.isoformat() == "2026-11-20T10:11:00+00:00"
    assert session.repo.branch == "main"
    assert session.repo_root == str(repo.resolve())


def test_missing_thinking_is_fine(transcript: Path, root: Path):
    lines = [line for line in transcript.read_text().splitlines() if '"thinking"' not in line]
    transcript.write_text("\n".join(lines) + "\n")
    events = ClaudeCodeAdapter(root).read(transcript).events
    assert "reasoning" not in [e.kind for e in events]


def test_truncated_last_line_is_skipped(transcript: Path, root: Path):
    before = ClaudeCodeAdapter(root).read(transcript).events
    with transcript.open("a") as f:
        f.write('{"type": "assistant", "message": {"content": [{"ty')
    assert ClaudeCodeAdapter(root).read(transcript).events == before


def test_find_matches_cwd(transcript: Path, root: Path, repo: Path, tmp_path: Path):
    other = tmp_path / "other"
    other.mkdir()
    install_fixture(FIXTURE, root / folder_name(other) / "aaaaaaaa-0000-0000-0000-000000000000.jsonl", other)
    newer = install_fixture(FIXTURE, root / folder_name(repo) / "bbbbbbbb-0000-0000-0000-000000000000.jsonl", repo)
    os.utime(transcript, (1_000_000_000, 1_000_000_000))

    found = ClaudeCodeAdapter(root).find(repo)
    assert [c.session_id for c in found] == [newer.stem, SID]
    assert found[0].first_user_message == "Add retry to the uploader"
    assert found[0].tool == "claude_code"


def test_find_with_no_transcripts(root: Path, repo: Path):
    assert ClaudeCodeAdapter(root).find(repo) == []


def test_get_adapter():
    assert get_adapter("claude_code").tool == "claude_code"
