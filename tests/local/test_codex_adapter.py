import os
from pathlib import Path

import pytest

from relay.local.adapters.base import get_adapter
from relay.local.adapters.codex import CodexAdapter
from tests.conftest import FIXTURES, install_fixture

SID = "019a0000-aaaa-7bbb-8ccc-dddddddddddd"
FILE_NAME = f"rollout-2026-11-21T09-00-00-{SID}.jsonl"
FIXTURE = FIXTURES / "codex" / FILE_NAME


@pytest.fixture
def repo(tmp_path: Path, make_repo) -> Path:
    return make_repo(tmp_path / "repo")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "sessions"


@pytest.fixture
def transcript(root: Path, repo: Path) -> Path:
    return install_fixture(FIXTURE, root / "2026" / "11" / "21" / FILE_NAME, repo)


def test_event_kinds_in_order(transcript: Path, root: Path):
    session = CodexAdapter(root).read(transcript)
    assert [e.kind for e in session.events] == [
        "user_message", "reasoning", "assistant_message",
        "tool_call", "tool_result",
        "file_edit", "tool_result",
        "tool_call", "tool_result",
        "assistant_message",
    ]


def test_ids_are_sequential(transcript: Path, root: Path):
    events = CodexAdapter(root).read(transcript).events
    assert [e.id for e in events] == [f"e{i:04d}" for i in range(1, len(events) + 1)]


def test_injected_context_and_developer_messages_skipped(transcript: Path, root: Path):
    text = " ".join(e.text for e in CodexAdapter(root).read(transcript).events)
    assert "DEVELOPER INSTRUCTIONS" not in text
    assert "ENV DETAILS" not in text
    assert "OLD FORMAT ENV" not in text


def test_encrypted_reasoning_is_skipped(transcript: Path, root: Path):
    events = CodexAdapter(root).read(transcript).events
    assert [e.text for e in events if e.kind == "reasoning"] == ["The uploader fails on 503 responses."]
    assert "ENCRYPTED ONLY" not in " ".join(e.text for e in events)


def test_tool_output_linked_to_call(transcript: Path, root: Path):
    events = CodexAdapter(root).read(transcript).events
    call, result = events[3], events[4]
    assert (result.call_id, result.tool_name) == (call.call_id, "exec")
    assert result.text == "def upload(): send()"


def test_patch_becomes_file_edit_with_path(transcript: Path, root: Path):
    events = CodexAdapter(root).read(transcript).events
    edit, result = events[5], events[6]
    assert edit.kind == "file_edit"
    assert edit.path == "src/uploader.py"
    assert result.path == "src/uploader.py"
    assert result.text == "Success. Updated src/uploader.py"


def test_function_call_and_output(transcript: Path, root: Path):
    events = CodexAdapter(root).read(transcript).events
    assert events[7].text == 'wait {"cell_id": "1"}'
    assert events[8].text == "done"


def test_source_and_repo_info(transcript: Path, root: Path):
    session = CodexAdapter(root).read(transcript)
    assert session.source.tool == "codex"
    assert session.source.session_id == SID
    assert session.source.models == ["gpt-test-model"]
    assert session.source.author == "Test Author"
    assert session.repo.branch == "main"


def test_truncated_last_line_is_skipped(transcript: Path, root: Path):
    before = CodexAdapter(root).read(transcript).events
    with transcript.open("a") as f:
        f.write('{"type": "response_item", "payload": {"ty')
    assert CodexAdapter(root).read(transcript).events == before


def test_find_matches_session_meta_cwd(transcript: Path, root: Path, repo: Path, tmp_path: Path):
    other = tmp_path / "other"
    other.mkdir()
    install_fixture(FIXTURE, root / "2026" / "11" / "20" / "rollout-2026-11-20T00-00-00-other.jsonl", other)
    newer = install_fixture(FIXTURE, root / "2026" / "11" / "22" / "rollout-2026-11-22T00-00-00-newer.jsonl", repo)
    os.utime(transcript, (1_000_000_000, 1_000_000_000))

    found = CodexAdapter(root).find(repo)
    assert [c.transcript_path for c in found] == [newer, transcript]
    assert found[1].session_id == SID
    assert found[1].first_user_message == "Add retry to the uploader"


def test_get_adapter():
    assert get_adapter("codex").tool == "codex"
