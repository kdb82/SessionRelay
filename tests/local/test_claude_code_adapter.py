import json
import os
import re
from datetime import UTC, datetime, timedelta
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


# --- inline transcripts ------------------------------------------------------------

def line(role: str, content, *, cwd: Path | None = None, timestamp: str | None = "2026-11-20T10:00:00Z", **extra) -> dict:
    value = {"type": role, "message": {"role": role, "content": content}, **extra}
    if cwd is not None:
        value["cwd"] = str(cwd)
    if timestamp is not None:
        value["timestamp"] = timestamp
    return value


def write_transcript(path: Path, lines: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(item) + "\n" for item in lines))
    return path


def test_event_timestamps_come_from_each_line(transcript: Path, root: Path):
    events = ClaudeCodeAdapter(root).read(transcript).events
    assert [e.timestamp.strftime("%H:%M") for e in events] == [
        "10:01", "10:02", "10:03", "10:04", "10:05", "10:06", "10:07", "10:08", "10:09", "10:11", "10:11",
    ]


def test_message_kind_follows_the_role(tmp_path: Path, repo: Path):
    path = write_transcript(tmp_path / "t.jsonl", [
        line("user", [{"type": "text", "text": "Please fix the bug"}], cwd=repo),
        line("assistant", "A plain string reply", cwd=repo),
    ])
    events = ClaudeCodeAdapter(tmp_path).read(path).events
    assert [(e.kind, e.text) for e in events] == [
        ("user_message", "Please fix the bug"),
        ("assistant_message", "A plain string reply"),
    ]


def test_lines_and_blocks_without_text_add_no_event(tmp_path: Path, repo: Path):
    path = write_transcript(tmp_path / "t.jsonl", [
        line("assistant", [{"type": "text", "text": ""}], cwd=repo),
        line("user", None, cwd=repo),
        line("assistant", [{"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "true"}}], cwd=repo),
        line("user", [{"type": "tool_result", "tool_use_id": "toolu_1"}], cwd=repo),
    ])
    events = ClaudeCodeAdapter(tmp_path).read(path).events
    assert [e.kind for e in events] == ["tool_call"]


def test_tool_result_without_a_matching_call(tmp_path: Path, repo: Path):
    path = write_transcript(tmp_path / "t.jsonl", [
        line("user", [{"type": "tool_result", "tool_use_id": "toolu_unknown", "content": "orphan output"}], cwd=repo),
    ])
    [event] = ClaudeCodeAdapter(tmp_path).read(path).events
    assert (event.kind, event.call_id, event.tool_name, event.path) == ("tool_result", "toolu_unknown", None, None)
    assert event.text == "orphan output"


def test_tool_result_keeps_only_text_blocks(tmp_path: Path, repo: Path):
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    path = write_transcript(tmp_path / "t.jsonl", [
        line("user", [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [
            {"type": "text", "text": "first"}, image, {"type": "text", "text": "second"},
        ]}], cwd=repo),
    ])
    [event] = ClaudeCodeAdapter(tmp_path).read(path).events
    assert event.text == "first\nsecond"


def test_non_ascii_tool_input_is_kept_verbatim(tmp_path: Path, repo: Path):
    path = write_transcript(tmp_path / "t.jsonl", [
        line("assistant", [{"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "echo café"}}],
             cwd=repo),
    ])
    [event] = ClaudeCodeAdapter(tmp_path).read(path).events
    assert "echo café" in event.text


def test_relative_path_is_resolved_against_the_session_cwd(tmp_path: Path, repo: Path):
    sub = repo / "sub"
    sub.mkdir()
    path = write_transcript(tmp_path / "t.jsonl", [
        line("assistant", [{"type": "tool_use", "id": "toolu_1", "name": "Edit", "input": {"file_path": "x.py"}}],
             cwd=sub),
        line("user", [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok"}], cwd=sub),
    ])
    edit, result = ClaudeCodeAdapter(tmp_path).read(path).events
    assert (edit.kind, edit.path, result.path) == ("file_edit", "sub/x.py", "sub/x.py")


def test_transcript_without_cwd_has_no_repo(tmp_path: Path):
    path = write_transcript(tmp_path / "t.jsonl", [
        line("user", "hello"),
        line("assistant", [{"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"file_path": "notes.txt"}}]),
    ])
    session = ClaudeCodeAdapter(tmp_path).read(path)
    assert session.repo_root is None
    assert (session.repo.remote, session.repo.branch, session.repo.commit) == (None, None, None)
    assert session.repo.captured_at.utcoffset() == timedelta(0)
    assert session.source.author is None
    assert session.events[1].path == "notes.txt"


def test_timestamps_are_utc_and_missing_ones_reuse_the_last(tmp_path: Path, repo: Path):
    path = write_transcript(tmp_path / "t.jsonl", [
        line("user", "offset time", cwd=repo, timestamp="2026-11-20T12:00:00+02:00"),
        line("assistant", "naive time", cwd=repo, timestamp="2026-11-20T11:00:00"),
        line("assistant", "no time", cwd=repo, timestamp=None),
    ])
    session = ClaudeCodeAdapter(tmp_path).read(path)
    offset, naive, missing = (e.timestamp for e in session.events)
    assert offset == datetime(2026, 11, 20, 10, 0, tzinfo=UTC)
    assert naive == datetime(2026, 11, 20, 11, 0, tzinfo=UTC) and naive.utcoffset() == timedelta(0)
    assert missing == naive
    assert (session.source.started_at, session.source.ended_at) == (offset, naive)


def test_transcript_with_no_timestamps_still_has_utc_times(tmp_path: Path, repo: Path):
    path = write_transcript(tmp_path / "t.jsonl", [line("user", "hello", cwd=repo, timestamp=None)])
    [event] = ClaudeCodeAdapter(tmp_path).read(path).events
    assert event.timestamp.utcoffset() == timedelta(0)


def test_transcript_with_no_conversation_falls_back_to_file_time(tmp_path: Path):
    path = write_transcript(tmp_path / "t.jsonl", [{"type": "file-history-snapshot", "snapshot": {}}])
    os.utime(path, (1_700_000_000, 1_700_000_000))
    session = ClaudeCodeAdapter(tmp_path).read(path)
    file_time = datetime.fromtimestamp(1_700_000_000, tz=UTC)
    assert session.events == []
    assert (session.source.started_at, session.source.ended_at) == (file_time, file_time)
    assert session.source.started_at.utcoffset() == timedelta(0)


def test_bad_lines_in_the_middle_are_skipped(tmp_path: Path, repo: Path):
    path = tmp_path / "t.jsonl"
    path.write_bytes(b"".join([
        json.dumps(line("user", "before", cwd=repo)).encode() + b"\n",
        b"not json at all\n",
        json.dumps(line("assistant", "caf_", cwd=repo)).encode().replace(b"caf_", b"caf\xff") + b"\n",
        json.dumps(line("assistant", "after", cwd=repo)).encode() + b"\n",
    ]))
    events = ClaudeCodeAdapter(tmp_path).read(path).events
    assert [e.text for e in events] == ["before", "caf�", "after"]


def test_find_skips_a_transcript_from_another_cwd_in_the_same_folder(tmp_path: Path, root: Path):
    # "/x/a-b" and "/x/a/b" share the folder name "-x-a-b"; only the recorded cwd tells them apart.
    mine, theirs = tmp_path / "a-b", tmp_path / "a" / "b"
    mine.mkdir()
    theirs.mkdir(parents=True)
    assert folder_name(mine) == folder_name(theirs)
    write_transcript(root / folder_name(mine) / "mine.jsonl", [line("user", "mine", cwd=mine)])
    write_transcript(root / folder_name(mine) / "theirs.jsonl", [line("user", "theirs", cwd=theirs)])
    assert [c.session_id for c in ClaudeCodeAdapter(root).find(mine)] == ["mine"]


def test_find_first_user_message_skips_assistant_and_non_text_lines(root: Path, repo: Path):
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    write_transcript(root / folder_name(repo) / "s.jsonl", [
        line("assistant", "ASSISTANT STRING", cwd=repo),
        line("assistant", [{"type": "text", "text": "ASSISTANT BLOCK"}], cwd=repo),
        line("user", "   ", cwd=repo),
        line("user", [image], cwd=repo),
        line("user", [image, {"type": "text", "text": "Look at this screenshot"}], cwd=repo),
        line("user", "a later message", cwd=repo),
    ])
    [found] = ClaudeCodeAdapter(root).find(repo)
    assert found.first_user_message == "Look at this screenshot"


def test_find_without_a_user_message(root: Path, repo: Path):
    write_transcript(root / folder_name(repo) / "s.jsonl", [line("assistant", "only the assistant", cwd=repo)])
    [found] = ClaudeCodeAdapter(root).find(repo)
    assert found.first_user_message == ""


def test_find_also_checks_the_slash_only_folder_name(tmp_path: Path, root: Path, make_repo):
    repo = make_repo(tmp_path / "my_repo.v2")
    folder = str(repo).replace("/", "-")
    assert folder != folder_name(repo)
    write_transcript(root / folder / "s.jsonl", [line("user", "hello", cwd=repo)])
    assert [c.session_id for c in ClaudeCodeAdapter(root).find(repo)] == ["s"]


def test_default_root_is_claude_projects_under_home(tmp_path: Path, repo: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    write_transcript(home / ".claude" / "projects" / folder_name(repo) / "s.jsonl", [line("user", "hi", cwd=repo)])
    assert [c.session_id for c in get_adapter("claude_code").find(repo)] == ["s"]


def test_get_adapter_rejects_an_unknown_tool():
    with pytest.raises(ValueError, match="gemini"):
        get_adapter("gemini")


def test_injected_user_lines_are_not_user_messages(tmp_path: Path, repo: Path):
    path = write_transcript(tmp_path / "s.jsonl", [
        line("user", "fix the uploader", cwd=repo, origin={"kind": "human"}),
        line("user", "<task-notification> <task-id>b1</task-id> done </task-notification>", cwd=repo,
             origin={"kind": "task-notification"}, rowSource="recorded"),
        line("user", "<command-name>/model</command-name>", cwd=repo, rowSource="local"),
        line("user", "<local-command-stdout>Set model</local-command-stdout>", cwd=repo, rowSource="local"),
        line("user", [{"type": "text", "text": "[Request interrupted by user]"}], cwd=repo, rowSource="harness"),
        line("user", "This session is being continued from a previous conversation.", cwd=repo,
             isCompactSummary=True),
        line("user", "<system-reminder>older format, no metadata</system-reminder>", cwd=repo),
        line("user", "<task-notification>older format</task-notification>", cwd=repo),
        line("user", "then add tests", cwd=repo),
    ])
    events = ClaudeCodeAdapter(tmp_path).read(path).events
    assert [(e.kind, e.text) for e in events] == [("user_message", "fix the uploader"), ("user_message", "then add tests")]


def test_tool_results_on_an_injected_line_are_kept(tmp_path: Path, repo: Path):
    path = write_transcript(tmp_path / "s.jsonl", [
        line("assistant", [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}], cwd=repo),
        line("user", [{"type": "tool_result", "tool_use_id": "t1", "content": "a.py"},
                      {"type": "text", "text": "<system-reminder>x</system-reminder>"}], cwd=repo),
    ])
    events = ClaudeCodeAdapter(tmp_path).read(path).events
    assert [(e.kind, e.text) for e in events] == [("tool_call", 'Bash {"command": "ls"}'), ("tool_result", "a.py")]


def test_find_first_message_skips_injected_lines(root: Path, repo: Path):
    folder = root / folder_name(repo)
    write_transcript(folder / "abc.jsonl", [
        line("user", "<command-name>/model</command-name>", cwd=repo, rowSource="local"),
        line("user", "<task-notification>older</task-notification>", cwd=repo),
        line("user", "build the parser", cwd=repo, origin={"kind": "human"}),
    ])
    [candidate] = ClaudeCodeAdapter(root).find(repo)
    assert candidate.first_user_message == "build the parser"


def test_unrecognized_origin_kinds_are_kept_as_user_messages(tmp_path: Path, repo: Path):
    path = write_transcript(tmp_path / "s.jsonl", [
        line("user", "sent from my phone", cwd=repo, origin={"kind": "some-future-kind"}),
        line("user", "a teammate agent's note", cwd=repo, origin={"kind": "peer"}),
        line("user", "background task finished", cwd=repo, origin={"kind": "task-notification"}),
    ])
    events = ClaudeCodeAdapter(tmp_path).read(path).events
    assert [(e.kind, e.text) for e in events] == [("user_message", "sent from my phone")]
