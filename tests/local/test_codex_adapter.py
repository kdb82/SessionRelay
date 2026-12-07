import json
import os
from datetime import UTC, datetime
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


# --- inline rollouts ---------------------------------------------------------------

def meta(cwd: Path | None, **fields) -> dict:
    payload = {"timestamp": "2026-11-21T09:00:00Z", **fields}
    if cwd is not None:
        payload["cwd"] = str(cwd)
    return {"timestamp": "2026-11-21T09:00:00Z", "type": "session_meta", "payload": payload}


def item(payload: dict, timestamp: str = "2026-11-21T09:01:00Z") -> dict:
    return {"timestamp": timestamp, "type": "response_item", "payload": payload}


def user(*texts: str, labels: list[str] | None = None, parts: list[dict] | None = None) -> dict:
    payload = {"type": "message", "role": "user",
               "content": (parts or []) + [{"type": "input_text", "text": t} for t in texts]}
    if labels is not None:
        payload["internal_chat_message_metadata_passthrough"] = {"content_item_kinds": labels}
    return item(payload)


def write_rollout(path: Path, lines: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return path


def test_event_timestamps_and_tool_names(transcript: Path, root: Path):
    events = CodexAdapter(root).read(transcript).events
    assert [e.timestamp.strftime("%H:%M") for e in events] == [
        "09:02", "09:03", "09:04", "09:05", "09:06", "09:07", "09:08", "09:09", "09:10", "09:11",
    ]
    assert [e.tool_name for e in events[3:9]] == ["exec", "exec", "exec", "exec", "wait", "wait"]


def test_output_without_a_matching_call(tmp_path: Path, repo: Path):
    path = write_rollout(tmp_path / "rollout-x.jsonl", [
        meta(repo),
        item({"type": "function_call_output", "call_id": "c_unknown", "output": "orphan output"}),
    ])
    [event] = CodexAdapter(tmp_path).read(path).events
    assert (event.kind, event.call_id, event.tool_name, event.path) == ("tool_result", "c_unknown", None, None)


def test_multi_part_and_empty_items(tmp_path: Path, repo: Path):
    image = {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
    path = write_rollout(tmp_path / "rollout-x.jsonl", [
        meta(repo),
        item({"type": "reasoning", "summary": [{"type": "summary_text", "text": "first thought"},
                                               {"type": "summary_text", "text": "second thought"}]}),
        item({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": ""}]}),
        item({"type": "function_call", "call_id": "c1", "name": "wait"}),
        item({"type": "function_call_output", "call_id": "c1"}),
        item({"type": "custom_tool_call_output", "call_id": "c1", "output": [
            {"type": "input_text", "text": "out one"}, image, {"type": "input_text", "text": "out two"},
        ]}),
    ])
    reasoning, call, output = CodexAdapter(tmp_path).read(path).events
    assert (reasoning.kind, reasoning.text) == ("reasoning", "first thought\nsecond thought")
    assert (call.kind, call.text.rstrip()) == ("tool_call", "wait")
    assert output.kind == "tool_result"
    assert output.text.replace("\n", "") == "out oneout two"
    assert output.text.startswith("out one\n")


def test_user_items_are_kept_by_label_or_by_missing_tag(tmp_path: Path, repo: Path):
    image = {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
    path = write_rollout(tmp_path / "rollout-x.jsonl", [
        meta(repo),
        user("# AGENTS.md instructions INJECTED", "Labeled request", labels=["environments.agents_md", "user.text"]),
        user("<environment_context>OLD</environment_context>", "Unlabeled request", parts=[image]),
    ])
    events = CodexAdapter(tmp_path).read(path).events
    assert [(e.kind, e.text) for e in events] == [
        ("user_message", "Labeled request"),
        ("user_message", "Unlabeled request"),
    ]


@pytest.mark.parametrize(("fields", "expected"), [
    ({"id": "id-from-meta", "session_id": "other-id"}, "id-from-meta"),
    ({"session_id": "session-id-only"}, "session-id-only"),
    ({}, "rollout-x"),
])
def test_session_id_comes_from_the_first_session_meta(tmp_path: Path, repo: Path, fields: dict, expected: str):
    path = write_rollout(tmp_path / "rollout-x.jsonl", [meta(repo, **fields), user("hello")])
    assert CodexAdapter(tmp_path).read(path).source.session_id == expected
    assert [c.session_id for c in CodexAdapter(tmp_path).find(repo)] == [expected]


def test_find_started_at_from_session_meta_or_file_time(tmp_path: Path, repo: Path):
    timed = write_rollout(tmp_path / "a" / "rollout-timed.jsonl", [meta(repo, id="timed")])
    untimed = write_rollout(tmp_path / "b" / "rollout-untimed.jsonl", [meta(repo, id="untimed", timestamp=None)])
    os.utime(timed, (1_700_000_000, 1_700_000_000))
    os.utime(untimed, (1_700_000_000, 1_700_000_000))
    started = {c.session_id: c.started_at for c in CodexAdapter(tmp_path).find(repo)}
    assert started == {
        "timed": datetime(2026, 11, 21, 9, 0, tzinfo=UTC),
        "untimed": datetime.fromtimestamp(1_700_000_000, tz=UTC),
    }


def test_find_tolerates_lines_before_session_meta(tmp_path: Path, repo: Path):
    write_rollout(tmp_path / "rollout-x.jsonl", [
        {"timestamp": "2026-11-21T08:59:00Z", "type": "event_msg", "payload": {"type": "token_count"}},
        meta(repo, id="late-meta"),
        user("hello"),
    ])
    assert [c.session_id for c in CodexAdapter(tmp_path).find(repo)] == ["late-meta"]


def test_find_without_a_user_message(tmp_path: Path, repo: Path):
    write_rollout(tmp_path / "rollout-x.jsonl", [
        meta(repo, id="quiet"),
        item({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "only me"}]}),
    ])
    [found] = CodexAdapter(tmp_path).find(repo)
    assert found.first_user_message == ""


def test_rollout_without_session_meta(tmp_path: Path):
    path = write_rollout(tmp_path / "rollout-x.jsonl", [user("hello")])
    session = CodexAdapter(tmp_path).read(path)
    assert session.source.session_id == "rollout-x"
    assert session.repo_root is None
    assert [e.text for e in session.events] == ["hello"]


def test_default_root_is_codex_sessions_under_home(tmp_path: Path, repo: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    write_rollout(home / ".codex" / "sessions" / "2026" / "11" / "21" / "rollout-x.jsonl", [meta(repo, id="s")])
    assert [c.session_id for c in get_adapter("codex").find(repo)] == ["s"]


def test_multi_file_patch_becomes_one_file_edit_per_file(tmp_path: Path, repo: Path):
    patch = ("apply_patch <<'EOF'\n*** Begin Patch\n*** Update File: src/app.py\n@@\n+x = 1\n"
             "*** Add File: .env\n+DB_HOST=db.internal\n*** Delete File: old.py\n*** End Patch\nEOF")
    path = write_rollout(tmp_path / "rollout-x.jsonl", [
        meta(repo),
        item({"type": "custom_tool_call", "name": "exec", "call_id": "c1", "input": patch}, "2026-11-21T09:05:00Z"),
        item({"type": "custom_tool_call_output", "call_id": "c1", "output": "Success."}),
    ])
    events = CodexAdapter(tmp_path).read(path).events
    assert [(e.kind, e.call_id, e.tool_name, e.path) for e in events] == [
        ("file_edit", "c1", "exec", "src/app.py"),
        ("file_edit", "c1", "exec", ".env"),
        ("file_edit", "c1", "exec", "old.py"),
        ("tool_result", "c1", "exec", "src/app.py"),
    ]
    assert [e.text for e in events[:3]] == [
        "exec *** Update File: src/app.py\n@@\n+x = 1",
        "exec *** Add File: .env\n+DB_HOST=db.internal",
        "exec *** Delete File: old.py",
    ]
    assert {e.timestamp.strftime("%H:%M") for e in events[:3]} == {"09:05"}


def test_single_file_patch_keeps_its_whole_call_text(transcript: Path, root: Path):
    edit = CodexAdapter(root).read(transcript).events[5]
    assert edit.text == (
        "exec apply_patch <<'EOF'\n*** Begin Patch\n*** Update File: src/uploader.py\n@@\n-send()\n"
        "+retry(send)\n*** End Patch\nEOF"
    )


def test_two_file_patch_is_split_too(tmp_path: Path, repo: Path):
    patch = "*** Begin Patch\n*** Update File: a.py\n+a\n*** Update File: .env\n+B=1\n*** End Patch"
    path = write_rollout(tmp_path / "rollout-x.jsonl", [
        meta(repo), item({"type": "custom_tool_call", "name": "exec", "call_id": "c1", "input": patch}),
    ])
    assert [e.path for e in CodexAdapter(tmp_path).read(path).events] == ["a.py", ".env"]


AGENTS_BLOCK = "# AGENTS.md instructions for /proj\n\n<INSTRUCTIONS>\nUse uv.\n</INSTRUCTIONS>"
IDE_BLOCK = "# Context from my IDE setup:\n\n## Active file: a.py\n\n## Open tabs:\n- a.py\n\n## My request for Codex:\nfix the bug in a.py\n"
FILES_BLOCK = "# Files mentioned by the user:\n\n## shot.png: /tmp/shot.png\n\n## My request:\nwhat is this error?"


def test_injected_blocks_without_labels_keep_only_the_request(tmp_path: Path, repo: Path):
    path = write_rollout(tmp_path / "rollout-x.jsonl", [
        meta(repo), user(AGENTS_BLOCK), user(IDE_BLOCK), user(FILES_BLOCK, labels=["user.text"]),
        user("# Notes\nplain markdown I typed"),
    ])
    texts = [e.text for e in CodexAdapter(tmp_path).read(path).events if e.kind == "user_message"]
    assert texts == ["fix the bug in a.py", "what is this error?", "# Notes\nplain markdown I typed"]


def test_ide_block_without_a_request_is_skipped(tmp_path: Path, repo: Path):
    path = write_rollout(tmp_path / "rollout-x.jsonl", [meta(repo), user("# Context from my IDE setup:\n\n## Open tabs:\n- a.py")])
    assert CodexAdapter(tmp_path).read(path).events == []


def test_find_skips_subagent_sessions(tmp_path: Path, repo: Path):
    write_rollout(tmp_path / "rollout-a.jsonl", [meta(repo, id="main"), user("build it")])
    write_rollout(tmp_path / "rollout-b.jsonl", [meta(repo, id="guard", source={"subagent": {"other": "guardian"}}),
                                                 user("The following is the Codex agent history")])
    assert [c.session_id for c in CodexAdapter(tmp_path).find(repo)] == ["main"]


def test_find_first_message_skips_injected_blocks(tmp_path: Path, repo: Path):
    write_rollout(tmp_path / "rollout-a.jsonl", [meta(repo, id="main"), user(AGENTS_BLOCK), user(IDE_BLOCK)])
    [candidate] = CodexAdapter(tmp_path).find(repo)
    assert candidate.first_user_message == "fix the bug in a.py"


def test_compressed_rollouts_are_found_and_read(tmp_path: Path, repo: Path):
    import zstandard

    plain = write_rollout(tmp_path / "plain" / "rollout-z.jsonl", [meta(repo, id="zipped"), user("old session")])
    packed = tmp_path / "sessions" / "rollout-z.jsonl.zst"
    packed.parent.mkdir()
    packed.write_bytes(zstandard.ZstdCompressor().compress(plain.read_bytes()))
    adapter = CodexAdapter(tmp_path / "sessions")
    [candidate] = adapter.find(repo)
    assert (candidate.session_id, candidate.transcript_path) == ("zipped", packed)
    assert [e.text for e in adapter.read(packed).events] == ["old session"]


def test_damaged_compressed_rollout_does_not_break_find(tmp_path: Path, repo: Path):
    import zstandard

    root = tmp_path / "sessions"
    write_rollout(root / "rollout-good.jsonl", [meta(repo, id="good"), user("current work")])
    plain = write_rollout(tmp_path / "plain" / "rollout-old.jsonl", [meta(repo, id="old"), user("old " * 400)])
    packed = zstandard.ZstdCompressor().compress(plain.read_bytes())
    (root / "rollout-cut.jsonl.zst").write_bytes(packed[: len(packed) // 2])   # cut off mid-file
    (root / "rollout-junk.jsonl.zst").write_bytes(b"this is not zstd data")
    adapter = CodexAdapter(root)
    assert "good" in [c.session_id for c in adapter.find(repo)]
    assert adapter.read(root / "rollout-junk.jsonl.zst").events == []
