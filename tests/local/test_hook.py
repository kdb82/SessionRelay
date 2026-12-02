import io
import json
import sys
from pathlib import Path

import pytest

from relay.local import hook
from relay.local.hook import handle
from relay.local.sessions import SessionStore


@pytest.fixture
def store(tmp_path: Path) -> SessionStore:
    return SessionStore(tmp_path / "home")


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    calls: list[tuple] = []
    monkeypatch.setattr(hook, "start_capture",
                        lambda store, session, *, local: calls.append((session.session_id, local)) or "cap-1")
    return calls


def event(name: str, tmp_path: Path, session_id: str = "abc", **extra) -> dict:
    return {"hook_event_name": name, "session_id": session_id, "cwd": str(tmp_path),
            "transcript_path": str(tmp_path / f"{session_id}.jsonl"), **extra}


def test_session_start_registers_and_prints_line(store, tmp_path):
    assert handle(event("SessionStart", tmp_path, source="startup"), "claude_code", store) == \
        "relay: session abc, mode manual"
    session = store.get("abc")
    assert (session.tool, session.transcript_path, session.cwd) == ("claude_code", tmp_path / "abc.jsonl", tmp_path)


def test_session_start_on_resume_reports_stored_mode(store, tmp_path):
    handle(event("SessionStart", tmp_path), "claude_code", store)
    store.set_mode("abc", "auto")
    assert handle(event("SessionStart", tmp_path, source="resume"), "claude_code", store) == \
        "relay: session abc, mode auto"


def test_session_start_without_transcript_path_still_reports(store, tmp_path):
    # Codex may send transcript_path: null; the session is found later through its adapter.
    line = handle(event("SessionStart", tmp_path, transcript_path=None), "codex", store)
    assert line == "relay: session abc, mode manual"
    assert store.get("abc") is None


def test_session_end_in_manual_does_nothing(store, tmp_path, started):
    handle(event("SessionStart", tmp_path), "claude_code", store)
    assert handle(event("SessionEnd", tmp_path, reason="prompt_input_exit"), "claude_code", store) is None
    assert started == []


def test_session_end_in_auto_starts_capture(store, tmp_path, started):
    handle(event("SessionStart", tmp_path), "claude_code", store)
    store.set_mode("abc", "auto")
    assert handle(event("SessionEnd", tmp_path, reason="other"), "claude_code", store) is None
    assert started == [("abc", False)]


def test_pre_compact_in_auto_starts_capture(store, tmp_path, started):
    handle(event("SessionStart", tmp_path), "codex", store)
    store.set_mode("abc", "auto")
    handle(event("PreCompact", tmp_path, trigger="auto"), "codex", store)
    assert started == [("abc", False)]


def test_end_of_unknown_session_does_nothing(store, tmp_path, started):
    assert handle(event("SessionEnd", tmp_path, session_id="never-started"), "claude_code", store) is None
    assert started == []


def test_other_events_are_ignored(store, tmp_path, started):
    assert handle(event("UserPromptSubmit", tmp_path), "claude_code", store) is None
    assert store.get("abc") is None and started == []


def run_main(monkeypatch, capsys, tmp_path: Path, stdin: str) -> tuple[int, str]:
    monkeypatch.setenv("RELAY_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(sys, "argv", ["relay-hook", "--tool", "claude_code"])
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    with pytest.raises(SystemExit) as exited:
        hook.main()
    return exited.value.code, capsys.readouterr().out


def test_main_prints_the_session_line(monkeypatch, capsys, tmp_path):
    code, out = run_main(monkeypatch, capsys, tmp_path, json.dumps(event("SessionStart", tmp_path)))
    assert (code, out) == (0, "relay: session abc, mode manual\n")


def test_bad_input_exits_zero(monkeypatch, capsys, tmp_path):
    code, out = run_main(monkeypatch, capsys, tmp_path, "{not json")
    assert (code, out) == (0, "")
    log = (tmp_path / "home" / "logs" / "hook.log").read_text()
    assert "JSONDecodeError" in log


def test_missing_fields_exit_zero(monkeypatch, capsys, tmp_path):
    code, out = run_main(monkeypatch, capsys, tmp_path, json.dumps({"hook_event_name": "SessionStart"}))
    assert (code, out) == (0, "")
    assert "KeyError" in (tmp_path / "home" / "logs" / "hook.log").read_text()
