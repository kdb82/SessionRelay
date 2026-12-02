"""relay-hook: the command Claude Code and Codex run on session events (spec §7).

Both tools pass one JSON object on stdin with session_id, transcript_path, cwd and
hook_event_name (verified 2026-12-02; see README "Verified behavior").

  SessionStart          register the session and print "relay: session <id>, mode <mode>".
                        Both tools add a SessionStart hook's stdout to the agent's context,
                        which is how the agent learns its own session ID.
  SessionEnd, PreCompact  start a background capture when the session's mode is "auto".

A relay problem must never break a coding session, so every error goes to
<home>/logs/hook.log and the command always exits 0. SessionEnd hooks get one to
three seconds, so the capture itself runs in a detached process.
"""

import argparse
import json
import sys
import traceback
from pathlib import Path

from relay.common.models import Tool
from relay.local.capture import start_capture
from relay.local.config import load_config
from relay.local.sessions import SessionStore

_CAPTURE_EVENTS = {"SessionEnd", "PreCompact"}


def handle(event: dict, tool: Tool, store: SessionStore) -> str | None:
    name = event["hook_event_name"]
    session_id = event["session_id"]

    if name == "SessionStart":
        transcript = event.get("transcript_path")
        if transcript:
            session = store.register(tool, session_id, Path(transcript), Path(event["cwd"]))
            mode = session.mode
        else:
            # No transcript yet (Codex can send null); resolve() finds it later through the adapter.
            known = store.get(session_id)
            mode = known.mode if known else "manual"
        return f"relay: session {session_id}, mode {mode}"

    if name in _CAPTURE_EVENTS:
        session = store.get(session_id)
        if session is not None and session.mode == "auto":
            start_capture(store, session, local=False)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(prog="relay-hook", description="Session Relay's session-event hook")
    parser.add_argument("--tool", choices=["claude_code", "codex"], required=True)
    home = Path.home() / ".relay"
    try:
        args = parser.parse_args()
        config = load_config()
        home = config.home
        output = handle(json.loads(sys.stdin.read()), args.tool, SessionStore(config.home))
        if output:
            print(output)
    except BaseException as error:  # argparse exits with SystemExit; that must not escape either
        if not isinstance(error, (Exception, SystemExit)):
            raise
        _log(home)
    sys.exit(0)


def _log(home: Path) -> None:
    try:
        logs = home / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        with open(logs / "hook.log", "a") as log:
            traceback.print_exc(file=log)
    except OSError:
        pass
