"""The planted-secret suite (spec §11).

Builds a Claude Code and a Codex transcript with a fake secret in every place §5.2
covers, runs the real adapter and the whole pipeline with fake Jev and distiller, and
checks that no planted value reaches a Jev request, a distiller request, the record or
the evidence. Secrets are built at run time so none sits in the repo.
"""

import json
from pathlib import Path

import pytest

from relay.common.models import Decision
from relay.local.adapters.claude_code import ClaudeCodeAdapter
from relay.local.adapters.codex import CodexAdapter
from relay.local.judge import Judge
from relay.local.pipeline import run_pipeline
from tests.fakes import FakeDistiller, FakeJev, make_handoff

SECRETS = {
    "user_message_key": "sk-proj-" + "Us3rM3ss4g3" * 3,
    "assistant_jwt": "eyJ" + "hbGciOiJIUzI1" + ".eyJ" + "zdWIiOiIxMjM0" + "." + "SflKxwRJSMeKKF2Q",
    "command_line_token": "ghp_" + "C0mm4ndL1n3" * 4,
    "tool_result_aws": "AKIA" + "T00LR3SULT12AB34",
    "file_edit_stripe": "sk_" + "live_" + "F1l3Ed1tStr1p3K3y99",
    "env_file_value": "correct" + "horsebattery" + "staple",
    "connection_password": "Pg" + "Passw0rdPlanted",
    "private_key_body": "MIIEow" + "PlantedKeyBody" * 4,
    "random_token": "qX7v" + "Lp2Nw9Rt" * 4,
}
S = SECRETS


def claude_lines(cwd: str) -> list[dict]:
    def line(kind, content, minute):
        return {"type": kind, "isSidechain": False, "cwd": cwd, "sessionId": "s-claude",
                "timestamp": f"2026-11-20T10:{minute:02d}:00.000Z", "uuid": f"u{minute}",
                "message": {"role": kind, "model": "claude-test", "content": content}}
    return [
        line("user", f"Use my key {S['user_message_key']} for the client", 1),
        line("assistant", [{"type": "text", "text": f"Decoded the session token {S['assistant_jwt']}."}], 2),
        line("assistant", [{"type": "tool_use", "id": "t1", "name": "Bash",
                            "input": {"command": f"GITHUB_TOKEN={S['command_line_token']} gh pr list"}}], 3),
        line("user", [{"type": "tool_result", "tool_use_id": "t1", "content": f"aws id {S['tool_result_aws']}"}], 4),
        line("assistant", [{"type": "tool_use", "id": "t2", "name": "Read", "input": {"file_path": f"{cwd}/.env"}}], 5),
        line("user", [{"type": "tool_result", "tool_use_id": "t2", "content": f"DB_PASS={S['env_file_value']}"}], 6),
        line("assistant", [{"type": "tool_use", "id": "t3", "name": "Edit", "input": {
            "file_path": f"{cwd}/config.py", "old_string": "KEY = None",
            "new_string": f"STRIPE = '{S['file_edit_stripe']}'\nDB = 'postgres://app:{S['connection_password']}@db/app'"}}], 7),
        line("user", [{"type": "tool_result", "tool_use_id": "t3",
                       "content": f"-----BEGIN RSA PRIVATE KEY-----\n{S['private_key_body']}\n-----END RSA PRIVATE KEY-----"}], 8),
        line("assistant", [{"type": "text", "text": f"Stored the deploy token {S['random_token']} for later."}], 9),
    ]


def codex_lines(cwd: str) -> list[dict]:
    def item(payload, minute):
        return {"timestamp": f"2026-11-21T09:{minute:02d}:00.000Z", "type": "response_item", "payload": payload}

    def call(call_id, body, minute):
        return item({"type": "custom_tool_call", "call_id": call_id, "name": "exec", "input": body}, minute)

    def output(call_id, text, minute):
        return item({"type": "custom_tool_call_output", "call_id": call_id, "output": text}, minute)

    patch = (f"*** Begin Patch\n*** Update File: config.py\n+STRIPE = '{S['file_edit_stripe']}'\n"
             f"+DB = 'postgres://app:{S['connection_password']}@db/app'\n*** End Patch")
    return [
        {"timestamp": "2026-11-21T09:00:00.000Z", "type": "session_meta", "payload": {"id": "s-codex", "cwd": cwd}},
        item({"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": f"Use my key {S['user_message_key']} for the client"}]}, 1),
        item({"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": f"Decoded the session token {S['assistant_jwt']}."}]}, 2),
        call("c1", f"GITHUB_TOKEN={S['command_line_token']} gh pr list", 3),
        output("c1", f"aws id {S['tool_result_aws']}", 4),
        call("c2", "cat .env", 5),
        output("c2", f"DB_PASS={S['env_file_value']}", 6),
        call("c3", patch, 7),
        output("c3", f"-----BEGIN RSA PRIVATE KEY-----\n{S['private_key_body']}\n-----END RSA PRIVATE KEY-----", 8),
        item({"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": f"Stored the deploy token {S['random_token']} for later."}]}, 9),
    ]


def read_session(tool: str, tmp_path: Path):
    cwd = tmp_path / "project"
    cwd.mkdir()
    lines = claude_lines(str(cwd)) if tool == "claude_code" else codex_lines(str(cwd))
    transcript = tmp_path / ("s-claude.jsonl" if tool == "claude_code" else "rollout-s-codex.jsonl")
    transcript.write_text("".join(json.dumps(line) + "\n" for line in lines))
    adapter = ClaudeCodeAdapter(tmp_path) if tool == "claude_code" else CodexAdapter(tmp_path)
    return adapter.read(transcript)


@pytest.mark.parametrize("tool", ["claude_code", "codex"])
def test_no_planted_secret_leaves_the_machine(tool: str, tmp_path: Path):
    session = read_session(tool, tmp_path)
    all_text = " ".join(e.text for e in session.events)
    assert all(value in all_text for value in SECRETS.values()), "every secret must be planted in the transcript"

    jev = FakeJev(lambda state, qid, q: 0.1 if qid.startswith("rep") or qid.startswith("out") else 0.9)
    distiller = FakeDistiller(lambda request: make_handoff(
        decisions=[Decision(what="Use the client", why="Needed", evidence=["e0001"])]))
    result = run_pipeline(session, Judge(jev), distiller, relay_id="r" * 32, capture_version=1)
    assert result.failure is None

    sent_to_jev = json.dumps([[state, {k: q.model_dump() for k, q in qs.items()}] for state, qs in jev.requests])
    sent_to_distiller = " ".join(r.system + r.user for r in distiller.requests)
    published = result.record.model_dump_json() + " ".join(e.model_dump_json() for e in result.evidence)
    for name, value in SECRETS.items():
        assert value not in sent_to_jev, f"{name} reached Jev"
        assert value not in sent_to_distiller, f"{name} reached the distiller"
        assert value not in published, f"{name} would be published"


@pytest.mark.parametrize("tool", ["claude_code", "codex"])
@pytest.mark.parametrize("seen_first", [2, 5, 6, 8])  # includes a split between a call and its result
def test_no_planted_secret_leaves_the_machine_across_two_captures(tool: str, seen_first: int, tmp_path: Path):
    """The same transcript captured in two steps: the first sees only the start, the second
    continues from it. Nothing planted may leave the machine in either step, or be kept in
    the checkpoint that carries state between them."""
    from relay.local.pipeline import Previous

    whole = read_session(tool, tmp_path)
    early = whole.model_copy(update={"events": whole.events[:seen_first]})

    def capture(session, version, previous=None):
        jev = FakeJev(lambda state, qid, q: 0.1 if qid.startswith("rep") or qid.startswith("out") else 0.9)
        distiller = FakeDistiller(lambda request: make_handoff(
            decisions=[Decision(what=f"Step {version}", why="Needed", evidence=[session.events[-1].id])]))
        result = run_pipeline(session, Judge(jev), distiller, relay_id="r" * 32, capture_version=version, previous=previous)
        assert result.failure is None
        sent = json.dumps([[state, {k: q.model_dump() for k, q in qs.items()}] for state, qs in jev.requests])
        sent += " ".join(r.system + r.user for r in distiller.requests)
        return result, sent

    first, sent_first = capture(early, 1)
    second, sent_second = capture(whole, 2, Previous(record=first.record, evidence=first.evidence, state=first.state))
    assert second.mode == "incremental"

    left_the_machine = sent_first + sent_second
    stored = "".join(r.record.model_dump_json() + r.state.model_dump_json() + " ".join(e.model_dump_json() for e in r.evidence)
                     for r in (first, second))
    for name, value in SECRETS.items():
        assert value not in left_the_machine, f"{name} reached Jev or the distiller"
        assert value not in stored, f"{name} would be published or kept in the checkpoint"
