"""The swap test (spec §11): both distillers turn the same transcripts into valid handoffs.
Calls the real OpenAI and Anthropic APIs. Opt-in: uv run pytest -m live tests/live/test_swap.py"""

import os
from pathlib import Path

import pytest

from relay.local.adapters.claude_code import ClaudeCodeAdapter
from relay.local.adapters.codex import CodexAdapter
from relay.local.config import load_config
from relay.local.distill.anthropic import AnthropicDistiller
from relay.local.distill.openai import OpenAIDistiller
from relay.local.distill.session import distill_session
from tests.conftest import FIXTURES, install_fixture

pytestmark = pytest.mark.live

CLAUDE = FIXTURES / "claude_code" / "11111111-2222-3333-4444-555555555555.jsonl"
CODEX = FIXTURES / "codex" / "rollout-2026-11-21T09-00-00-019a0000-aaaa-7bbb-8ccc-dddddddddddd.jsonl"


def distillers():
    config = load_config()
    found = []
    if os.environ.get("OPENAI_API_KEY"):
        found.append(OpenAIDistiller(os.environ["OPENAI_API_KEY"], config.openai_model))
    if os.environ.get("ANTHROPIC_API_KEY"):
        found.append(AnthropicDistiller(os.environ["ANTHROPIC_API_KEY"], config.anthropic_model))
    return found


@pytest.mark.skipif(not distillers(), reason="no OPENAI_API_KEY or ANTHROPIC_API_KEY set")
@pytest.mark.parametrize("which", ["claude_code", "codex"])
def test_both_distillers_produce_valid_cited_handoffs(which: str, tmp_path: Path, make_repo):
    repo = make_repo(tmp_path / "repo")
    if which == "claude_code":
        path = install_fixture(CLAUDE, tmp_path / "t.jsonl", repo)
        session = ClaudeCodeAdapter(tmp_path).read(path)
    else:
        path = install_fixture(CODEX, tmp_path / "rollout-x.jsonl", repo)
        session = CodexAdapter(tmp_path).read(path)
    ids = {e.id for e in session.events}
    for distiller in distillers():
        handoff, _ = distill_session(session.events, distiller)
        cited = [i for claims in (handoff.decisions, handoff.dead_ends, handoff.findings) for c in claims for i in c.evidence]
        assert set(cited) <= ids, distiller.name
