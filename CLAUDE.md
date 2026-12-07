# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Status

No code exists yet. The repository holds two documents that define everything:

- `docs/specs/2026-11-11-session-relay-design.md`: the design. Its §3 decisions are fixed.
- `docs/plans/2026-12-01-session-relay.md`: the implementation plan, in 19 tasks. It names every file, its interface and its tests, and lists the decisions it adds to the spec (D1 to D11).

Read both before changing anything. When code and plan disagree, raise it instead of picking one silently.

## How work happens here

Claude implements the plan one task at a time. After any substantial code is written, stop and explain what the code does and what it changes, then wait before starting the next task. Follow the plan's test-first order: failing test, then code, then passing test.

## What this builds

Session Relay turns a Claude Code or Codex session into a short, verified handoff, stores it in a shared service, and lets any agent search and read it over MCP.

One Python package, `relay`, in three parts:

- `relay.local`: a stdio MCP server on the user's machine. It runs the whole capture pipeline locally (adapter → redact → Jev trim → distiller → verify → final scan), so raw transcripts never leave the machine.
- `relay.service`: an HTTP service over Postgres + pgvector that stores, embeds and searches handoffs. It also serves the three read tools as MCP over HTTP.
- `relay.common`: the data models and the reference-material rendering both sides use.

## The two anti-goals

Every design choice resolves toward these:

1. **Never share a secret.** Nothing leaves the machine before redaction. When unsure, redact. A final scan blocks the publish if anything trips.
2. **Never share wrong context.** A claim the session doesn't support, or that a later event replaced, must not reach a verified handoff. When unsure, leave it out.

## Module design rules

The code is designed as deep modules: a small interface with the complexity hidden behind it. Keep it that way.

- Callers use only the interface the plan's file map lists for a file. Everything else is private.
- Dependencies are passed in, not created inside. Tests pass fakes (`tests/fakes.py`) through the same parameters.
- Each kind of knowledge has one home:
  - Jev question wording and thresholds: `local/judge.py`
  - secret detection: `local/redaction/`
  - SQLite access: `local/sessions.py`
  - calls to the shared service: `local/service_client.py`
  - SQL: `service/store.py`
  - text an agent reads back: `common/reference.py`
  - git commands: `local/git.py`
- Seams exist only where two adapters exist: `Adapter` (Claude Code, Codex), `Distiller` (OpenAI, Anthropic, fake), `Jev` (TypeSafe, fake), `Embedder` (OpenAI, fake). Don't add a protocol for anything else.
- Jev makes judgments only and never writes text. The distiller classes hold no prompts, chunking or retries.

## Commands

These apply once Task 1 of the plan has created the project.

```bash
uv sync                                             # install dependencies
uv run pytest -v                                    # offline unit tests (the default)
uv run pytest tests/local/test_verify.py -v         # one file
uv run pytest tests/local/test_verify.py::test_name -v   # one test
docker compose up -d db                             # Postgres with pgvector, for db tests
uv run pytest -m db -v                              # tests that need Postgres
uv run pytest -m live -v                            # real-API tests, opt-in
docker compose up -d --build                        # the whole shared service on :8787
uv run mutmut run                                   # mutation tests over src/relay (offline tests only)
uv run mutmut results                               # list surviving mutants; `uv run mutmut show <name>` for a diff
```

- `service/store.py` is only covered by `db` tests, so mutmut reports its mutants as "no tests". To mutate it, run mutmut with `pytest_add_cli_args = ["-m", "db"]`, `only_mutate` set to the store and `--max-children 1` (its tests share one database).
- `live` tests call OpenAI, Anthropic or TypeSafe and cost money. Ask before running them, and say what data will be sent.
- API keys come only from the environment: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `TYPESAFE_API_KEY`, and a member's `RELAY_TOKEN`. They are never written to config or compose files, or to anything in this repository. One exception: the hosted server keeps its own OpenAI key and database password in `/opt/relay/.env`, a root-only file outside the repository, which a person fills in on the server with `deploy/set-openai-key.sh`.
- Test secrets are fake and built at run time (for example `"sk-" + "a1B2" * 12`), never pasted in as literals.

## Check live docs, not memory

Before using any OpenAI, Anthropic or TypeSafe API detail, model name, hook behavior or MCP registration detail, read the current docs (spec §10). For TypeSafe, load the `typesafe:typesafe-ai` skill and start at `https://docs.typesafe.ai/llms.txt`.
