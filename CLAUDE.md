# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Status

The plan is built, through Phase 8: the local relay, the shared service, teams and hosting, incremental capture and continuous deployment. The shared service is live on one Lightsail instance.

Three documents define it:

- `docs/specs/2026-11-11-session-relay-design.md`: the design. Its §3 decisions are fixed.
- `docs/plans/2026-12-01-session-relay.md`: the implementation plan. It names every file, its interface and its tests, and records each decision added to the spec as a numbered entry (D1 onward). The dated sections at its end hold the later decisions, measured results and open problems. Its checkboxes are not kept up to date, so the code and git history show what is built.
- `README.md`: setup for a user, hosting, and team administration.

Read the spec and the plan before changing anything. When code and plan disagree, raise it instead of picking one silently. A change in behavior gets its own numbered decision in the plan.

## How work happens here

Claude implements each change test-first: failing test, then code, then passing test. After any substantial code is written, stop and explain what the code does and what it changes, then wait before starting the next change.

A push to `main` deploys to the live service: GitHub Actions runs the offline and database tests, then moves the `deploy` branch to that commit, and the server pulls that branch every five minutes. Work on a branch, and push to `main` when the user asks.

## What this builds

Session Relay turns a Claude Code or Codex session into a short, verified handoff, stores it in a shared service, and lets any agent search and read it over MCP.

One Python package, `relay`, in three parts, plus the scripts that host it:

- `relay.local`: a stdio MCP server on the user's machine. It runs the whole capture pipeline locally (adapter → redact → Jev trim → distiller → verify → redact the record → final scan), so raw transcripts never leave the machine. A later capture of the same session continues from the earlier one and judges only the new events.
- `relay.service`: an HTTP service over Postgres + pgvector that stores, embeds and searches handoffs. It also serves the three read tools as MCP over HTTP. Each member has a token and sees only their team's handoffs; `relay-admin` manages teams and members.
- `relay.common`: the data models and the reference-material rendering both sides use.
- `deploy/`: the scripts that set up and update the hosted service. `tests/deploy` runs `auto-update.sh` for real against a temporary repository.

## The two anti-goals

Every design choice resolves toward these:

1. **Never share a secret.** Nothing leaves the machine before redaction. When unsure, redact: a value in the handoff that nobody judged is replaced. A final scan blocks the publish if a known secret format or an email address is still there.
2. **Never share wrong context.** A claim the session doesn't support, or that a later event replaced or contradicted, must not reach a verified handoff. When unsure, keep it out of the verified claims: it is returned in the `unverified` list, labelled with the reason, so the reader gets the detail and knows what to trust.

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
uv run mutmut run "relay.local.judge*"              # mutation tests for one module
uv run mutmut results                               # list surviving mutants; `uv run mutmut show <name>` for a diff
```

- `service/store.py` is only covered by `db` tests, so mutmut reports its mutants as "no tests". To mutate it, add `"-m", "db"` to `pytest_add_cli_args` in `pyproject.toml`, set `only_mutate` to the store and run with `--max-children 1` (its tests share one database).
- `live` tests call OpenAI, Anthropic or TypeSafe and cost money. Ask before running them, and say what data will be sent. The golden test (`tests/live/test_golden.py`) runs the real pipeline on a whole fixture session: about 15 to 20 cents and six minutes per fixture. It writes what it produced to `.golden/`, which is not committed.
- API keys come only from the environment: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `TYPESAFE_API_KEY`, and a member's `RELAY_TOKEN`. They are never written to config or compose files, or to anything in this repository. One exception: the hosted server keeps its own OpenAI key and database password in `/opt/relay/.env`, a root-only file outside the repository, which a person fills in on the server with `deploy/set-openai-key.sh`.
- Test secrets are fake and built at run time (for example `"sk-" + "a1B2" * 12`), never pasted in as literals.

## Check live docs, not memory

Before using any OpenAI, Anthropic or TypeSafe API detail, model name, hook behavior or MCP registration detail, read the current docs (spec §10). For TypeSafe, load the `typesafe:typesafe-ai` skill and start at `https://docs.typesafe.ai/llms.txt`.
