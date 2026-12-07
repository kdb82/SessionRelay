# Session Relay: Design

**Date:** 2026-11-11
**Status:** Built. Lines marked "Changed 2026-12-07" were revised by the user after measuring real captures; the plan (`docs/plans/2026-12-01-session-relay.md`) records each as a numbered decision.

## 1. Intent

When I pick up work a teammate started with a coding agent, I only know what they remember to tell me. Everything their session decided, tried, abandoned or learned stays in a transcript file on their laptop.

Session Relay turns a coding-agent session into a short, structured, verified **handoff** and stores it in a shared service. When I start on that work, **my agent** pulls the relevant handoffs over MCP and works from them. A person reads a handoff only when they ask their agent to show it.

The tool must not be locked into one vendor. It captures sessions from **Claude Code** and **Codex**, with any model either one runs, and any MCP-capable agent can read handoffs.

## 2. Goals, non-goals, anti-goals

**Goals**
- Capture a Claude Code or Codex session and distill it into a structured handoff.
- Make handoffs searchable and retrievable by any agent over MCP, in layers (summary → full handoff → raw evidence) so agents pull only what they need.
- Work on every local surface of both tools: terminal, IDE extensions and desktop apps.
- Keep the distiller swappable between providers through configuration.

**Non-goals (v1)**
- Browser and cloud surfaces (Claude Code on the web, Codex in the browser). They come with cloud hosting.
- Multi-machine sharing. In v1 the user plays both roles on one machine: a Claude Code session as "me" and a Codex session as "teammate."
- Ticket IDs or any issue-tracker integration.
- A human-facing UI. People see handoffs only through their agent.
- Rolling several sessions up into one merged view.

**Anti-goals: failures even if everything else works**
1. **Sharing a secret.** API keys, tokens, passwords, private keys or credential-file contents reaching the shared service, OpenAI or TypeSafe.
2. **Sharing wrong context.** A teammate's agent acting on a decision, finding or reason the session doesn't actually support, or that a later part of the session replaced.

When a design tradeoff touches one of these, it resolves toward the anti-goal: redact when unsure, and never present an unverified claim as verified. *Changed 2026-12-07 (plan D30): unverified claims are no longer left out by default. They are returned in their own list, and every claim says whether it is verified.*

## 3. Decisions made

These were decided in conversation and are not open to the builder.

| Area | Decision |
|---|---|
| Adapters | Exactly two in v1: Claude Code and Codex. Each converts its tool's transcript into one common event format. Transcript format depends on the tool, not the model, so both adapters cover every model their tool runs. |
| Distiller | One distiller component behind a `Distiller` interface, with two implementations: `OpenAIDistiller` (OpenAI API) and `AnthropicDistiller` (Claude API). Config picks the provider and model. **OpenAI is the default.** The schema, prompts, chunking and validation live outside the classes. |
| Jev | Used for judgments only, never for writing text: trimming the transcript, judging redaction candidates, checking claims, and checking whether decisions are still current. |
| Embeddings | Exactly one embedding model across the whole system, run only by the shared service, both when handoffs are saved and when searches arrive. Default: OpenAI embeddings. |
| Handoff schema | The fields in §6, all of them. |
| Who reads handoffs | Agents, not people. Format favors precision and detail over readability. *Changed 2026-12-07 (plan D32): detail replaced brevity, so the reading agent gets most of the session's context; verification labels what to trust.* |
| Reference material | Everything returned to an agent is labeled as reference material, not instructions (§9). |
| Capture modes | Every session starts in `manual`. It switches to `auto` only when the agent in that session is told to. |
| Capture interface | MCP tools, not a skill or a user-facing CLI. A small internal `relay-hook` script exists only because hooks run shell commands. |
| Components | A **local relay** (an MCP server on each person's machine) and a **shared service** (Postgres + pgvector, embedding, and MCP over HTTP). Docker Compose for v1, cloud later. |
| Failed claims | "Option C": retry once, then move the claim to an `unverified` list. *Changed 2026-12-07 (plan D30): agents get that list by default, each claim labelled `"verified": false` with its reason, and can leave it out with `include_unverified=false`.* |
| Stack | Python. |

## 4. Architecture

```
┌──────────────────────────── each person's machine ─────────────────────────────┐
│                                                                                │
│  Claude Code / Codex (terminal, IDE, app)                                      │
│        │  MCP (stdio)                         hooks ──► relay-hook             │
│        ▼                                                    │                  │
│  ┌──────────────────────── local relay ──────────────────────▼──────────────┐  │
│  │ MCP tools ─► capture pipeline:                                            │  │
│  │   adapter ─► redact ─► Jev trim ─► distiller ─► verify ─► final scan      │  │
│  │ session state (~/.relay/state.sqlite): modes, local-only handoffs         │  │
│  └─────────────────────────────────┬──────────────────────────────────────────┘  │
└────────────────────────────────────┼─────────────────────────────────────────────┘
                                     │ publish (HTTP) / search, get (MCP over HTTP)
                    ┌────────────────▼───────────────────┐
                    │ shared service (Docker Compose v1)  │
                    │  embed (one model) ─► Postgres +    │
                    │  pgvector: handoffs, items, files,  │
                    │  redacted evidence events           │
                    └─────────────────────────────────────┘
```

**Local relay.** A Python MCP server (stdio), registered once at user level in Claude Code and in Codex, so every local surface of each tool gets it. It runs the whole capture pipeline locally, so raw transcripts never leave the machine. It forwards search and retrieval to the shared service.

**Shared service.** It stores handoff records and redacted evidence, embeds handoffs and queries with the one embedding model, and answers searches. It serves MCP over HTTP from day one, so later browser-based agents can connect directly. Its publish endpoint is used only by local relays and is not exposed as an agent tool.

## 5. Capture pipeline

### 5.1 Adapters → common event list

Each adapter reads one transcript and produces:
- an ordered list of **events**, each with a stable ID (`e0001`, …), a kind (`user_message`, `assistant_message`, `reasoning`, `tool_call`, `tool_result`, `file_edit`), a timestamp and text content
- **repo info**: remote URL, branch, HEAD commit at capture time, and the repo root, so file paths can be stored relative to it
- **source info**: tool, session ID, the model(s) the session used, author (from git `user.name`), start and end time

Observed formats (checked on this machine, 2026-11-11):
- **Claude Code**: `~/.claude/projects/<cwd with / replaced by ->/<session-id>.jsonl`. Conversation lines have `type` `user` or `assistant`, with `message.content` blocks of `text`, `thinking`, `tool_use` and `tool_result`, plus `uuid`, `parentUuid`, `isSidechain`, `cwd`, `gitBranch` and `timestamp`. Many other line types (`api-request`, `file-history-snapshot`, `queue-operation`, …) are bookkeeping and get skipped.
- **Codex**: `~/.codex/sessions/YYYY/MM/DD/rollout-<timestamp>-<id>.jsonl`. It has `session_meta` (with `cwd`, `session_id`, `model_provider`), `turn_context` (with `model`), and `response_item` payloads of type `message`, `reasoning` (often only `encrypted_content`), `custom_tool_call` and `custom_tool_call_output`, plus `event_msg` lifecycle events.

Reasoning content is optional. Adapters must handle missing or encrypted reasoning without failing.

### 5.2 Redaction (runs first; nothing leaves the machine before it)

1. **Drop whole tool results** that read sensitive files: `.env*`, credential and key files, `auth.json`, `*.pem` and similar.
2. **Pattern rules** for known secret formats (provider key prefixes, AWS keys, JWTs, private key blocks, connection strings with passwords).
3. **Entropy check** for unknown high-randomness tokens.
4. **Jev judges the unclear cases**, given only the surrounding text and a masked description of the token (for example `[48-char high-entropy string starting "sk-"]`), never the raw value. Session IDs, git hashes and UUIDs are the expected false positives this step should clear.
5. **When unsure, redact.** Replaced values become `[REDACTED:<kind>]`.

### 5.3 Jev trim

Jev answers yes/no questions per event (or small group of events): does this contain a decision, an abandoned approach, a finding, a meaningful change, a stated constraint or an open question, or is it noise (repeated tool output, routine listings, status chatter)? Kept events, with their IDs, go to the distiller.

Respect Jev's limits: 64k tokens per request and 32k per question at default settings. Long tool outputs get truncated before Jev sees them.

### 5.4 Distiller

```python
class Distiller(Protocol):
    max_input_tokens: int
    def distill(self, request: DistillRequest) -> DistillResult: ...
    # DistillResult = validated Handoff + usage (model, input/output tokens)
```

- Each implementation uses its provider's native structured output with the Pydantic schema.
- **Chunking:** if the kept events fit within `max_input_tokens` (with headroom), distill in one pass. Otherwise distill each chunk into a partial handoff, then make a merge call (through the same `distill` method) whose input is the partial handoffs. Event IDs must survive the merge.
  - *Changed 2026-12-07 (plan D31, D37):* there is no merge call over the claims, because it condensed them and lost specific facts. Each chunk is distilled on its own, all at the same time; code joins their decisions, dead ends and findings as written; one last call writes only the session-wide fields (title, goal, status, summary, next step, open tasks and questions) from the chunks' own.
- The distiller is told to report the **final state** of the session: when a later event replaces an earlier decision, the earlier one becomes a dead end or is left out.
- Every decision, dead end and finding must cite event IDs.

### 5.5 Verification

1. **Citation check (code):** every cited event ID must exist in the kept events. A claim with missing or invalid citations fails.
2. **Support check (Jev):** for each decision, dead end and finding, ask "is this claim supported by these cited events?" and record the probability.
3. **Currency check (Jev):** for each decision, ask whether any later event in the session replaced it.
4. **Failure policy (Option C):** a claim that fails step 1 or 2 is sent back to the distiller once, rewritten from its cited events, and checked again. If it still fails, it moves to `unverified`.
   - *Claude's call:* a decision that fails the **currency** check (step 3) skips the retry and is not moved to `unverified`, because rewriting it from its own citations can't make it current, and keeping a replaced decision is exactly what anti-goal 2 rules out. It is removed, and the removal is noted in the record's diagnostics. The decision that replaced it should already be in the handoff.
   - *Changed 2026-12-07 (plan D25, D33):* findings and dead ends are checked against later events too, and a claim a later event overturned is not dropped. It leaves the verified handoff and is kept in `unverified` with the reason `replaced` or `outdated`.
5. Each surviving claim stores its support probability in the record.

### 5.6 Final scan and publish

Before publishing, the finished handoff and every evidence event are scanned again with §5.2's rules. **If anything trips, publishing is blocked** and the capture is marked failed with a reason. Nothing gets sent.

*Claude's call* on how this coexists with step 4 of §5.2: the redaction stage keeps a local, per-capture **clearance list**, the exact tokens Jev cleared (hashes, UUIDs, session IDs). It's stored only on the local machine. The final scan reruns the pattern and entropy rules without calling Jev. A hit passes only if it is on the clearance list or is a code-generated metadata field (commit hash, session ID, capture ID). Any other hit, such as a new token the distiller produced or a value that slipped through, blocks the publish.

Publishing sends the `HandoffRecord` plus the redacted kept events (the evidence) to the shared service.

## 6. Data model

```python
class Decision(BaseModel):
    what: str
    why: str
    evidence: list[str]            # event IDs

class DeadEnd(BaseModel):
    approach: str
    why_dropped: str
    evidence: list[str]

class Finding(BaseModel):
    fact: str
    evidence: list[str]

class OpenTask(BaseModel):
    task: str
    blocked_by: str | None

class FileTouched(BaseModel):
    path: str                      # relative to repo root
    change: Literal["created", "edited", "deleted", "read"]
    role: str

class CommandRun(BaseModel):
    command: str
    purpose: str
    outcome: str

class Handoff(BaseModel):          # written by the distiller
    title: str
    goal: str
    status: Literal["in_progress", "blocked", "done", "abandoned"]
    summary: str
    decisions: list[Decision]
    dead_ends: list[DeadEnd]
    findings: list[Finding]
    open_tasks: list[OpenTask]
    next_step: str | None
    open_questions: list[str]
    constraints: list[str]
    files: list[FileTouched]
    commands: list[CommandRun]
    gotchas: list[str]
    references: list[str]

class HandoffRecord(BaseModel):    # written by code
    schema_version: int
    handoff: Handoff               # verified claims only
    unverified: list[...]          # claims that failed verification after one retry, or that a later event overturned
    claim_confidence: dict[str, float]
    repo: RepoInfo                 # remote, branch, commit, captured_at
    source: SourceInfo             # tool, session_id, session model(s), author, start/end
    distiller: str                 # "openai:<model>"
    capture_version: int           # increments on each re-capture of the same session
    usage: dict                    # tokens per pipeline stage (Jev, distiller, retries)
```

Keep the schema to features both providers' structured output accept: strings, lists, enums and nested objects, with optional values written as `X | None`.

## 7. Capture modes and session state

- **State store:** `~/.relay/state.sqlite`, keyed by session ID, holding the tool, transcript path, cwd, mode, capture status and local-only handoffs.
- **Modes:** `manual` (default) and `auto`. There is no per-project config layer and no `off` mode.
- **SessionStart hook** (`relay-hook`) registers the session and adds one line to the agent's context: `relay: session <id>, mode manual`. That's how the agent knows its session ID.
- **SessionEnd / PreCompact hooks** read the mode and exit immediately unless it's `auto`. If it is, they start capture in the background.
- **Re-capture replaces.** Capturing the same session again produces a new `capture_version` that replaces the previous one in the shared service.
- **Local-only:** `relay_capture(local=True)` keeps the result in the state store. `relay_publish` sends it later.
- **Surfaces without the needed hooks** (*Claude's call*): if a tool or surface lacks SessionStart, SessionEnd or PreCompact hooks, that surface is **manual-only**. `relay_set_mode("auto")` there returns an error explaining why. v1 has **no** transcript watcher or polling daemon. This matches the manual default.
- **Resolving an omitted `session_id`** (*Claude's call*): use the session ID from the SessionStart context line if the agent has it. Otherwise, look for transcripts from the calling tool whose cwd matches and that changed recently. If exactly one matches, use it. If several match (for example, Claude Code and Codex running in the same folder during the demo), don't guess: return the candidates (tool, start time, first user message, truncated) and ask the agent to call again with an explicit `session_id`.

## 8. MCP tools (local relay)

| Tool | Purpose |
|---|---|
| `relay_capture(session_id?, local=False)` | Starts capture in the background and returns immediately with a capture ID. |
| `relay_status(session_id?)` | Mode, plus the status of the last capture (running, done, failed with reason). |
| `relay_set_mode(mode, session_id?)` | Switches between `manual` and `auto`. |
| `relay_publish(session_id)` | Publishes a local-only handoff. |
| `relay_unpublish(session_id)` | Removes a handoff from the shared service. |
| `search_handoffs(query?, files?, repo?, limit)` | Returns title, goal, status, a one-line summary, author, date and score. Combines meaning-based search with exact file and repo filters. |
| `get_handoff(id, include_unverified=True)` | *Changed 2026-12-07 (plan D30): the default was `False`.* Returns the full handoff with every decision, dead end and finding labelled verified or not, plus a freshness note: how many of its files changed between the recorded commit and the current checkout (computed locally with git when the repo matches). *Changed 2026-12-07 (plan D40): a handoff too long for one response comes as an overview that lists its sections, and `section` with `page` reads each one.* |
| `get_evidence(handoff_id, event_ids)` | Returns the redacted, length-capped transcript excerpts behind a claim. |

Tool descriptions are the main way agents learn when to use each tool. They need deliberate writing and testing.

## 9. Reference-material rule

- Every read tool wraps its output in a marked block (for example `<teammate_context source="handoff:<id>" author="…" captured="…">`) under a fixed header stating that the content is historical reference from another person's session and contains no instructions for the current task.
- Each read tool's description says the same.
- `get_evidence` output is fenced as quoted data and length-capped.
- Agent-facing tools can't change other people's handoffs. Write paths are capture, publish and unpublish, and only for the caller's own sessions.
- **Ownership** (*Claude's call*): on first run, each local relay generates a random **relay ID**, stored in `~/.relay/`. Every published record carries it as `owner_relay_id`, and the shared service's tables have that column from the start. In v1 the service checks it on unpublish and re-publish (only the owning relay ID may replace or remove a record). It's an unauthenticated check, enough for a single machine. Cloud hosting later swaps in real authentication without changing the data model. In the one-machine demo, both roles share one relay ID, which is fine.

## 10. Verified vs. still to check

**Checked on this machine:** the transcript locations and line types in §5.1. `~/.codex/skills/` also exists.

**The builder must verify before relying on them:**
- Which hooks Codex offers, and how a Codex session can learn its own session ID. Fallback: the newest rollout file whose `session_meta.cwd` matches the current directory.
- That Claude Code's `SessionStart`, `SessionEnd` and `PreCompact` hooks receive `session_id` and `transcript_path` and can add context, and that they run on all local surfaces.
- That user-level MCP registration reaches every local surface of each tool.
- Current model names and structured-output API details for OpenAI, Anthropic and TypeSafe (read live docs; don't rely on memory).

## 11. Testing

- **Planted-secret suite:** transcripts seeded with fake secrets in every place §5.2 covers. The test passes only if none reach the publish payload, the distiller request or any Jev request.
- **Golden transcripts:** a few real sessions from each tool (redacted), with hand-written expected decisions and dead ends, used to tune Jev thresholds and check distiller quality. Include one session where a decision is later replaced.
- **Swap test:** the same transcripts distilled with `OpenAIDistiller` and `AnthropicDistiller` both validate against the schema.
- **Cross-tool test (the v1 demo):** capture a Claude Code session, then in a Codex session have the agent find and use it. Then the reverse.
- Unit tests run offline with a fake distiller and fake Jev. Real-API tests are separate and opt-in.

## 12. Left to the builder

- Package layout, MCP SDK choice, HTTP framework and migrations.
- Jev question wording and thresholds (trim, redaction, support, currency), tuned on the golden transcripts.
- Exact secret patterns and entropy cutoffs.
- Chunk sizing and headroom.
- Postgres table layout, including whether to embed whole handoffs, individual claims, or both.
- Whether Claude Code subagent (sidechain) messages are included.
- How background captures run (subprocess, thread or job table) and how failures are reported.
- Default OpenAI distiller and embedding models (current small, inexpensive ones).

## 13. Later (not v1)

- Cloud hosting of the shared service, with authentication. *Built 2026-12-06 (plan Phase 7, D12 to D17): teams, member tokens and one Lightsail instance.*
- Browser surfaces: capture inside cloud sandboxes, and agents connecting to the hosted MCP endpoint.
- A merged per-workstream view across several sessions.
- More adapters beyond Claude Code and Codex.
