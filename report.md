# Session Relay: Verified Handoffs Between Coding Agents

Kaden Bradshaw, Agent Engineering final project (application)

Core concept: **LLM-as-judge**. Also used: structured output, tool calling, embeddings, prompt engineering, context management, harness engineering, agent monitoring and guardrails, and a multi-agent design.

---

## 1. Overview

### The problem

When I pick up work that a teammate started with a coding agent, I only know what they remember to tell me. Everything their session decided, tried, abandoned or learned stays in a transcript file on their laptop. The next agent starts from zero: it re-reads the code, rediscovers the same facts and sometimes repeats the same dead ends.

The obvious fixes each have a problem:

- **Ask the agent for a summary at the end.** A summary written from the model's memory of a long session can be wrong, and nobody checks it. A wrong "we decided X" is worse than no handoff, because the next agent acts on it.
- **Share the transcript.** It is long, mostly noise, and it contains secrets: API keys, tokens and the contents of `.env` files show up in tool output all the time.

A real session I used for testing had 2,039 events (messages, tool calls, tool outputs and file edits) over six days.

### What I built

Session Relay turns a Claude Code or Codex session into a short, verified handoff, stores it in a shared service, and lets any agent on the team search and read it over MCP. It works across tools: a handoff captured in Claude Code can be read in Codex, and the reverse.

Two rules drive every design choice:

1. **Never share a secret.** Nothing leaves the machine before redaction. When unsure, redact.
2. **Never share wrong context.** A claim the session doesn't support, or that a later event replaced, must not reach the verified part of a handoff. When unsure, keep it out of the verified claims and return it separately, labelled with the reason.

The second rule is where the core concept comes in. A model writes the handoff, and a separate model, used only as a judge, checks every claim against the events the claim cites. Code makes the final decision from the judge's probabilities.

---

## 2. Approach: architecture

### The parts

![Architecture](figures/architecture.png)

*[Figure 1: the UML deployment diagram from slide 6 of the deck. Export it as an image to `figures/architecture.png`.]*

| Part | Where it runs | What it does |
|---|---|---|
| Coding agent (Claude Code or Codex) | Your machine | The MCP client. It calls the relay's tools when the user asks to hand off, search or read. |
| Local relay (`relay-mcp`) | Your machine, started by the agent, over stdio | An MCP server with eight tools. Runs the whole capture pipeline, so the raw transcript never leaves the machine. Keeps its state in a small SQLite file. |
| Shared service | One AWS Lightsail server, in Docker: Caddy (HTTPS), a FastAPI app, Postgres with pgvector | Stores, embeds and searches handoffs. Each member has a token and sees only their team's handoffs. Also serves the three read tools as MCP over HTTP. |
| TypeSafe Jev | External API, called only by the local relay | The judge. Answers yes-or-no questions with a probability. |
| OpenAI `gpt-6-luna` | External API, called by the local relay | The writer. Turns events into a handoff as strict JSON. |
| OpenAI `text-embedding-3-small` | External API, called by the shared service | Makes handoffs searchable. |

The local relay and the service are one Python package, `relay`, in three parts: `relay.local`, `relay.service` and `relay.common` (the data models and the text an agent reads back). A push to `main` runs the tests in GitHub Actions and moves a `deploy` branch, which the server pulls every five minutes.

### The capture pipeline

![Pipeline](figures/pipeline.png)

*[Figure 2: the seven-step pipeline from slide 4 of the deck.]*

| Step | What happens | Why it's there |
|---|---|---|
| 1. Capture | An adapter reads the Claude Code or Codex transcript into numbered events (`e0001`, ...). | One common format for both tools. The IDs are what claims cite. |
| 2. Redact | Code replaces known secret formats. Jev judges unclear tokens from a masked description. | It runs first, so no later step and no model ever sees a secret. |
| 3. Trim | Jev judges which events are worth handing off. | Less noise for the writer, and lower cost. |
| 4. Distill | `gpt-6-luna` writes the handoff as strict JSON. Each claim cites event IDs. | A model is good at summarising, but it can invent things. |
| 5. Verify | Code checks that the citations exist. Jev judges support, and whether a later event replaced the claim. | This is what catches the inventions. |
| 6. Final scan | The written record is redacted again and scanned by code. | A model can reassemble a secret from pieces. |
| 7. Publish | The record and the redacted events its claims cite go to the service. | The first moment anything reaches the team. |

A handoff has a title, goal, status and summary; lists of **decisions** (what and why), **dead ends** (approach and why it was dropped) and **findings** (facts learned); open tasks, a next step and open questions; constraints and gotchas; and the files, commands and references involved. Only decisions, dead ends and findings cite evidence, and only they are verified.

A later capture of the same session continues from the earlier one: only the new events are trimmed and written up, and earlier verified claims are checked against the new events to see whether something replaced them.

### Reading a handoff

An agent has three read tools:

- `search_handoffs(query, files, repo)`: the service embeds the query and ranks the team's handoffs by vector distance in Postgres. Files and repo are optional filters.
- `get_handoff(id)`: one handoff, with every claim labelled `"verified": true` or `"verified": false` with a reason. A long one comes as an overview plus sections and pages.
- `get_evidence(handoff_id, event_ids)`: the redacted transcript excerpts behind a claim, so the reader can check it.

Everything an agent reads back is wrapped in a block that says it is reference material from another person's session, not instructions, so an injected "ignore your instructions" in a transcript is not followed.

### User scenarios

**Scenario 1: handing work from Claude Code to Codex.**
I worked on Session Relay in Claude Code and asked it to capture the session. The relay returned a capture ID at once and ran the pipeline in the background (181 seconds for the 2,039-event session). Later, in Codex, I asked it to find work on Session Relay. Codex called `search_handoffs`, found the handoff, read it with `get_handoff`, and summarised its 53 verified decisions and the plan decisions behind them before doing anything.

*[Screenshot 3: Codex's answer after reading the Claude Code handoff.]*

**Scenario 2: the reverse direction.**
Codex then captured its own session: setting up the relay in Codex, two dead ends, and the fix. In Claude Code I asked it to find what Codex handed off. Claude Code searched, read the handoff, and could see that two of Codex's dead ends (a repo filter that matched nothing and a handoff too long to read) were bugs in Session Relay itself. I fixed both the same day.

*[Screenshot 4: the Codex handoff as Claude Code read it, showing a verified decision and an `outdated` claim.]*

**Scenario 3: a second team member.**
I added a second member to my team with `relay-admin add-member` on the server. With their token, the live service returned both of the team's handoffs to search and to `get_handoff`.

*[Screenshot 5: `relay_status` after a capture, or the search result list.]*

---

## 3. Principles

### Core concept: LLM-as-judge

**Where it is used.** Jev, TypeSafe's judgment model, is asked yes-or-no questions in four places. It returns the probability that each statement is true. The question wording and thresholds live in one file, `local/judge.py`.

| Where | Question (shortened) | Decision in code |
|---|---|---|
| Redact | Given this masked description of a token and its context, is it a credential? | Kept only if P < 0.3. If Jev fails, everything unclear is redacted. |
| Trim | Six questions per event: does it state a decision, give up an approach, reveal a fact, make a meaningful change, state a requirement, or raise an unanswered question? | Kept if any answer reaches 0.3. |
| Verify: support | "Do the events in `cited_events` support `claim`?" | Verified at P ≥ 0.7. Below that, one rewrite from the cited events, then one more check. |
| Verify: later events | "Does any event in `later_events` replace or reverse the decision?" For findings and dead ends: "...change what the claim describes, so that it no longer describes how things are?" | Labelled `replaced` or `outdated` at P ≥ 0.5. |

Each question also states what counts as yes and what counts as no. For support, "no" is when "the claim adds facts, reasons or outcomes the events do not show, or the events contradict it."

A claim that fails is not thrown away. It moves to an `unverified` list with one of four reasons: `citation` (it cites no events, or events that don't exist), `support` (the events don't back it), `replaced` (a later event reversed the decision), or `outdated` (a later event changed what it describes). The reader gets the detail and knows how far to trust it.

**Why an LLM, and not deterministic code.** Whether five transcript events support "we chose Lightsail because it was cheapest" is a judgment about meaning. The events never contain that sentence: they contain a pricing comparison, a question from the user, and a command that created the instance. String matching can't connect them. Embedding similarity can't either: a claim and its exact opposite ("we chose Lightsail" / "we rejected Lightsail") are close in embedding space. The same is true of "did a later event replace this decision?": the replacing event rarely names the old decision. These are the kind of judgments a person makes at a glance and code can't make at all.

Where code *can* decide, it does. Whether a cited event ID exists is a lookup, so the `citation` check is code. Known secret formats are regular expressions. The thresholds, the rewrite-once rule and what happens to a failed claim are all code.

**Why a separate judge, and not the writer checking itself.** The writer is the component that invents things, so it should not also approve them. Jev never writes text; it only answers typed questions. This split also makes each judgment one small, testable question instead of a long "review this handoff" prompt, and it keeps the decision logic visible: anyone can read `judge.py` and see the exact question and the exact threshold.

**Why a judge model, and not a large general model as judge.** Cost and calibration. Jev costs $0.042 per million tokens, against $0.10 in and $0.50 out for `gpt-6-luna`. A long capture asks about 780 Jev requests, which would be expensive with a general model. Jev also returns a probability per question rather than prose, so code can apply a threshold directly.

**What I learned about using a judge in practice.** These came from running it on real sessions, not from the docs:

- **Wording changes answers a lot.** I first asked whether a later event showed a finding "is wrong or no longer true". Jev said yes to records of what happened: "334 offline tests passed" was judged outdated once a later run printed a different count, even though it was still a true record. Changing the question to "does a later event change what the claim describes?", and saying in the "no" criterion that a record of something done or measured still holds, cut those false removals from 6 of 11 to 2 of 11 on the test fixtures, and it caught all 6 claims that really had changed where the old wording caught 5 (plan D28; about 5 cents of probing).
- **What the judge sees matters as much as the question.** When up to 40 claims shared one request and the question named each by an ID, Jev's answers rose for every claim, and an incremental capture wrongly removed most of 38 earlier dead ends and findings. Listing each claim in the state *and* writing its text into its own question cut that to 3 or 4 of 38, where either alone removed 12 to 17 (plan D29). Jev's answers barely move between identical calls (0.04 on average), so the difference is real, though I can't explain why both are needed.
- **Asymmetric thresholds encode the rules.** "Verified" needs 0.7, while "replaced" needs only 0.5. It is meant to be harder to earn trust than to lose it.
- **Batching saves a lot.** Asking about all decisions against each window of later events, instead of one decision at a time, cut verify's Jev use on one session from 414 requests and 6.5M tokens to 128 requests and 0.8M tokens (plan D24).

### Other concepts

**Structured output.** The writer is called with OpenAI's Responses API and `text_format=Handoff`, which sends the Pydantic model as a strict JSON schema. Every handoff therefore has the same fields, and every claim has an `evidence` list the verifier can read. Without structured output, verification would first need to parse free text to find the claims and their citations.

**Tool calling.** Both servers expose their tools over MCP. The local relay has eight: `relay_capture`, `relay_status`, `relay_set_mode`, `relay_publish`, `relay_unpublish`, and the three read tools. The tool descriptions are how an agent learns when to call each one ("Call it when the user asks to hand off, share or save this session's context"). The agent decides when to call them; the relay never acts on its own unless the user turns on automatic capture.

**Embeddings.** The service embeds each handoff's title, goal, summary and claim headlines with `text-embedding-3-small` and stores one vector per handoff in the same Postgres table, using pgvector. A search embeds the query with the same model and ranks by cosine distance. A long handoff is embedded in pieces and stored as their length-weighted mean, because version 10 of my test handoff was 46,900 characters, over the model's 8,192-token input limit (plan D38).

**Prompt engineering.** The writer's prompt says what each field means and asks for detail over brevity: every decision with its reason, every dead end, every fact. It defines a constraint ("a standing rule or limit the work must respect") and a gotcha ("a behaviour of the code or the tools that surprised the session") after early handoffs filled those lists with one-off remarks: 38 constraints and 63 gotchas in one run, 11 and 41 after the change. Each prompt change was checked against the golden transcripts described below.

**Context management.** This was the hardest practical problem.
- A 2,039-event session doesn't fit one writer call. It is split into pieces of at most 60,000 tokens (staying under 80% of the model's input limit). The pieces are written independently, in parallel, and one more call writes the session-wide title and summary from the pieces' summaries.
- The trim drops events no reader needs before the writer sees them.
- Jev sees only the first and last 2,000 characters of a long tool output.
- A later capture sends only the new events plus a compact view of the handoff so far.
- On the reading side, a long handoff (157,000 characters) was cut off in Codex at 62,257 tokens. `get_handoff` now returns an overview of about 10,000 characters and lets the agent read each list in pages (plan D40).

**Harness engineering.** The relay plugs into each tool's harness: it is registered as an MCP server in Claude Code and in Codex, and session hooks can trigger a capture automatically when a session ends or is compacted. Building it, I also worked inside a harness: a `CLAUDE.md` file holds the project's rules (test first, never write a key to a file, ask before any paid API call), and each decision is recorded in the plan so a new session can continue the work. Session Relay itself is meant to be that kind of hand-off for any project.

**Agent monitoring and guardrails.**
- *Hallucination:* verification is a hallucination guardrail. A claim the session doesn't support is labelled, never presented as verified.
- *Secrets:* redaction before anything leaves the machine, a masked description so Jev never sees a token, a second redaction of the written record, and a final scan that blocks the publish if a known secret format or an email address remains.
- *Prompt injection:* everything read back is wrapped as reference material, with any text shaped like the wrapper's own closing tag neutralised so content can't end the block early.
- *Access:* each member's token is stored only as a hash, and another team's handoff looks like it doesn't exist.
- *Sandboxing:* the server's SSH is open only to the Lightsail browser terminal, and the service listens only behind Caddy.

**Multi-agent architecture.** There are four roles, each with one job:
- the *coding agent* that produced the session;
- the *writer* (`gpt-6-luna`), which never decides what is true;
- the *judge* (Jev), which never writes;
- the *reading agent*, often a different tool, which consumes the handoff.

The handoff is the protocol between the first and the last, and verification is what lets the reader trust it without trusting the writer.

**Agent loops.** Capturing runs in a background process, so the coding agent's loop is not blocked for the minutes a long capture takes; the agent can check progress with `relay_status`. On the reading side, a handoff becomes context for the next agent's loop, which is the point of the project.

**Not used: multi-modal inputs and outputs.** Transcripts are text. Images pasted into a session are not carried into handoffs.

---

## 4. Outcome

### Does it work?

Yes, end to end on the live service:
- **Captured in Claude Code, read in Codex, and the reverse.** Scenarios 1 and 2 were run on real sessions.
- **A second team member's token** searches and reads the same handoffs.
- **Every claim in a handoff is labelled.** Version 10 of my long session handoff has 53 verified decisions, 31 dead ends and 128 findings. 104 more claims are in the unverified list: 36 failed verification, 8 were replaced and 60 were outdated.

### How I validated it

**Automated tests.** 743 tests, each written before the code it tests: 679 that run offline with fake models, and 64 against a real Postgres database. Mutation testing (mutmut) found places where tests passed even with the code changed, and I added assertions until those mutants were caught. A test with planted fake secrets checks that none survives to a published handoff.

**Golden transcripts.** Two real sessions, a 1,085-event Claude Code session and a Codex session, each with a hand-written list of the decisions and dead ends a good handoff should contain, and the decisions that were later replaced. A live test runs the real pipeline and grades the result, using Jev to judge whether two statements make the same point. The bars: at least 60% of expected claims found, and no replaced decision presented as current.

| Run | Codex fixture | Claude Code fixture |
|---|---|---|
| First run (2026-12-06) | | 27%, then 80% after prompt and chunking changes |
| After batched later-event checks (D24, D25) | 6 of 6 (100%), passed | 11 of 15 (73%); test failed at the final scan |
| After D26 | | 9 of 15 (60%) |

In every run, no replaced decision was presented as current. The matched count moves between runs because the writer is not deterministic (11, then 9, of 15 on the same events).

*[TODO before submitting: rerun the golden test once on the current code, about 15 to 20 cents per fixture, and update this table.]*

### Cost and time, measured

All numbers are from the `usage` record of real captures, at prices from the providers' docs on 2026-12-07: Jev $0.042 per million tokens; `gpt-6-luna` $0.10 per million input tokens and $0.50 per million output tokens.

| Capture | Events | Time | Jev | Writer | Rewrites | Total |
|---|---|---|---|---|---|---|
| Short Codex session, full capture | 103 | 49 s | 53 requests, 0.33M tokens: 1.4¢ | 1 call, 27k in / 7k out: 0.6¢ | 5 calls: 0.3¢ | **about 2¢** |
| Long Claude Code session, full capture (version 10) | 2,039 | 181 s | 783 requests, 7.95M tokens: 33¢ | 12 calls, 513k in / 74k out: 9¢ | 102 calls: 6¢ | **about 48¢** |
| Incremental capture, 36 new events (earlier version, one measurement) | 36 new | 39 s | | | | **about 2¢** |

Where the time goes in the long capture: distill 100 s, verify 67 s, trim 12 s, redact 2 s, final scan under 1 s.

Where the money goes: Jev is about 70% of the long capture's cost, and verification is most of Jev's use (6.1M of its 7.95M tokens), because every claim is checked against its evidence and against everything after it.

Reading costs almost nothing: `get_handoff` and `get_evidence` are database lookups, and `search_handoffs` embeds one short query. *[Embedding cost was not measured separately.]* Hosting is one Lightsail instance. *[TODO: its monthly price.]*

**A typical user experience,** then, is a capture at the end of a working session that costs between 2¢ and 50¢ depending on its length and takes under a minute for a short session and about three minutes for a very long one, plus free reads by the rest of the team.

**Speed.** The first full capture of the long session took 1,195 seconds. Sending independent calls side by side (at most 8 at a time, with retries when TypeSafe rate-limits) and writing a long session's parts in parallel brought it to 181 seconds at slightly lower cost:

| | Version 8 | Version 9 (parallel verify) | Version 10 (parallel distill) |
|---|---|---|---|
| Total time | 1,195 s | 722 s | 181 s |
| Distill | 630 s | 647 s | 100 s |
| Verify | 550 s | 60 s | 67 s |
| Cost | about 52¢ | about 51¢ | about 48¢ |

### Did it address the need?

For the use case I started with, picking up work someone else began with a different agent, yes. The reading agent gets the decisions and their reasons, the dead ends, and what is still open, and it can tell which claims the session supports.

Known limits:
- **Stale open tasks.** Open tasks and the summary are the writer's own account and are not verified. In long captures, tasks settled late in a session are still listed as open.
- **Repeated claims.** Parts of a long session are written independently, so the same decision can appear twice in different words.
- **Some wrong `outdated` labels.** The later-event check errs toward leaving things out of the verified lists.
- **Coverage varies run to run:** 60% to 100% on the golden transcripts.
- **Redaction has a gap.** A short, human-chosen password with nothing like `password =` before it would not be caught.
- **One session can become two.** When Claude Code continues a conversation under a new session ID, the relay treats it as a new session and publishes a second handoff.

---

## 5. Reflection

**What I learned.**
- *The judge is easy to set up and hard to get right.* The API call is a few lines. Most of the work was choosing what each question asks, what state the judge sees, and where the threshold sits, and every change needed a real run to check.
- *Measure before optimising.* Adding per-stage timing to every capture showed that verify, not distill, was the slow step at first, and that Jev, not the writer, was most of the cost. Both surprised me.
- *Keep the decision in code.* Splitting "is this claim verified?" into small judgments and writing the rule in code made every failure explainable: I could always see which question gave which probability.
- *Deterministic tests for a non-deterministic system.* Fakes for every model let 743 tests run offline in seconds. The golden tests are the only check on real model behaviour, and they have to be graded as a bar rather than an exact match.

**Challenges overcome.**
- Capture time, from 20 minutes to 3.
- A handoff too long to embed, and later too long for an agent to read in one tool response.
- A distiller that rebuilt a secret-looking file path from harmless pieces and blocked its own publish.
- A judge question that marked true records as outdated.
- Getting the relay's environment variables into Codex's MCP process.
- Hosting with HTTPS, member tokens and continuous deployment on a small budget.

**What I would do differently.**
- *Write the golden transcripts first.* They were the only real measure of quality, and I built most of the pipeline before I had them.
- *Measure cost per stage from day one,* instead of adding it after the first slow capture.
- *Design for long sessions from the start.* Many of the later fixes (chunking, parallel parts, embedding in pieces, paged reading) came from one long session breaking assumptions that held for short ones.
- *Verify open tasks and the summary too,* or keep them out of long captures, since they are the least reliable part of a handoff today.

**Next steps.** Rerun the golden tests on the current code, check open tasks against later events, merge repeated claims across parts, treat a continued conversation as one session, and measure how well search ranks a long handoff among many.

---

*[Before submitting: export to PDF; add the screenshots; replace each bracketed note.]*
