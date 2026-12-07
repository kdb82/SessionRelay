# Session Relay

Session Relay turns a Claude Code or Codex session into a short, verified handoff. The handoff records what the session decided, tried and abandoned, learned, and left open. Session Relay stores it in a shared service, where any agent can search for it and read it. Another agent, in either tool, can then pick up the work without rereading the session.

- **Design:** [`docs/specs/2026-11-11-session-relay-design.md`](docs/specs/2026-11-11-session-relay-design.md)
- **Implementation plan:** [`docs/plans/2026-12-01-session-relay.md`](docs/plans/2026-12-01-session-relay.md)

## How it fits together

- **`relay-mcp`** is a local MCP server, one per coding tool. Its tools are:
  - for this session: `relay_capture`, `relay_status`, `relay_set_mode`, `relay_publish` and `relay_unpublish`
  - for reading handoffs: `search_handoffs`, `get_handoff` and `get_evidence`
- **`relay-hook`** runs on session start, end and compaction.
  - On start, it tells the agent its session ID.
  - On end or compaction, it starts a capture if the session is in `auto` mode.
- **Captures run in a background process on your machine.** Each one reads the transcript, removes secrets, trims it, distills a handoff, verifies the handoff, and checks it once more for secrets. Only the finished handoff and its redacted evidence leave the machine.
- **`relay-service`** is the shared service. It runs on Postgres with pgvector and stores, embeds and searches handoffs. It serves the three read tools over MCP at `/mcp`.

## Setup

These steps change your personal Claude Code and Codex settings, so run them yourself.

### 1. Start the shared service

```bash
docker compose up -d --build
```

It listens on `http://localhost:8787`. Set `OPENAI_API_KEY` in your shell before running the command: the service embeds every handoff it stores and every search query. It starts without the key, but then every publish, and every search with a query, fails with "OPENAI_API_KEY is not set on the shared service".

### 2. Install the commands

```bash
uv tool install --editable .
```

This puts `relay-mcp` and `relay-hook` on your `PATH` (usually `~/.local/bin`). Find their full paths for the hook settings below:

```bash
which relay-hook
```

### 3. API keys

Captures need `TYPESAFE_API_KEY`, plus `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` for the distiller (OpenAI by default; set `distiller_provider = "anthropic"` in `~/.relay/config.toml` to switch). Keys are read only from the environment, never from a config file.

To reach the shared service you also need `RELAY_TOKEN`, your personal member token. Whoever runs the service gives it to you (see "Teams and members" below). It is read only from the environment, like the other keys.

- **Claude Code:** export them in the shell that starts Claude Code. The MCP server and hooks inherit that environment.
- **Codex:** MCP servers get a filtered environment, so the server must be told which variables to pass through. Step 5 does this with `env_vars`, which names the variables without storing their values.

### 4. Claude Code

Register the MCP server for all your projects:

```bash
claude mcp add --scope user --transport stdio relay -- relay-mcp --tool claude_code
```

The Claude desktop app does not start from your shell, so the server it starts gets none of the variables from step 3 and falls back to `http://localhost:8787`. If you use the desktop app, register the server through your shell instead, so it loads your profile first (shown for zsh, with the variables exported in `~/.zshrc`):

```bash
claude mcp add --scope user --transport stdio relay -- zsh -ic "exec relay-mcp --tool claude_code"
```

This stores no key or token in Claude Code's settings. Your profile must print nothing when it loads, or the output breaks the connection.

Add the hooks to `~/.claude/settings.json`, using the path from `which relay-hook`:

```json
{
  "hooks": {
    "SessionStart": [{ "hooks": [{ "type": "command", "command": "/Users/you/.local/bin/relay-hook --tool claude_code", "timeout": 10 }] }],
    "SessionEnd":   [{ "hooks": [{ "type": "command", "command": "/Users/you/.local/bin/relay-hook --tool claude_code", "timeout": 5 }] }],
    "PreCompact":   [{ "hooks": [{ "type": "command", "command": "/Users/you/.local/bin/relay-hook --tool claude_code", "timeout": 10 }] }]
  }
}
```

### 5. Codex

Add the server to `~/.codex/config.toml`. `codex mcp add relay -- relay-mcp --tool codex` also works, but it can't set `env_vars`.

```toml
[mcp_servers.relay]
command = "relay-mcp"
args = ["--tool", "codex"]
env_vars = ["TYPESAFE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "RELAY_TOKEN"]
```

Add the hooks to `~/.codex/hooks.json`:

```json
{
  "hooks": {
    "SessionStart": [{ "hooks": [{ "type": "command", "command": "/Users/you/.local/bin/relay-hook --tool codex", "timeout": 10 }] }],
    "SessionEnd":   [{ "hooks": [{ "type": "command", "command": "/Users/you/.local/bin/relay-hook --tool codex", "timeout": 3 }] }],
    "PreCompact":   [{ "hooks": [{ "type": "command", "command": "/Users/you/.local/bin/relay-hook --tool codex", "timeout": 10 }] }]
  }
}
```

Codex skips hooks until you trust them. In the CLI, run `/hooks` and trust the three relay hooks. In the desktop app, use Settings > Hooks. Restart the IDE extension or the app after changing the config.

### 6. Use it

- **Capture:** ask the agent to hand off or save the session. It calls `relay_capture`, then `relay_status` to see when the capture is done.
- **Capture again later:** a second capture of the same session only processes what happened since the first, and adds it to the earlier handoff. Ask for a full capture (`full=true`) to rebuild the handoff from the whole session.
- **Pick up work:** in another session, ask the agent to find earlier work on a topic or file. It calls `search_handoffs` and `get_handoff`.
- **Automatic captures:** ask the agent to switch to auto mode. It then captures when the session ends or is compacted.

Each capture writes a log to `~/.relay/logs/<capture_id>.log`, and each hook error goes to `~/.relay/logs/hook.log`.

## Hosting the shared service

To share handoffs between machines, run the service on a server instead of `localhost`. The `deploy/` folder sets it up on one Amazon Lightsail instance (1 GB, $7 a month): Postgres, the service, and Caddy for HTTPS, all in Docker Compose.

**What you need:** an AWS account, and a domain with a Route 53 hosted zone.

### Deploy

```bash
aws cloudformation deploy --stack-name session-relay --template-file deploy/lightsail.yaml --parameter-overrides DomainName=relay.example.com HostedZoneId=Z0123456789
```

This creates the instance, a static IP and the DNS record. On first boot the instance installs Docker, clones this repository and starts the service. Allow about 10 minutes, then check:

```bash
curl https://relay.example.com/healthz
```

### Finish on the server

Open the instance in the Lightsail console and choose **Connect using SSH**. SSH is open only to that browser terminal, not to the internet.

1. Give the service its OpenAI key, which it needs to store and search handoffs. The script asks for the key without showing it:

   ```bash
   sudo /opt/relay/app/deploy/set-openai-key.sh
   ```

2. Create your team and its first member (see "Teams and members" below):

   ```bash
   sudo relay-admin create-team my-team
   ```

   ```bash
   sudo relay-admin add-member my-team ana
   ```

### On each member's machine

Add these to the shell profile, next to the other keys:

```bash
export RELAY_SERVICE_URL="https://relay.example.com"
export RELAY_TOKEN="relay_..."
```

### Looking after it

| Task | Command on the server |
|---|---|
| Deploy now, without waiting for the timer | `sudo /opt/relay/app/deploy/update.sh` |
| See what was deployed and when | `sudo tail -20 /var/log/relay-deploy.log` |
| See what's running | `sudo relay-compose ps` |
| Read the service's log | `sudo relay-compose logs service` |
| First-boot log | `sudo cat /var/log/relay-bootstrap.log` |

- **Updates deploy themselves.** Every push to `main` runs the tests on GitHub (`.github/workflows/deploy.yml`). When they pass, the `deploy` branch moves to that commit. The server checks that branch every 5 minutes and, when it has moved, rebuilds and restarts the service. If the health check doesn't answer afterwards, it puts the previous commit back and leaves the bad one alone until a newer commit arrives. Nothing on GitHub can reach the server, and no secrets are stored there.
- **Backups:** the database is dumped nightly to `/opt/relay/backups` and kept for 7 days, and Lightsail takes a daily snapshot of the whole instance (billed at $0.05 per GB a month).
- **Secrets:** the database password and the OpenAI key live in `/opt/relay/.env`, readable only by root. Neither is in this repository or in the CloudFormation stack.
- **Take it down:** `aws cloudformation delete-stack --stack-name session-relay` removes the instance, its IP and the DNS record, and with them every stored handoff. Snapshots are kept and billed until you delete them.

## Teams and members

Every request to the shared service needs a member's token, and a member sees only their own team's handoffs. A handoff from another team looks like it doesn't exist. The service stores only a hash of each token.

Members are managed with `relay-admin`, on the machine that runs the service. On the hosted server it is `sudo relay-admin ...`; with local Docker Compose it is `docker compose exec service relay-admin ...`. There is no admin page or endpoint: whoever can log in to that machine manages the members.

```bash
docker compose exec service relay-admin create-team my-team
```

```bash
docker compose exec service relay-admin add-member my-team ana
```

`add-member` prints the member's token once. Send it to them privately; they put it in their environment as `RELAY_TOKEN`.

| Command | What it does |
|---|---|
| `relay-admin create-team <team>` | Creates a team |
| `relay-admin add-member <team> <name>` | Adds a member and prints their token once |
| `relay-admin remove-member <team> <name>` | Their token stops working at once; their handoffs stay with the team |
| `relay-admin rotate-token <team> <name>` | Replaces a member's token, for example if it leaked |
| `relay-admin list-members [<team>]` | Lists members; never shows tokens |

## Development

See [CLAUDE.md](CLAUDE.md) for the test commands. In short:

- `uv run pytest` runs the offline tests.
- `uv run pytest -m db` needs the database from `docker compose up -d db`.
- `uv run pytest -m live` calls the paid APIs.

## Verified behavior (2026-12-02)

Checked against the live docs (code.claude.com/docs, learn.chatgpt.com/docs, and the openai/codex source at release rust-v0.173.0), and by running the commands on macOS.

**Claude Code**
- **Hook input:** `SessionStart`, `SessionEnd` and `PreCompact` receive `session_id`, `transcript_path`, `cwd` and `hook_event_name` on stdin.
- **Context:** a `SessionStart` hook's plain-text stdout is added to the agent's context.
- **SessionEnd timeout:** about 1.5 s by default; a larger `timeout` in settings raises it, up to 60 s.
- **Where it applies:** user-scope MCP servers live in `~/.claude.json` and hooks in `~/.claude/settings.json`. The terminal, VS Code, JetBrains and the desktop app read the same settings files. The docs don't say outright that user-scope MCP servers reach the IDE extensions and the desktop Code tab, so check `/mcp` in each.
- **Project folder:** a stdio MCP server's working directory isn't documented, but `CLAUDE_PROJECT_DIR` is set in its environment, so `relay-mcp` uses that.

**Codex**
- **Hooks exist:** `SessionStart`, `SessionEnd` and `PreCompact`, with the same stdin fields. `transcript_path` can be null.
- **Context:** `SessionStart` stdout is added to the model's context.
- **SessionEnd timeout:** 1 s by default, 3 s at most.
- **Trust:** hooks run only after the user trusts them.
- **Session IDs:** `session_id` is the root session's ID. A forked thread keeps its parent's ID, and `SessionEnd` doesn't fire for it.
- **Where it applies:** the CLI, the IDE extension and the desktop app share `~/.codex/config.toml`.
- **Server environment:** MCP servers start in the session's folder, with a filtered environment.
- **Transcripts:** they live in `~/.codex/sessions/YYYY/MM/DD/rollout-<time>-<thread id>.jsonl`. Rollouts older than about 7 days may be compressed to `.jsonl.zst`.

**Tried here**
- **Hook speed:** `relay-hook` answers a `SessionStart` or `SessionEnd` event in under 0.3 s.
- **Background capture:** the capture process it starts keeps running after the hook exits, and writes its outcome to `~/.relay/state.sqlite`.
- **MCP server:** `relay-mcp` serves all eight tools over stdio to a real MCP client. An unreachable service comes back to the agent as a one-line error.

## Known limits

- **Old Codex sessions:** the Codex adapter doesn't read compressed `.jsonl.zst` rollouts yet, so sessions more than about a week old can't be captured.
- **Forked Codex threads:** these share their parent's session ID and get no `SessionEnd` hook, so capture them with `relay_capture`.
