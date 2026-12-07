-- Shared service tables. {dimensions} is filled in from the embedder by HandoffStore.init_schema.
CREATE EXTENSION IF NOT EXISTS vector;

-- A team's handoffs are visible only to its members (plan D13).
CREATE TABLE IF NOT EXISTS teams (
    id         uuid PRIMARY KEY,
    name       text NOT NULL UNIQUE,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- A member signs in with a personal token. Only the token's SHA-256 hash is stored (plan D12).
CREATE TABLE IF NOT EXISTS members (
    id         uuid PRIMARY KEY,
    team_id    uuid NOT NULL REFERENCES teams (id) ON DELETE CASCADE,
    name       text NOT NULL,
    token_hash text NOT NULL UNIQUE,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (team_id, name)
);

-- One row per captured session and team. A re-capture replaces the row and keeps its id (plan D9, D14).
CREATE TABLE IF NOT EXISTS handoffs (
    id              uuid PRIMARY KEY,
    team_id         uuid REFERENCES teams (id) ON DELETE CASCADE,
    member_id       uuid REFERENCES members (id) ON DELETE SET NULL,  -- who published; kept when they leave
    tool            text NOT NULL,
    session_id      text NOT NULL,
    owner_relay_id  text NOT NULL,          -- only this relay may replace or remove the row (spec §9)
    capture_version integer NOT NULL,
    repo_remote     text,
    author          text,
    captured_at     timestamptz NOT NULL,
    record          jsonb NOT NULL,         -- the whole HandoffRecord
    embedding       vector({dimensions}) NOT NULL
);
-- Databases made before teams existed: add the columns and swap the old one-per-session rule.
-- Their old rows keep a NULL team and are returned to nobody.
ALTER TABLE handoffs ADD COLUMN IF NOT EXISTS team_id uuid REFERENCES teams (id) ON DELETE CASCADE;
ALTER TABLE handoffs ADD COLUMN IF NOT EXISTS member_id uuid REFERENCES members (id) ON DELETE SET NULL;
ALTER TABLE handoffs DROP CONSTRAINT IF EXISTS handoffs_tool_session_id_key;
CREATE UNIQUE INDEX IF NOT EXISTS handoffs_team_session ON handoffs (team_id, tool, session_id);

-- Files each handoff touched, for exact file filters in search.
CREATE TABLE IF NOT EXISTS handoff_files (
    handoff_id uuid NOT NULL REFERENCES handoffs (id) ON DELETE CASCADE,
    path       text NOT NULL
);
CREATE INDEX IF NOT EXISTS handoff_files_path ON handoff_files (path);

-- The redacted kept events behind a handoff's claims (get_evidence).
CREATE TABLE IF NOT EXISTS evidence_events (
    handoff_id uuid NOT NULL REFERENCES handoffs (id) ON DELETE CASCADE,
    event_id   text NOT NULL,
    event      jsonb NOT NULL,
    PRIMARY KEY (handoff_id, event_id)
);
