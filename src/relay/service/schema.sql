-- Shared service tables. {dimensions} is filled in from the embedder by HandoffStore.init_schema.
CREATE EXTENSION IF NOT EXISTS vector;

-- One row per captured session. A re-capture replaces the row and keeps its id (plan D9).
CREATE TABLE IF NOT EXISTS handoffs (
    id              uuid PRIMARY KEY,
    tool            text NOT NULL,
    session_id      text NOT NULL,
    owner_relay_id  text NOT NULL,          -- only this relay may replace or remove the row (spec §9)
    capture_version integer NOT NULL,
    repo_remote     text,
    author          text,
    captured_at     timestamptz NOT NULL,
    record          jsonb NOT NULL,         -- the whole HandoffRecord
    embedding       vector({dimensions}) NOT NULL,
    UNIQUE (tool, session_id)
);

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
