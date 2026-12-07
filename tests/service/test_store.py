"""Needs Postgres with pgvector: docker compose up -d db, then uv run pytest -m db"""

import json
from datetime import UTC, datetime, timedelta

import psycopg
import pytest

from relay.common.events import Event, estimate_tokens
from relay.common.models import DeadEnd, Decision, FileTouched, Finding, HandoffRecord, RepoInfo, SourceInfo
from relay.service.store import EMBEDDING_INPUT_TOKENS, HandoffStore, Member, NameTaken, NotFound, NotOwner
from tests.fakes import FakeEmbedder, make_handoff
from tests.service.conftest import DSN

pytestmark = pytest.mark.db

NOW = datetime(2026, 12, 1, tzinfo=UTC)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


class Scoped:
    """A store with one member bound, so tests read as that member's calls."""

    def __init__(self, raw: HandoffStore, member: Member):
        self.raw, self.member = raw, member

    def publish(self, record, evidence):
        return self.raw.publish(self.member, record, evidence)

    def unpublish(self, tool, session_id, owner_relay_id):
        return self.raw.unpublish(self.member, tool, session_id, owner_relay_id)

    def search(self, query, files, repo, **kwargs):
        return self.raw.search(self.member, query, files, repo, **kwargs)

    def get(self, handoff_id):
        return self.raw.get(self.member, handoff_id)

    def evidence(self, handoff_id, event_ids):
        return self.raw.evidence(self.member, handoff_id, event_ids)


@pytest.fixture
def raw(embedder: FakeEmbedder, test_database: str) -> HandoffStore:
    with psycopg.connect(DSN, autocommit=True) as db:
        db.execute("DROP TABLE IF EXISTS evidence_events, handoff_files, handoffs, members, teams CASCADE")
    store = HandoffStore(DSN, embedder)
    store.init_schema()
    store.create_team("alpha")
    store.create_team("beta")
    return store


@pytest.fixture
def store(raw: HandoffStore) -> Scoped:
    """Team alpha's member Ana."""
    return Scoped(raw, raw.add_member("alpha", "Ana")[0])


@pytest.fixture
def other(raw: HandoffStore) -> Scoped:
    """Team beta's member Bo."""
    return Scoped(raw, raw.add_member("beta", "Bo")[0])


def record(session_id: str = "s1", *, owner: str = "relay-a", version: int = 1, title: str = "Add retry",
           files: list[str] = (), remote: str = "github.com/o/n", minutes: int = 0,
           summary: str | None = None, **handoff_fields) -> HandoffRecord:
    fields = dict(
        title=title, summary=summary if summary is not None else f"{title} done. More detail follows.",
        decisions=[Decision(what=f"{title} decision", why="w", evidence=["e0001"])],
        files=[FileTouched(path=p, change="edited", role="r") for p in files],
    ) | handoff_fields
    return HandoffRecord(
        schema_version=1,
        handoff=make_handoff(**fields),
        unverified=[], claim_confidence={"decision:0": 0.9},
        repo=RepoInfo(remote=remote, branch="main", commit="a" * 40, captured_at=NOW + timedelta(minutes=minutes)),
        source=SourceInfo(tool="codex", session_id=session_id, models=["m"], author="Ana", started_at=NOW, ended_at=NOW),
        distiller="fake:model", capture_version=version, usage={}, owner_relay_id=owner, diagnostics=[],
    )


def events(*ids: str) -> list[Event]:
    return [Event(id=i, kind="tool_result", timestamp=NOW, text=f"output {i}") for i in ids]


def test_publish_then_get_round_trips(store: Scoped):
    handoff_id = store.publish(record(), events("e0001"))
    assert store.get(handoff_id) == record()


def test_republish_replaces_and_keeps_id(store: Scoped):
    first = store.publish(record(version=1, title="Old"), events("e0001", "e0002"))
    second = store.publish(record(version=2, title="New"), events("e0003"))
    assert first == second
    assert store.get(first).handoff.title == "New"
    assert store.evidence(first, ["e0001", "e0002", "e0003"]) == events("e0003")
    assert len(store.search(None, None, None)) == 1


def test_republish_by_other_relay_is_refused(store: Scoped):
    handoff_id = store.publish(record(owner="relay-a", title="Mine"), [])
    with pytest.raises(NotOwner):
        store.publish(record(owner="relay-b", title="Theirs"), [])
    assert store.get(handoff_id).handoff.title == "Mine"


def test_unpublish_removes_handoff_and_evidence(store: Scoped):
    handoff_id = store.publish(record(), events("e0001"))
    store.unpublish("codex", "s1", "relay-a")
    with pytest.raises(NotFound):
        store.get(handoff_id)
    with psycopg.connect(DSN) as db:
        assert db.execute("SELECT count(*) FROM evidence_events").fetchone()[0] == 0


def test_unpublish_by_other_relay_is_refused(store: Scoped):
    store.publish(record(), [])
    with pytest.raises(NotOwner):
        store.unpublish("codex", "s1", "relay-b")


def test_unpublish_unknown_is_not_found(store: Scoped):
    with pytest.raises(NotFound):
        store.unpublish("codex", "nope", "relay-a")


def test_search_ranks_closest_first(store: Scoped, embedder: FakeEmbedder):
    store.publish(record("s1", title="Alpha"), [])
    target = store.publish(record("s2", title="Beta"), [])
    store.publish(record("s3", title="Gamma"), [])
    beta_text = next(t for t in embedder.texts if t.startswith("Beta"))
    results = store.search(beta_text, None, None)
    assert results[0].id == target
    assert results[0].score == pytest.approx(1.0)
    assert results[0].summary_line == "Beta done."
    assert results[0].author == "Ana"


def test_search_filters_by_file(store: Scoped):
    store.publish(record("s1", files=["src/a.py"]), [])
    wanted = store.publish(record("s2", files=["src/b.py", "src/c.py"]), [])
    assert [r.id for r in store.search(None, ["src/c.py"], None)] == [wanted]


def test_search_filters_by_repo(store: Scoped):
    store.publish(record("s1", remote="github.com/o/one"), [])
    wanted = store.publish(record("s2", remote="github.com/o/two"), [])
    assert [r.id for r in store.search("anything", None, "github.com/o/two")] == [wanted]


@pytest.mark.parametrize(
    "repo", ["SessionRelay", "sessionrelay", "owner/SessionRelay", "OWNER/sessionrelay", "GitHub.com/Owner/SessionRelay"]
)
def test_search_repo_filter_matches_the_end_of_the_remote_whatever_the_case(store: Scoped, repo: str):
    store.publish(record("s1", remote="github.com/o/one"), [])
    wanted = store.publish(record("s2", remote="github.com/Owner/SessionRelay"), [])
    store.publish(record("s3", remote="github.com/Owner/NotSessionRelay"), [])
    assert [r.id for r in store.search(None, None, repo)] == [wanted]


@pytest.mark.parametrize("repo", ["Relay", "wner/SessionRelay", "SessionRela", "%", "github.com/Owner"])
def test_search_repo_filter_matches_whole_path_parts_only(store: Scoped, repo: str):
    store.publish(record("s1", remote="github.com/Owner/SessionRelay"), [])
    assert store.search(None, None, repo) == []


def test_search_without_query_is_newest_first(store: Scoped):
    old = store.publish(record("s1", minutes=0), [])
    new = store.publish(record("s2", minutes=5), [])
    results = store.search(None, None, None)
    assert [r.id for r in results] == [new, old]
    assert all(r.score is None for r in results)


def test_evidence_returns_only_requested_ids(store: Scoped):
    handoff_id = store.publish(record(), events("e0001", "e0002", "e0003"))
    assert store.evidence(handoff_id, ["e0003", "e0001"]) == events("e0001", "e0003")


def test_get_unknown_id_raises_not_found(store: Scoped):
    with pytest.raises(NotFound):
        store.get("00000000-0000-0000-0000-000000000000")
    with pytest.raises(NotFound):
        store.get("not-a-uuid")


def test_errors_name_the_session_or_handoff(store: Scoped):
    store.publish(record(owner="relay-a"), [])
    with pytest.raises(NotOwner, match="codex session s1 belongs to another relay"):
        store.publish(record(owner="relay-b"), [])
    with pytest.raises(NotOwner, match="codex session s1 belongs to another relay"):
        store.unpublish("codex", "s1", "relay-b")
    with pytest.raises(NotFound, match="no handoff for codex session nope"):
        store.unpublish("codex", "nope", "relay-a")
    missing = "00000000-0000-0000-0000-000000000000"
    with pytest.raises(NotFound, match=f"no handoff {missing}"):
        store.get(missing)
    with pytest.raises(NotFound, match=f"no handoff {missing}"):
        store.evidence(missing, ["e0001"])
    with pytest.raises(NotFound, match="no handoff not-a-uuid"):
        store.get("not-a-uuid")


def test_search_limit_defaults_to_10_and_is_clamped_to_1_to_100(store: Scoped):
    for n in range(101):
        store.publish(record(f"s{n}", minutes=n), [])
    assert len(store.search(None, None, None)) == 10
    assert len(store.search(None, None, None, limit=3)) == 3
    assert len(store.search(None, None, None, limit=0)) == 1
    assert len(store.search(None, None, None, limit=500)) == 100


def test_search_applies_file_and_repo_filters_together(store: Scoped):
    store.publish(record("s1", files=["src/a.py"], remote="github.com/o/one"), [])
    store.publish(record("s2", files=["src/b.py"], remote="github.com/o/two"), [])
    wanted = store.publish(record("s3", files=["src/a.py"], remote="github.com/o/two"), [])
    assert [r.id for r in store.search("retry", ["src/a.py"], "github.com/o/two")] == [wanted]


def test_embedding_text_joins_title_goal_summary_and_claims(store: Scoped, embedder: FakeEmbedder):
    store.publish(record(
        title="T", summary="S.", goal="G",
        decisions=[Decision(what="D", why="w", evidence=["e0001"])],
        dead_ends=[DeadEnd(approach="X", why_dropped="y", evidence=["e0001"])],
        findings=[Finding(fact="F", evidence=["e0001"])],
    ), [])
    assert embedder.texts == ["T\nG\nS.\nD\nX\nF"]


def long_findings() -> list[Finding]:
    """40 findings of 1,200 characters: 16,000 estimated tokens, twice what the embedding model takes."""
    return [Finding(fact=f"finding {n:02d} " + "x" * 1_189, evidence=["e0001"]) for n in range(40)]


def test_long_handoff_is_embedded_in_pieces_the_model_accepts(store: Scoped, embedder: FakeEmbedder):
    handoff_id = store.publish(record(title="Long", findings=long_findings()), [])
    texts = embedder.texts
    assert len(texts) > 1 and all(estimate_tokens(text) <= EMBEDDING_INPUT_TOKENS for text in texts)
    whole = "\n".join(["Long", "Survive network blips", "Long done. More detail follows.", "Long decision"]
                       + [f.fact for f in long_findings()])
    assert "\n".join(texts) == whole  # every line is embedded once, whole, in order
    assert [r.id for r in store.search("finding 39", None, None)] == [handoff_id]


def test_long_handoff_is_stored_as_the_length_weighted_mean_of_its_pieces(store: Scoped, embedder: FakeEmbedder):
    handoff_id = store.publish(record(title="Long", findings=long_findings()), [])
    texts = list(embedder.texts)
    vectors, total = FakeEmbedder().embed(texts), sum(len(text) for text in texts)
    expected = [sum(vector[i] * len(text) for vector, text in zip(vectors, texts)) / total for i in range(8)]
    assert len({len(text) for text in texts}) > 1  # the pieces differ in length, so the weights matter
    with psycopg.connect(DSN) as db:
        stored = json.loads(db.execute("SELECT embedding::text FROM handoffs WHERE id = %s", (handoff_id,)).fetchone()[0])
    assert stored == pytest.approx(expected, abs=1e-6)


def test_one_line_longer_than_a_piece_is_split_and_none_of_it_dropped(store: Scoped, embedder: FakeEmbedder):
    store.publish(record(summary="z" * 40_000), [])  # no other line of this record holds a "z"
    assert all(estimate_tokens(text) <= EMBEDDING_INPUT_TOKENS for text in embedder.texts)
    assert sum(text.count("z") for text in embedder.texts) == 40_000


def test_summary_line_without_sentence_end_is_first_200_chars(store: Scoped):
    store.publish(record(summary="word " * 60), [])
    assert store.search(None, None, None)[0].summary_line == ("word " * 60).strip()[:200]


@pytest.mark.parametrize(
    ("summary", "line"),
    [
        ("1. Built the relay. 2. Hosted it.", "Built the relay."),
        ("1) Built the relay. Then more.", "Built the relay."),
        ("12.  Built the relay.", "Built the relay."),
        ("- Built the relay. Then more.", "Built the relay."),
        ("* Built the relay!", "Built the relay!"),
        ("\u2022 Built the relay.", "Built the relay."),
        ("\n  1. Built the relay.\n2. Hosted it.", "Built the relay."),
        ("3.5 seconds per call now. Then more.", "3.5 seconds per call now."),  # a number, not a list marker
        ("1.5x faster.", "1.5x faster."),
        ("-v prints more. Then more.", "-v prints more."),  # no space after the dash, so not a marker
    ],
)
def test_summary_line_skips_a_list_marker_at_the_start(store: Scoped, summary: str, line: str):
    store.publish(record(summary=summary), [])
    assert store.search(None, None, None)[0].summary_line == line


def test_summary_line_of_a_list_without_sentence_end_is_first_200_chars_after_the_marker(store: Scoped):
    store.publish(record(summary="1. " + "word " * 60), [])
    assert store.search(None, None, None)[0].summary_line == ("word " * 60).strip()[:200]


def test_older_capture_does_not_replace_a_newer_one(store: Scoped):
    handoff_id = store.publish(record(version=2, title="Newer"), events("e0002"))
    assert store.publish(record(version=1, title="Older"), events("e0001")) == handoff_id
    assert store.get(handoff_id).handoff.title == "Newer"
    assert store.evidence(handoff_id, ["e0001", "e0002"]) == events("e0002")


def test_same_version_republish_replaces(store: Scoped):
    handoff_id = store.publish(record(version=1, title="First try"), [])
    store.publish(record(version=1, title="Retry"), [])
    assert store.get(handoff_id).handoff.title == "Retry"


def test_concurrent_first_publishes_of_one_session_all_succeed(store: Scoped):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    barrier = Barrier(8)

    def publish(version: int) -> str:
        barrier.wait()
        return store.publish(record(version=version, title=f"v{version}"), events(f"e000{version}"))

    with ThreadPoolExecutor(8) as pool:
        ids = list(pool.map(publish, range(1, 9)))
    assert len(set(ids)) == 1
    assert store.get(ids[0]).handoff.title == "v8"
    assert len(store.search(None, None, None)) == 1


# --- teams, members and tokens ---------------------------------------------------

def test_add_member_returns_a_token_that_authenticates(raw: HandoffStore):
    member, token = raw.add_member("alpha", "Ana")
    assert token.startswith("relay_") and len(token) > 40
    assert (member.team, member.name) == ("alpha", "Ana")
    assert raw.authenticate(token) == member


@pytest.mark.parametrize("bad", ["", "relay_", "relay_" + "x" * 43, "not-a-token", "Bearer abc"])
def test_unknown_or_malformed_tokens_do_not_authenticate(raw: HandoffStore, bad: str):
    raw.add_member("alpha", "Ana")
    assert raw.authenticate(bad) is None


def test_token_is_stored_only_as_a_hash(raw: HandoffStore):
    _, token = raw.add_member("alpha", "Ana")
    with psycopg.connect(DSN) as db:
        stored = " ".join(str(v) for row in db.execute("SELECT * FROM members").fetchall() for v in row)
    assert token not in stored and token.removeprefix("relay_") not in stored


def test_removed_member_no_longer_authenticates(raw: HandoffStore):
    _, token = raw.add_member("alpha", "Ana")
    raw.remove_member("alpha", "Ana")
    assert raw.authenticate(token) is None
    with pytest.raises(NotFound, match="no member Ana in team alpha"):
        raw.remove_member("alpha", "Ana")


def test_removing_a_member_keeps_their_handoffs(raw: HandoffStore, store: Scoped):
    handoff_id = store.publish(record(), [])
    teammate = Scoped(raw, raw.add_member("alpha", "Cy")[0])
    raw.remove_member("alpha", "Ana")
    assert teammate.get(handoff_id) == record()


def test_rotate_token_invalidates_the_old_one(raw: HandoffStore):
    member, old = raw.add_member("alpha", "Ana")
    new = raw.rotate_token("alpha", "Ana")
    assert new != old and raw.authenticate(old) is None
    assert raw.authenticate(new) == member


def test_names_are_unique_within_a_team(raw: HandoffStore):
    raw.add_member("alpha", "Ana")
    raw.add_member("beta", "Ana")
    with pytest.raises(NameTaken, match="Ana is already a member of alpha"):
        raw.add_member("alpha", "Ana")
    with pytest.raises(NameTaken, match="team alpha already exists"):
        raw.create_team("alpha")
    with pytest.raises(NotFound, match="no team gamma"):
        raw.add_member("gamma", "Ana")


def test_list_members(raw: HandoffStore):
    raw.add_member("alpha", "Ana"); raw.add_member("alpha", "Cy"); raw.add_member("beta", "Bo")
    assert [(m.team, m.name) for m in raw.list_members()] == [("alpha", "Ana"), ("alpha", "Cy"), ("beta", "Bo")]
    assert [m.name for m in raw.list_members("beta")] == ["Bo"]


def test_search_get_and_evidence_see_only_the_callers_team(store: Scoped, other: Scoped):
    mine = store.publish(record("s1", title="Alpha work"), events("e0001"))
    theirs = other.publish(record("s2", title="Beta work"), events("e0001"))
    assert [r.id for r in store.search(None, None, None)] == [mine]
    assert [r.id for r in other.search("Alpha work", None, None)] == [theirs]
    assert store.get(mine).handoff.title == "Alpha work"
    assert other.evidence(theirs, ["e0001"]) == events("e0001")


def test_other_teams_handoff_is_not_found(store: Scoped, other: Scoped):
    mine = store.publish(record(), events("e0001"))
    with pytest.raises(NotFound):
        other.get(mine)
    with pytest.raises(NotFound):
        other.evidence(mine, ["e0001"])
    with pytest.raises(NotFound):
        other.unpublish("codex", "s1", "relay-a")
    assert store.get(mine) == record()


def test_same_session_id_in_two_teams_are_separate_handoffs(store: Scoped, other: Scoped):
    mine = store.publish(record("s1", owner="relay-a", title="Alpha"), [])
    theirs = other.publish(record("s1", owner="relay-b", title="Beta"), [])
    assert mine != theirs
    assert (store.get(mine).handoff.title, other.get(theirs).handoff.title) == ("Alpha", "Beta")


def test_teammates_share_handoffs_but_not_ownership(raw: HandoffStore, store: Scoped):
    teammate = Scoped(raw, raw.add_member("alpha", "Cy")[0])
    handoff_id = store.publish(record(owner="relay-a"), [])
    assert teammate.get(handoff_id) == record()
    with pytest.raises(NotOwner):
        teammate.publish(record(owner="relay-c", title="Theirs"), [])


def test_handoffs_without_a_team_are_invisible(raw: HandoffStore, store: Scoped):
    handoff_id = store.publish(record(), [])
    with psycopg.connect(DSN, autocommit=True) as db:
        db.execute("UPDATE handoffs SET team_id = NULL")  # as left by a pre-teams database
    assert store.search(None, None, None) == []
    with pytest.raises(NotFound):
        store.get(handoff_id)


def test_init_schema_upgrades_a_pre_teams_database(embedder: FakeEmbedder, test_database: str):
    with psycopg.connect(DSN, autocommit=True) as db:
        db.execute("DROP TABLE IF EXISTS evidence_events, handoff_files, handoffs, members, teams CASCADE")
        db.execute("""CREATE TABLE handoffs (id uuid PRIMARY KEY, tool text NOT NULL, session_id text NOT NULL,
                      owner_relay_id text NOT NULL, capture_version integer NOT NULL, repo_remote text, author text,
                      captured_at timestamptz NOT NULL, record jsonb NOT NULL, embedding vector(8) NOT NULL,
                      UNIQUE (tool, session_id))""")
    upgraded = HandoffStore(DSN, embedder)
    upgraded.init_schema()
    upgraded.init_schema()  # running it twice is safe
    upgraded.create_team("alpha")
    a, b = (Scoped(upgraded, upgraded.add_member("alpha", n)[0]) for n in ("Ana", "Cy"))
    upgraded.create_team("beta")
    c = Scoped(upgraded, upgraded.add_member("beta", "Bo")[0])
    assert a.publish(record("s1"), []) != c.publish(record("s1", owner="relay-b"), [])
    assert len(b.search(None, None, None)) == 1


def test_publish_by_a_member_removed_mid_request_is_not_found(raw: HandoffStore, store: Scoped):
    raw.remove_member("alpha", "Ana")  # after the token check, before the publish
    with pytest.raises(NotFound, match="Ana is no longer a member of team alpha"):
        store.publish(record(), [])
