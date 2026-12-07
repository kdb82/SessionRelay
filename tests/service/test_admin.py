import os

import psycopg
import pytest

from relay.service import admin
from relay.service.admin import main
from relay.service.store import HandoffStore, Member, NameTaken, NotFound
from tests.fakes import FakeEmbedder

TOKEN = "relay_" + "d4" * 21
NEW_TOKEN = "relay_" + "e5" * 21


class StubStore:
    """Teams and members kept in a dict, with the store's own errors."""

    def __init__(self):
        self.teams: dict[str, list[str]] = {}

    def create_team(self, name):
        if name in self.teams:
            raise NameTaken(f"team {name} already exists")
        self.teams[name] = []
        return "t-" + name

    def _members(self, team):
        if team not in self.teams:
            raise NotFound(f"no team {team}")
        return self.teams[team]

    def add_member(self, team, name):
        if name in self._members(team):
            raise NameTaken(f"{name} is already a member of {team}")
        self.teams[team].append(name)
        return Member(id="m-" + name, team_id="t-" + team, team=team, name=name), TOKEN

    def remove_member(self, team, name):
        if name not in self._members(team):
            raise NotFound(f"no member {name} in team {team}")
        self.teams[team].remove(name)

    def rotate_token(self, team, name):
        if name not in self._members(team):
            raise NotFound(f"no member {name} in team {team}")
        return NEW_TOKEN

    def list_members(self, team=None):
        if team is not None:
            self._members(team)
        return [Member(id="m-" + n, team_id="t-" + t, team=t, name=n)
                for t, names in sorted(self.teams.items()) if team in (None, t) for n in sorted(names)]


@pytest.fixture
def store() -> StubStore:
    stub = StubStore()
    stub.create_team("alpha")
    return stub


def run(capsys, store, *argv: str) -> tuple[int, str, str]:
    code = main(list(argv), store=store)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_create_team(capsys, store):
    assert run(capsys, store, "create-team", "beta") == (0, "Created team beta.\n", "")
    assert "beta" in store.teams


def test_add_member_prints_the_token_once(capsys, store):
    code, out, err = run(capsys, store, "add-member", "alpha", "Ana")
    assert (code, err) == (0, "")
    assert out == (
        "Added Ana to team alpha.\n"
        "Their token, shown only this once:\n\n"
        f"    {TOKEN}\n\n"
        "They set it in their environment as RELAY_TOKEN.\n"
    )
    assert store.teams["alpha"] == ["Ana"]


def test_remove_member(capsys, store):
    store.add_member("alpha", "Ana")
    code, out, _ = run(capsys, store, "remove-member", "alpha", "Ana")
    assert code == 0
    assert out == "Removed Ana from team alpha. Their token no longer works; their handoffs stay with the team.\n"
    assert store.teams["alpha"] == []


def test_rotate_token_prints_the_new_token(capsys, store):
    store.add_member("alpha", "Ana")
    code, out, _ = run(capsys, store, "rotate-token", "alpha", "Ana")
    assert code == 0
    assert NEW_TOKEN in out and "old token no longer works" in out and "shown only this once" in out


def test_list_members_never_prints_tokens(capsys, store):
    store.create_team("beta")
    for team, name in (("alpha", "Ana"), ("alpha", "Cy"), ("beta", "Bo")):
        store.add_member(team, name)
    assert run(capsys, store, "list-members") == (0, "alpha  Ana\nalpha  Cy\nbeta   Bo\n", "")
    assert run(capsys, store, "list-members", "beta") == (0, "beta  Bo\n", "")
    assert "relay_" not in run(capsys, store, "list-members")[1]


def test_list_members_when_there_are_none(capsys, store):
    assert run(capsys, store, "list-members") == (0, "No members yet. Add one with: relay-admin add-member <team> <name>\n", "")


@pytest.mark.parametrize("argv, message", [
    (("add-member", "gamma", "Ana"), "relay-admin: no team gamma\n"),
    (("create-team", "alpha"), "relay-admin: team alpha already exists\n"),
    (("remove-member", "alpha", "Nobody"), "relay-admin: no member Nobody in team alpha\n"),
    (("rotate-token", "alpha", "Nobody"), "relay-admin: no member Nobody in team alpha\n"),
    (("list-members", "gamma"), "relay-admin: no team gamma\n"),
])
def test_known_problems_are_one_readable_line(capsys, store, argv, message):
    assert run(capsys, store, *argv) == (1, "", message)


def test_missing_database_url_is_a_readable_error(capsys, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert run(capsys, None, "list-members") == (1, "", "relay-admin: DATABASE_URL is not set\n")


def test_database_problem_is_a_readable_error(capsys):
    class Broken(StubStore):
        def list_members(self, team=None):
            raise psycopg.OperationalError("connection refused: password=" + "hunter" + "2" * 4)

    code, out, err = run(capsys, Broken(), "list-members")
    assert (code, out) == (1, "")
    assert err == "relay-admin: database problem (OperationalError). Is the service's database running and set up?\n"


def test_main_builds_the_store_from_database_url_without_an_embedder(capsys, monkeypatch):
    built: dict = {}

    def fake_store(dsn, embedder):
        built.update(dsn=dsn, embedder=embedder)
        return StubStore()

    monkeypatch.setenv("DATABASE_URL", "postgresql://db/relay")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(admin, "HandoffStore", fake_store)
    assert main(["create-team", "alpha"]) == 0
    assert built == {"dsn": "postgresql://db/relay", "embedder": None}


@pytest.mark.db
def test_against_the_real_store(capsys):
    dsn = os.environ.get("RELAY_TEST_DATABASE_URL", "postgresql://relay:relay@localhost:5432/relay_test")
    with psycopg.connect(dsn, autocommit=True) as db:
        db.execute("DROP TABLE IF EXISTS evidence_events, handoff_files, handoffs, members, teams CASCADE")
    real = HandoffStore(dsn, FakeEmbedder())
    real.init_schema()
    assert main(["create-team", "alpha"], store=real) == 0
    assert main(["add-member", "alpha", "Ana"], store=real) == 0
    token = next(line.strip() for line in capsys.readouterr().out.splitlines() if line.strip().startswith("relay_"))
    assert real.authenticate(token).name == "Ana"
    assert main(["remove-member", "alpha", "Ana"], store=real) == 0
    assert real.authenticate(token) is None
