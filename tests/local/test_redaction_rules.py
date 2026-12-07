"""Every secret below is fake and built at run time, so no scanner flags this repo."""

import pytest

from relay.local.redaction.rules import Hit, _without_overlaps, find_hits, is_sensitive_path, mask

FAKE = {
    "openai_key": "sk-proj-" + "a1B2c3D4" * 4,
    "anthropic_key": "sk-ant-" + "Zx9Yw8Vu" * 4,
    "aws_access_key": "AKIA" + "ABCD2345EFGH6789",
    "github_token": "ghp_" + "Ab1Cd2Ef3G" * 4,
    "jwt": "eyJ" + "hbGciOiJIUzI1" + ".eyJ" + "zdWIiOiIxMjM0" + "." + "SflKxwRJSMeKKF2Q",
    "private_key": "-----BEGIN RSA PRIVATE KEY-----\n" + "MIIEow" * 10 + "\n-----END RSA PRIVATE KEY-----",
    "stripe_key": "sk_" + "live_" + "4eC39HqLyjWDarjtT1zdp7dc",
}
GIT_HASH = "3f" + "9a1c4e7b2d" * 3 + "5e8f0a1b"
UUID = "550e8400-e29b-41d4-a716-446655440000"
RANDOM = "qX7v" + "Lp2Nw9Rt" * 4


def tokens(text: str, certain: bool | None = None) -> list[tuple[str, str]]:
    return [(h.kind, text[h.start:h.end]) for h in find_hits(text) if certain is None or h.certain == certain]


@pytest.mark.parametrize("kind", sorted(FAKE))
def test_known_formats_are_certain(kind: str):
    text = f"value: {FAKE[kind]} end"
    assert tokens(text) == [(kind, FAKE[kind])]
    assert find_hits(text)[0].certain


def test_connection_string_redacts_only_the_password():
    text = "DATABASE_URL=postgres://user:" + "pw" + "Secret99@db.example.com:5432/app"
    assert tokens(text, certain=True) == [("connection_string", "pwSecret99")]


def test_bearer_token():
    text = "curl -H 'Authorization: Bearer " + "abcDEF123456" * 3 + "'"
    assert tokens(text, certain=True) == [("bearer_token", "abcDEF123456" * 3)]


def test_high_entropy_token_is_uncertain():
    assert tokens(f"token {RANDOM} here") == [("high_entropy", RANDOM)]
    assert not find_hits(f"token {RANDOM} here")[0].certain


def test_password_assignment_is_uncertain():
    hits = find_hits(f'db_password = "{"hunter" + "22" * 4}"')
    assert [(h.kind, h.certain) for h in hits] == [("assigned_secret", False)]


def test_plain_prose_has_no_hits():
    assert find_hits("We decided to retry uploads with exponential backoff after a 503.") == []


def test_file_paths_are_not_hits():
    assert find_hits("edited src/relay/local/adapters/claude_code.py and tests/local/test_2026_x.py") == []


def test_git_hash_and_uuid_are_uncertain_hits():
    assert tokens(f"commit {GIT_HASH} session {UUID}", certain=False) == [
        ("high_entropy", GIT_HASH), ("high_entropy", UUID),
    ]


def test_already_redacted_text_has_no_hits():
    assert find_hits("postgres://user:[REDACTED:connection_string]@db/app and password = [REDACTED:x]") == []


@pytest.mark.parametrize("path", [
    ".env", ".env.local", "config/prod.pem", "/Users/x/.codex/auth.json", "~/.ssh/id_ed25519",
    "deploy/server.key", "/home/x/.aws/config", "credentials.json", ".netrc",
])
def test_sensitive_paths(path: str):
    assert is_sensitive_path(path)


@pytest.mark.parametrize("path", ["README.md", "env.py", "src/environment.ts", "keys.py", "docs/auth.md"])
def test_not_sensitive_paths(path: str):
    assert not is_sensitive_path(path)


def test_mask_reveals_at_most_three_characters():
    assert mask(FAKE["openai_key"]) == f'[{len(FAKE["openai_key"])}-char high-entropy string starting "sk-"]'
    assert mask("abcdefgh") == '[8-char high-entropy string starting "ab"]'


@pytest.mark.parametrize("token", [
    "ExponentialBackoffRetryPolicy",  # letters only: an identifier, not a secret
    "31415926535897932384626",        # digits only: a number, not a secret
    "ab12" * 6,                       # mixed, but a repeating pattern (2 bits per character)
])
def test_tokens_that_are_not_random_are_not_hits(token: str):
    assert find_hits(f"value {token} end") == []


def test_entropy_of_exactly_three_bits_is_a_hit():
    token = "abcd1234" * 3  # 8 symbols used equally often: exactly 3.0 bits per character
    assert tokens(f"value {token} end") == [("high_entropy", token)]


@pytest.mark.parametrize(("last_segment", "is_hit"), [("qX7vLp2Nw9RtKm3", False), ("qX7vLp2Nw9RtKm3Z", True)])
def test_path_rule_needs_every_segment_under_16_chars(last_segment: str, is_hit: bool):
    token = "ab/cd/" + last_segment
    assert tokens(f"see {token} here") == ([("high_entropy", token)] if is_hit else [])


def test_longer_hit_wins_at_the_same_start():
    # The assignment covers the whole value; the entropy token stops at the ".". The
    # shorter one would leave ".x9" of the value unredacted.
    value = RANDOM + ".x9"
    assert tokens(f"password: {value}") == [("assigned_secret", value)]


def test_adjacent_hits_are_both_kept():
    text = FAKE["private_key"] + FAKE["anthropic_key"]
    assert tokens(text) == [("private_key", FAKE["private_key"]), ("anthropic_key", FAKE["anthropic_key"])]


def test_uncertain_hit_ending_where_a_certain_one_starts_is_kept():
    certain = Hit(start=10, end=20, kind="openai_key", certain=True)
    before = Hit(start=0, end=10, kind="high_entropy", certain=False)
    after = Hit(start=20, end=30, kind="high_entropy", certain=False)
    assert _without_overlaps([before, after, certain], "x" * 30) == [before, certain, after]


@pytest.mark.parametrize("path", [
    "'.env'", '".env"', r"C:\proj\.env", r"C:\Users\x\.ssh\config", "/home/x/.docker/config.json", "~/.kube/config",
])
def test_sensitive_paths_in_other_forms(path: str):
    assert is_sensitive_path(path)


def test_empty_path_is_not_sensitive():
    assert not is_sensitive_path("")


def test_tail_of_a_token_past_a_known_format_is_redacted_with_it():
    tail = "+/Zq9xW8vU7tS6rR5qP4oN3mL2"
    text = f"token: {FAKE['openai_key']}{tail} end"
    hits = find_hits(text)
    assert [(h.kind, h.certain, text[h.start:h.end]) for h in hits] == [("openai_key", True, FAKE["openai_key"] + tail)]


@pytest.mark.parametrize("text, value", [
    ("PGPASSWORD=" + "s3cr" + "3t1" + " psql -h db", "s3cr" + "3t1"),
    ("password: " + "hun" + "ter2", "hun" + "ter2"),
    ("token = " + "ab" + "cd", "ab" + "cd"),
])
def test_short_assigned_secrets_are_uncertain_hits(text: str, value: str):
    assert [(h.kind, h.certain, text[h.start:h.end]) for h in find_hits(text)] == [("assigned_secret", False, value)]


def test_name_before_a_key_is_not_redacted_with_it():
    text = f"export OPENAI_API_KEY={FAKE['openai_key']}"
    assert tokens(text) == [("openai_key", FAKE["openai_key"])]


TAIL = "+/Zq9xW8vU7tS6rR5qP4oN3mL2"


def test_random_tail_is_redacted_even_after_a_plain_prefix():
    # One random-token hit covers "OPENAI_API_KEY=<key><tail>": its prefix piece is skipped, its tail kept.
    text = f"export OPENAI_API_KEY={FAKE['openai_key']}{TAIL}"
    assert tokens(text) == [("openai_key", FAKE["openai_key"] + TAIL)]


def test_random_pieces_on_both_sides_of_a_key_are_redacted_with_it():
    prefix = "Zq9xW8vU7tS6rR5qP4oN3mL2+"
    text = f"x {prefix}{FAKE['openai_key']}{TAIL} y"
    assert tokens(text) == [("openai_key", prefix + FAKE["openai_key"] + TAIL)]


def test_each_random_piece_joins_the_key_it_touches():
    prefix = "Zq9xW8vU7tS6rR5qP4oN3mL2+"
    text = f"x {prefix}{FAKE['openai_key']}+{FAKE['github_token']}{TAIL} y"
    assert tokens(text) == [("openai_key", prefix + FAKE["openai_key"]), ("github_token", FAKE["github_token"] + TAIL)]


# --- emails and home folders ---------------------------------------------------

from relay.local.redaction.rules import has_home, hide_home  # noqa: E402

ADDRESS = "jane.doe+work" + "@" + "mail.example.org"


@pytest.mark.parametrize("text", [
    f"contact {ADDRESS} about it",
    f"Author: Jane <{ADDRESS}>",
    f'{{"content": "line one\\n{ADDRESS}"}}',  # after an escaped newline inside JSON
    f"ssh {ADDRESS}:/srv/app",
])
def test_email_addresses_are_certain_hits(text: str):
    assert tokens(text) == [("email", ADDRESS)]
    assert find_hits(text)[0].certain


@pytest.mark.parametrize("text", [
    "git clone git@github.com:owner/name.git",
    "Co-Authored-By: Bot <noreply@anthropic.com>",
    'import pytest\\n\\n@pytest.fixture\\ndef store():',  # an escaped newline before a decorator
    "import pytest\n\n@pytest.mark.parametrize('x', [1])",
    "npm install react@18.3.1 codex@0.130.0 pkg@latest",
    "result = a@b.T",
])
def test_things_that_only_look_like_emails_are_not_hits(text: str):
    assert [kind for kind, _ in tokens(text)] == []


@pytest.mark.parametrize("home, text, hidden", [
    ("/Users/ana", "/Users/ana/Documents/proj/src/a.py", "~/Documents/proj/src/a.py"),
    ("/home/ana", "cd /home/ana/proj && ls", "cd ~/proj && ls"),
    ("/Users/ana", '{"file_path": "/Users/ana/proj/a.py"}', '{"file_path": "~/proj/a.py"}'),
    ("/Users/ana", "file:///Users/ana/x.md and /Users/ana", "file://~/x.md and ~"),
    ("C:\\Users\\ana", "C:\\Users\\ana\\proj\\a.py", "~\\proj\\a.py"),
    ("C:\\Users\\ana", "C:\\\\Users\\\\ana\\\\proj", "~\\\\proj"),  # as written inside JSON
    ("/Users/ana", "~/.claude/projects/-Users-ana-Documents-proj/s.jsonl", "~/.claude/projects/-~-Documents-proj/s.jsonl"),
    ("/Users/ana", "/private/tmp/claude-501/-Users-ana-Documents-proj/x", "/private/tmp/claude-501/-~-Documents-proj/x"),
    ("/Users/ana", "Roles: 4\\n/Users/ana/.vscode/ext", "Roles: 4\\n~/.vscode/ext"),  # after an escaped newline
    ("/Users/ana", "-Users-ana\n-Users-ana-Documents-proj", "-~\n-~-Documents-proj"),  # a folder listing
])
def test_hide_home_replaces_the_home_folder_with_a_tilde(home: str, text: str, hidden: str):
    assert hide_home(text, home) == hidden
    assert has_home(text, home) and not has_home(hidden, home)


@pytest.mark.parametrize("text", [
    "https://example.com/home/dashboard",
    "GET /api/Users/42 returned 200",
    "see docs/home/index.md",
    "the Users table",
    "WORKDIR /home/app",                      # a container's path, not this user's home
    "COPY . /home/node/app",
    "/Users/anabel/proj and /Users/an",       # other names that only start the same
    "tool -home-dir /srv --Users-list",
    "scp x deploy@host:/home/deploy/app",
])
def test_hide_home_leaves_everything_else_alone(text: str):
    assert hide_home(text, "/Users/ana") == text
    assert not has_home(text, "/Users/ana")


def test_hide_home_defaults_to_this_machines_home(monkeypatch):
    monkeypatch.setenv("HOME", "/Users/ana")
    assert hide_home("/Users/ana/proj and /Users/bo/proj") == "~/proj and /Users/bo/proj"


@pytest.mark.parametrize("home", ["/", ""])
def test_hide_home_does_nothing_without_a_real_home(home: str):
    assert hide_home("/usr/bin and /", home) == "/usr/bin and /"
