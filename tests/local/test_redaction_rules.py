"""Every secret below is fake and built at run time, so no scanner flags this repo."""

import pytest

from relay.local.redaction.rules import find_hits, is_sensitive_path, mask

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
    hits = find_hits('db_password = "hunter22hunter"')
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
