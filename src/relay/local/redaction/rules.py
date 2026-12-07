"""How secrets are spotted (spec §5.2, steps 1 to 3). Pure functions, no model calls.

  is_sensitive_path  files whose contents are never shared (.env, keys, credential files)
  find_hits          known secret formats and email addresses (certain), and unknown
                     random-looking tokens (uncertain)
  mask               a description of a token that reveals almost nothing of it
  hide_home          replaces the user's home folder in a path with "~", so no username is shared

Certain hits are always redacted. Uncertain hits go to Jev, which sees only the mask.
"""

import functools
import math
import re
from collections import Counter
from pathlib import Path, PurePosixPath

from pydantic import BaseModel

REDACTED_PREFIX = "[REDACTED:"

_SENSITIVE_NAMES = re.compile(
    r"^(\.env(\..*)?|.*\.(pem|key|p12|pfx|keystore|jks|ppk)|id_(rsa|dsa|ecdsa|ed25519)(\..*)?|"
    r"auth\.json|credentials(\..*)?|\.netrc|\.npmrc|\.pypirc|\.pgpass|secrets?\.(json|ya?ml|toml))$",
    re.IGNORECASE,
)
_SENSITIVE_DIRS = {".ssh", ".aws", ".gnupg"}
_SENSITIVE_SUFFIXES = (".docker/config.json", ".kube/config")

# Known formats, most specific first. A pattern with a group redacts only the group.
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}")),
    ("openai_key", re.compile(r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{20,}")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("aws_secret_key", re.compile(r"(?i)aws_secret_access_key\s*[=:]\s*[\"']?([A-Za-z0-9/+=]{40})")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{22,})")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}")),
    ("stripe_key", re.compile(r"\b(?:sk|rk)_(?:live|test)_[0-9A-Za-z]{16,}")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    ("bearer_token", re.compile(r"(?i)\bbearer\s+([A-Za-z0-9._~+/=-]{20,})")),
    ("connection_string", re.compile(r"\b[a-z][a-z0-9+.\-]*://[^\s:/@]+:([^\s@/]+)@")),
    # A personal detail, not a secret, but never shared either. The local part may not start
    # right after a backslash, except a JSON escape like "\n" before it ("\n@pytest.fixture" is
    # code, not an address); the top-level domain is letters only ("pkg@1.2.3" is a version).
    ("email", re.compile(
        r"(?:(?<![\w.%+\-\\])|(?<=\\[nrt]))"
        r"(?!(?:git|noreply|no-reply)@)[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}\b"
    )),
]

# hide_home's guards: a home path must start where a path can start (not mid-word, but a JSON
# escape such as "\n" may come right before it) and end at a path separator or the end of a word.
_PATH_START = r"(?:(?<![\w.\-])|(?<=\\[nrt]))"
_PATH_END = r"(?=[/\\\"'`\s,;:)\]}>]|$)"

# "password = ..." style assignments. Uncertain: often code, not a value, so Jev decides.
# Short values count too: a 7-character password is still a password.
_ASSIGNMENT = re.compile(
    r"(?i)\b[\w.]*(?:password|passwd|secret|token|api[_-]?key|access[_-]?key|private[_-]?key)\w*"
    r"[\"']?\s*[=:]\s*[\"']?([^\s\"',;)]{4,})"
)

_TOKEN = re.compile(r"[A-Za-z0-9_\-+/=]{20,}")
_MIN_ENTROPY = 3.0  # bits per character


class Hit(BaseModel):
    start: int
    end: int
    kind: str
    certain: bool  # True: a known secret format. False: needs a judgment.


def is_sensitive_path(path: str) -> bool:
    normalized = path.replace("\\", "/").strip().strip("'\"")
    parts = PurePosixPath(normalized).parts
    if not parts:
        return False
    if any(part in _SENSITIVE_DIRS for part in parts[:-1]):
        return True
    if normalized.endswith(_SENSITIVE_SUFFIXES):
        return True
    return bool(_SENSITIVE_NAMES.match(parts[-1]))


def find_hits(text: str) -> list[Hit]:
    """Non-overlapping hits, sorted by position. Text already redacted is never a hit."""
    hits: list[Hit] = []
    for kind, pattern in _PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span(1) if pattern.groups else match.span()
            hits.append(Hit(start=start, end=end, kind=kind, certain=True))
    # "user:password@host" in a URL looks like an email; the connection string is the real match.
    urls = [h for h in hits if h.kind == "connection_string"]
    hits = [h for h in hits if h.kind != "email" or not any(h.start < u.end and u.start < h.end for u in urls)]
    for match in _ASSIGNMENT.finditer(text):
        hits.append(Hit(start=match.start(1), end=match.end(1), kind="assigned_secret", certain=False))
    for match in _TOKEN.finditer(text):
        if _looks_random(match.group()):
            hits.append(Hit(start=match.start(), end=match.end(), kind="high_entropy", certain=False))
    return _without_overlaps([h for h in hits if REDACTED_PREFIX not in text[h.start:h.end]], text)


def hide_home(text: str, home: str | Path | None = None) -> str:
    """Replace this machine's home folder with "~" wherever it starts a path, so no username is
    shared. Only the real home folder is touched: "/home/app" in a Dockerfile stays as written.
    Claude Code's folder names, which spell the path with "-" for "/", become "-~"."""
    for pattern, replacement in _home_patterns(str(Path.home() if home is None else home)):
        text = pattern.sub(replacement, text)
    return text


def has_home(text: str, home: str | Path | None = None) -> bool:
    return hide_home(text, home) != text


@functools.lru_cache(maxsize=8)
def _home_patterns(home: str) -> tuple[tuple[re.Pattern[str], str], ...]:
    home = home.rstrip("/\\")
    if not home:
        return ()
    forms = {home, home.replace("\\", "\\\\")}  # a Windows path is also seen with JSON's doubled backslashes
    patterns = [
        (re.compile(_PATH_START + re.escape(form) + _PATH_END), "~") for form in sorted(forms, key=len, reverse=True)
    ]
    dashed = re.sub(r"[^a-zA-Z0-9]", "-", home)  # "/Users/ana" -> "-Users-ana"
    if dashed.startswith("-"):
        patterns.append((re.compile(r"(?<![^/\\\s\"'`])" + re.escape(dashed) + r"(?=[-/\\\s\"'`]|$)"), "-~"))
    return tuple(patterns)


def mask(token: str) -> str:
    """'[48-char high-entropy string starting "sk-"]', showing at most 3 characters."""
    shown = token[: min(3, len(token) // 4)]
    return f'[{len(token)}-char high-entropy string starting "{shown}"]'


def redaction_marker(kind: str) -> str:
    return f"{REDACTED_PREFIX}{kind}]"


# --- private -------------------------------------------------------------------

def _looks_random(token: str) -> bool:
    if not (any(c.isdigit() for c in token) and any(c.isalpha() for c in token)):
        return False
    segments = token.split("/")
    if len(segments) >= 3 and all(len(s) < 16 for s in segments):
        return False  # a file path, not a secret
    return _entropy(token) >= _MIN_ENTROPY


def _entropy(token: str) -> float:
    counts = Counter(token)
    return -sum(n / len(token) * math.log2(n / len(token)) for n in counts.values())


def _without_overlaps(hits: list[Hit], text: str) -> list[Hit]:
    """Non-overlapping hits. Certain hits win over uncertain ones; then earlier, then longer.

    A hit that partly overlaps the ones already chosen is not simply dropped: each part of it
    left outside them that still looks random is added to the hit it touches, so the tail of a
    token that runs past a known key format is redacted with the key.
    """
    chosen: list[Hit] = []
    for hit in sorted(hits, key=lambda h: (not h.certain, h.start, -(h.end - h.start))):
        overlapping = sorted((c for c in chosen if hit.start < c.end and c.start < hit.end), key=lambda c: c.start)
        if not overlapping:
            chosen.append(hit)
            continue
        for start, end in _uncovered(hit, overlapping):
            if not _looks_random(text[start:end]):
                continue
            neighbor = next(c for c in overlapping if c.end == start or c.start == end)
            grown = neighbor.model_copy(update={"start": min(neighbor.start, start), "end": max(neighbor.end, end)})
            chosen = [grown if c is neighbor else c for c in chosen]
            overlapping = [grown if c is neighbor else c for c in overlapping]
    return sorted(chosen, key=lambda h: h.start)


def _uncovered(hit: Hit, covering: list[Hit]) -> list[tuple[int, int]]:
    """The parts of hit's span outside the (sorted, non-overlapping) covering hits."""
    pieces, position = [], hit.start
    for c in covering:
        if c.start > position:
            pieces.append((position, c.start))
        position = max(position, c.end)
    if position < hit.end:
        pieces.append((position, hit.end))
    return pieces
