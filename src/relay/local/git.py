"""Every git command the local relay runs.

Three things are needed from git:
  - read_repo: where a session happened (remote, branch, commit, root, author)
  - normalize_remote: a remote URL in one comparable form, never with credentials
  - changed_since: how many of a handoff's files changed since it was captured

Failures never raise: outside a repo, or when git can't answer, the value is None.
"""

import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import BaseModel

from relay.common.models import RepoInfo

# "git@github.com:owner/name.git" (scp-style: user@host:path, no scheme)
_SCP_STYLE = re.compile(r"^(?:[^@/]+@)?(?P<host>[^:/]+):(?P<path>.+)$")


class RepoSnapshot(BaseModel):
    info: RepoInfo
    root: Path | None  # local only: never published
    author: str | None  # git user.name


def read_repo(cwd: Path) -> RepoSnapshot:
    now = datetime.now(UTC)
    root = _git(cwd, "rev-parse", "--show-toplevel")
    if root is None:
        info = RepoInfo(remote=None, branch=None, commit=None, captured_at=now)
        return RepoSnapshot(info=info, root=None, author=None)

    branch = _git(cwd, "rev-parse", "--abbrev-ref", "HEAD")
    remote_url = _git(cwd, "remote", "get-url", "origin")
    info = RepoInfo(
        remote=normalize_remote(remote_url) if remote_url else None,
        branch=None if branch in (None, "HEAD") else branch,  # "HEAD" means detached
        commit=_git(cwd, "rev-parse", "--verify", "--quiet", "HEAD"),
        captured_at=now,
    )
    return RepoSnapshot(info=info, root=Path(root).resolve(), author=_git(cwd, "config", "user.name"))


def normalize_remote(url: str) -> str:
    """Reduce any remote URL to "host/owner/name": no scheme, user, password, port or ".git"."""
    url = url.strip()
    if "://" in url:
        parts = urlsplit(url)
        host = parts.hostname or ""  # .hostname drops "user:password@" and ":port"
        path = parts.path
    elif match := _SCP_STYLE.match(url):
        host, path = match["host"], match["path"]
    else:
        host, path = "", url  # a local path used as a remote

    path = path.strip("/")
    path = path.removesuffix(".git")
    return f"{host.lower()}/{path}" if host else path


def changed_since(cwd: Path, remote: str | None, commit: str | None, paths: list[str]) -> int | None:
    """Count how many of `paths` (relative to the repo root) differ from `commit`,
    including uncommitted changes. None when this isn't the same repo or the
    commit isn't in it.
    """
    if commit is None:
        return None
    snapshot = read_repo(cwd)
    if snapshot.root is None:
        return None
    if remote is not None and snapshot.info.remote != remote:
        return None
    if _git(cwd, "cat-file", "-e", f"{commit}^{{commit}}") is None:
        return None
    if not paths:
        return 0

    changed = _git(snapshot.root, "diff", "--name-only", commit, "--", *paths)
    if changed is None:
        return None
    return len({line for line in changed.splitlines() if line} & set(paths))


def _git(cwd: Path, *args: str) -> str | None:
    """Run one git command. Returns stripped stdout, or None if git failed."""
    try:
        result = subprocess.run(
            ["git", "-C", str(cwd), *args],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()
