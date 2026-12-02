from datetime import timedelta
from pathlib import Path

import pytest

from relay.local.git import changed_since, normalize_remote, read_repo
from tests.conftest import git

FAKE_TOKEN = "ghp_" + "Ab1" * 6


@pytest.fixture
def repo(tmp_path: Path, make_repo) -> Path:
    return make_repo(tmp_path / "repo")


def test_read_repo_outside_git(tmp_path: Path):
    outside = tmp_path / "plain"
    outside.mkdir()
    snapshot = read_repo(outside)
    assert snapshot.root is None
    assert snapshot.info.commit is None
    assert snapshot.info.remote is None


def test_read_repo(repo: Path):
    git(repo, "remote", "add", "origin", "git@github.com:owner/name.git")
    snapshot = read_repo(repo / ".")
    assert snapshot.root == repo.resolve()
    assert snapshot.info.branch == "main"
    assert snapshot.info.commit == git(repo, "rev-parse", "HEAD")
    assert len(snapshot.info.commit) == 40
    assert snapshot.info.remote == "github.com/owner/name"
    assert snapshot.author == "Test Author"
    assert snapshot.info.captured_at.utcoffset() == timedelta(0)


def test_read_repo_from_subfolder(repo: Path):
    (repo / "sub").mkdir()
    assert read_repo(repo / "sub").root == repo.resolve()


def test_detached_head_has_no_branch(repo: Path):
    git(repo, "checkout", "-q", "--detach")
    assert read_repo(repo).info.branch is None


@pytest.mark.parametrize("url", [
    "git@github.com:o/n.git",
    "https://github.com/o/n.git",
    "https://github.com/o/n",
    "ssh://git@github.com:22/o/n.git",
    "https://GitHub.com/o/n/",
])
def test_normalize_remote_forms(url: str):
    assert normalize_remote(url) == "github.com/o/n"


@pytest.mark.parametrize(("url", "expected"), [
    ("/srv/git/project.git", "srv/git/project"),  # a local path used as a remote
    ("file:///srv/git/project.git", "srv/git/project"),  # a scheme with no host
    ("https://github.com/acme/ProjectX", "github.com/acme/ProjectX"),  # path case and last letter kept
])
def test_normalize_remote_without_a_host_or_suffix(url: str, expected: str):
    assert normalize_remote(url) == expected


def test_remote_credentials_are_stripped(repo: Path):
    url = f"https://user:{FAKE_TOKEN}@github.com/o/n.git"
    assert normalize_remote(url) == "github.com/o/n"
    git(repo, "remote", "add", "origin", url)
    assert FAKE_TOKEN not in read_repo(repo).model_dump_json()


def test_changed_since_counts_changed_paths(repo: Path):
    commit = git(repo, "rev-parse", "HEAD")
    (repo / "a.py").write_text("a = 2\n")
    assert changed_since(repo, None, commit, ["a.py", "b.py"]) == 1


def test_changed_since_counts_committed_changes(repo: Path):
    commit = git(repo, "rev-parse", "HEAD")
    (repo / "b.py").unlink()
    git(repo, "commit", "-qam", "remove b")
    assert changed_since(repo, None, commit, ["a.py", "b.py"]) == 1


def test_changed_since_unknown_commit(repo: Path):
    assert changed_since(repo, None, "f" * 40, ["a.py"]) is None


def test_changed_since_different_repo(repo: Path):
    git(repo, "remote", "add", "origin", "git@github.com:o/n.git")
    commit = git(repo, "rev-parse", "HEAD")
    assert changed_since(repo, "github.com/someone/else", commit, ["a.py"]) is None
    assert changed_since(repo, "github.com/o/n", commit, ["a.py"]) == 0


def test_changed_since_outside_git(tmp_path: Path):
    assert changed_since(tmp_path, None, "f" * 40, ["a.py"]) is None


def test_changed_since_with_no_paths(repo: Path):
    commit = git(repo, "rev-parse", "HEAD")
    (repo / "a.py").write_text("a = 2\n")
    assert changed_since(repo, None, commit, []) == 0
