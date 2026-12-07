import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from relay.local import parallel

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def one_call_at_a_time(monkeypatch: pytest.MonkeyPatch):
    """Tests read the fakes' requests in order, so calls run one at a time unless a test asks for more."""
    monkeypatch.setattr(parallel, "WORKERS", 1)


@pytest.fixture(autouse=True)
def isolated_git(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch):
    """Keep the developer's own git config (signing, hooks, names) out of every test."""
    empty = tmp_path_factory.mktemp("gitconfig") / "empty.gitconfig"
    empty.write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def make_repo() -> Callable[[Path], Path]:
    """Create a git repo with one commit holding a.py and b.py."""

    def make(path: Path) -> Path:
        path.mkdir(parents=True)
        git(path, "init", "-q", "-b", "main")
        git(path, "config", "user.name", "Test Author")
        git(path, "config", "user.email", "test@example.com")
        (path / "a.py").write_text("a = 1\n")
        (path / "b.py").write_text("b = 1\n")
        git(path, "add", ".")
        git(path, "commit", "-q", "-m", "init")
        return path

    return make


def install_fixture(fixture: Path, destination: Path, cwd: Path) -> Path:
    """Copy a transcript fixture into place, pointing its cwd at a real folder."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(fixture.read_text().replace("__CWD__", str(cwd)))
    return destination
