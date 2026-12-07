"""deploy/auto-update.sh, run for real against a temporary git repository. Docker Compose, the
health check and the timer installer are replaced by small stand-ins that record what happened."""

import os
import subprocess
from pathlib import Path

import pytest

from tests.conftest import git

SCRIPT = Path(__file__).resolve().parents[2] / "deploy" / "auto-update.sh"


class Server:
    def __init__(self, tmp: Path, make_repo):
        self.tmp = tmp
        self.origin = make_repo(tmp / "origin")
        git(self.origin, "branch", "deploy")
        self.app = tmp / "app"
        git(tmp, "clone", "-q", "--depth", "1", "--branch", "deploy", f"file://{self.origin}", str(self.app))
        self.state = tmp / "state"
        self.state.mkdir()
        self.compose_log = tmp / "compose.log"
        self.unhealthy = tmp / "unhealthy-commits"
        self.unhealthy.write_text("")
        compose = tmp / "compose-stub"
        compose.write_text(f'#!/bin/sh\necho "$* @$(git -C {self.app} rev-parse HEAD)" >> {self.compose_log}\n')
        compose.chmod(0o755)
        health = tmp / "health-stub"
        health.write_text(f'#!/bin/sh\n! grep -q "$(git -C {self.app} rev-parse HEAD)" {self.unhealthy}\n')
        health.chmod(0o755)
        timer = tmp / "timer-stub"
        timer.write_text(f"#!/bin/sh\necho installed >> {tmp / 'timer.log'}\n")
        timer.chmod(0o755)
        self.env = {**os.environ, "RELAY_APP_DIR": str(self.app), "RELAY_STATE_DIR": str(self.state),
                    "RELAY_LOCK_DIR": str(tmp / "lock"), "RELAY_COMPOSE": str(compose),
                    "RELAY_HEALTH_CMD": str(health), "RELAY_INSTALL_TIMER": str(timer)}

    def run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(SCRIPT), *args], env=self.env, capture_output=True, text=True)

    def push(self, text: str, branch: str = "deploy") -> str:
        """A new commit on the origin's branch; returns its hash."""
        git(self.origin, "checkout", "-q", branch)
        (self.origin / "a.py").write_text(text)
        git(self.origin, "commit", "-q", "-am", text)
        commit = git(self.origin, "rev-parse", "HEAD")
        git(self.origin, "checkout", "-q", "main")
        return commit

    def deploys(self) -> list[str]:
        return self.compose_log.read_text().splitlines() if self.compose_log.exists() else []

    def marker(self, name: str) -> str | None:
        path = self.state / name
        return path.read_text().strip() if path.exists() else None

    def head(self) -> str:
        return git(self.app, "rev-parse", "HEAD")


@pytest.fixture
def server(tmp_path: Path, make_repo) -> Server:
    return Server(tmp_path, make_repo)


def test_first_run_deploys_and_records_the_commit(server: Server):
    result = server.run()
    assert result.returncode == 0, result.stderr
    assert server.deploys() == [f"up -d --build @{server.head()}"]
    assert server.marker("deployed-commit") == server.head()
    assert (server.tmp / "timer.log").read_text() == "installed\n"


def test_nothing_new_does_nothing(server: Server):
    server.run()
    result = server.run()
    assert result.returncode == 0 and len(server.deploys()) == 1


def test_new_commit_on_the_deploy_branch_is_deployed(server: Server):
    server.run()
    commit = server.push("a = 2\n")
    assert server.run().returncode == 0
    assert server.deploys()[-1] == f"up -d --build @{commit}"
    assert (server.head(), server.marker("deployed-commit")) == (commit, commit)


def test_commit_on_another_branch_is_ignored(server: Server):
    server.run()
    server.push("a = 9\n", branch="main")
    server.run()
    assert len(server.deploys()) == 1


def test_unhealthy_commit_is_rolled_back_and_not_retried(server: Server):
    server.run()
    good = server.head()
    bad = server.push("a = broken\n")
    server.unhealthy.write_text(bad + "\n")

    result = server.run()
    assert result.returncode == 1
    assert server.deploys()[-2:] == [f"up -d --build @{bad}", f"up -d --build @{good}"]
    assert (server.head(), server.marker("deployed-commit"), server.marker("failed-commit")) == (good, good, bad)
    assert "rolled back" in result.stdout + result.stderr

    again = server.run()   # the same bad commit is still the newest: leave it alone
    assert again.returncode == 0 and len(server.deploys()) == 3

    fixed = server.push("a = 3\n")
    assert server.run().returncode == 0
    assert (server.head(), server.marker("deployed-commit"), server.marker("failed-commit")) == (fixed, fixed, None)


def test_force_redeploys_the_same_commit(server: Server):
    server.run()
    assert server.run("--force").returncode == 0
    assert len(server.deploys()) == 2


def test_force_with_a_ref_deploys_that_branch(server: Server):
    server.run()
    commit = server.push("a = 7\n", branch="main")
    assert server.run("--force", "main").returncode == 0
    assert server.head() == commit


def test_a_running_deploy_is_not_joined(server: Server):
    (server.tmp / "lock").mkdir()
    result = server.run()
    assert result.returncode == 0 and server.deploys() == []
    assert "already running" in result.stdout + result.stderr


def test_lock_is_released_after_a_run(server: Server):
    server.run()
    assert not (server.tmp / "lock").exists()


def test_a_lock_left_by_a_killed_deploy_is_cleared_after_30_minutes(server: Server):
    lock = server.tmp / "lock"
    lock.mkdir()
    an_hour_ago = lock.stat().st_mtime - 3600
    os.utime(lock, (an_hour_ago, an_hour_ago))
    result = server.run()
    assert result.returncode == 0 and len(server.deploys()) == 1
    assert "stale" in result.stdout + result.stderr
