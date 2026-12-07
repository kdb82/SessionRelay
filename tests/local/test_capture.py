import sys
from pathlib import Path

import pytest

from relay.common.models import Decision
from relay.local import capture
from relay.local.capture import publish_local, run_capture, start_capture
from relay.local.judge import Judge
from relay.local.service_client import ServiceError
from relay.local.sessions import Session, SessionStore
from tests.conftest import FIXTURES, install_fixture
from tests.fakes import FakeDistiller, FakeJev, make_handoff

SID = "11111111-2222-3333-4444-555555555555"
HANDOFF_ID = "99999999-9999-9999-9999-999999999999"


class StubClient:
    """Records what it was asked to publish; fails when given an error."""

    def __init__(self, error: Exception | None = None):
        self.error = error
        self.published: list[tuple] = []

    def publish(self, record, evidence):
        if self.error:
            raise self.error
        self.published.append((record, evidence))
        return HANDOFF_ID


@pytest.fixture
def store(tmp_path: Path) -> SessionStore:
    return SessionStore(tmp_path / "home")


@pytest.fixture
def session(tmp_path: Path, store: SessionStore, make_repo) -> Session:
    repo = make_repo(tmp_path / "repo")
    transcript = install_fixture(FIXTURES / "claude_code" / f"{SID}.jsonl", tmp_path / "t" / f"{SID}.jsonl", repo)
    return store.register("claude_code", SID, transcript, repo)


def judge(answer=None) -> Judge:
    return Judge(FakeJev(answer or (lambda state, qid, q: 0.1 if qid == "replaced" else 0.9)))


def distiller() -> FakeDistiller:
    return FakeDistiller([make_handoff(decisions=[Decision(what="Use backoff", why="Load", evidence=["e0002"])])])


def run(store: SessionStore, session: Session, *, local: bool = False, client=None, **deps) -> str:
    capture_id = store.begin_capture(session.session_id, local).id
    run_capture(capture_id, store, judge=deps.get("judge", judge()), distiller=deps.get("distiller", distiller()),
                client=client or StubClient())
    return capture_id


def test_run_capture_publishes_and_marks_done(store: SessionStore, session: Session):
    client = StubClient()
    run(store, session, client=client)
    last = store.last_capture(SID)
    assert (last.status, last.handoff_id, last.reason) == ("done", HANDOFF_ID, None)
    [(record, evidence)] = client.published
    assert record.owner_relay_id == store.relay_id and record.capture_version == 1
    assert record.source.session_id == SID and evidence


def test_local_capture_does_not_call_service(store: SessionStore, session: Session):
    client = StubClient()
    run(store, session, local=True, client=client)
    assert client.published == []
    last = store.last_capture(SID)
    assert (last.status, last.handoff_id) == ("done", None)
    record, evidence = store.local_handoff(SID)
    assert record.source.session_id == SID and evidence


def test_pipeline_failure_marks_failed_with_reason(store: SessionStore, session: Session):
    run(store, session, judge=judge(lambda state, qid, q: 0.0))
    last = store.last_capture(SID)
    assert (last.status, last.reason) == ("failed", "nothing to hand off")
    assert store.local_handoff(SID) is None


def test_publish_failure_keeps_handoff_locally(store: SessionStore, session: Session):
    run(store, session, client=StubClient(ServiceError("can't reach the shared service at http://x (ConnectError)")))
    last = store.last_capture(SID)
    assert last.status == "failed"
    assert last.reason == ("publish failed: can't reach the shared service at http://x (ConnectError) "
                           "(handoff kept locally; run relay_publish to retry)")
    assert store.local_handoff(SID) is not None


def test_publish_local_sends_and_marks_published(store: SessionStore, session: Session):
    run(store, session, local=True)
    client = StubClient()
    assert publish_local(store, client, SID) == HANDOFF_ID
    [(record, _)] = client.published
    assert record == store.local_handoff(SID)[0]
    assert store.last_capture(SID).handoff_id == HANDOFF_ID


def test_publish_local_without_a_local_handoff_is_an_error(store: SessionStore, session: Session):
    with pytest.raises(LookupError, match=f"no captured handoff for session {SID}; run relay_capture first"):
        publish_local(store, StubClient(), SID)


def test_run_capture_never_raises(store: SessionStore, session: Session):
    class BrokenJudge(Judge):
        def trim(self, events):
            raise RuntimeError("judge exploded")

    run(store, session, judge=BrokenJudge(FakeJev()))
    last = store.last_capture(SID)
    assert (last.status, last.reason) == ("failed", "RuntimeError: judge exploded")


def test_run_capture_of_unknown_capture_does_nothing(store: SessionStore):
    run_capture("nope", store, judge=judge(), distiller=distiller(), client=StubClient())


def test_start_capture_returns_before_capture_finishes(store: SessionStore, session: Session,
                                                       monkeypatch: pytest.MonkeyPatch):
    spawned: list[dict] = []

    def fake_popen(args, **kwargs):
        spawned.append({"args": args, **kwargs})

    monkeypatch.setattr(capture.subprocess, "Popen", fake_popen)
    capture_id = start_capture(store, session, local=True)

    current = store.get_capture(capture_id)
    assert (current.status, current.local, current.session_id) == ("running", True, SID)
    [call] = spawned
    assert call["args"] == [sys.executable, "-m", "relay.local.capture", capture_id]
    assert call["start_new_session"] is True
    assert call["env"]["RELAY_HOME"] == str(store.home)
    assert Path(call["stdout"].name) == store.home / "logs" / f"{capture_id}.log"


def test_start_capture_failure_to_spawn_marks_failed(store: SessionStore, session: Session,
                                                     monkeypatch: pytest.MonkeyPatch):
    def broken_popen(args, **kwargs):
        raise OSError("no such interpreter")

    monkeypatch.setattr(capture.subprocess, "Popen", broken_popen)
    capture_id = start_capture(store, session, local=False)
    current = store.get_capture(capture_id)
    assert (current.status, current.reason) == ("failed", "could not start the capture: OSError: no such interpreter")


def test_main_without_jev_key_marks_failed(store: SessionStore, session: Session, monkeypatch: pytest.MonkeyPatch):
    capture_id = store.begin_capture(SID, False).id
    monkeypatch.setenv("RELAY_HOME", str(store.home))
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["capture", capture_id])
    capture.main()
    current = store.get_capture(capture_id)
    assert (current.status, current.reason) == ("failed", "LookupError: TYPESAFE_API_KEY is not set")


def test_background_process_records_its_outcome(store: SessionStore, session: Session,
                                                monkeypatch: pytest.MonkeyPatch):
    import time

    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)  # so the real process stops before any paid call
    capture_id = start_capture(store, session, local=False)
    deadline = time.monotonic() + 20
    while store.get_capture(capture_id).status == "running" and time.monotonic() < deadline:
        time.sleep(0.1)
    current = store.get_capture(capture_id)
    assert (current.status, current.reason) == ("failed", "LookupError: TYPESAFE_API_KEY is not set")


def test_publish_local_refuses_when_a_newer_capture_failed(store: SessionStore, session: Session):
    run(store, session, local=True)                                    # version 1: a record
    run(store, session, local=True, judge=judge(lambda s, qid, q: 0.0))  # version 2: nothing to hand off
    client = StubClient()
    with pytest.raises(LookupError, match="newest capture of session .* \\(version 2\\) failed: nothing to hand off"):
        publish_local(store, client, SID)
    assert client.published == []


def test_publish_local_refuses_while_a_newer_capture_runs(store: SessionStore, session: Session):
    run(store, session, local=True)
    store.begin_capture(SID, True)  # version 2, still running
    with pytest.raises(LookupError, match="\\(version 2\\) is still running"):
        publish_local(store, StubClient(), SID)


def test_publish_local_retries_a_capture_whose_publish_failed(store: SessionStore, session: Session):
    run(store, session, client=StubClient(ServiceError("service down")))
    assert publish_local(store, StubClient(), SID) == HANDOFF_ID


def test_main_passes_the_member_token_to_the_client(store: SessionStore, session: Session, monkeypatch: pytest.MonkeyPatch):
    built: dict = {}
    token = "relay_" + "c3" * 21
    monkeypatch.setenv("RELAY_HOME", str(store.home))
    monkeypatch.setenv("RELAY_TOKEN", token)
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-" + "k" * 8)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-" + "a1B2" * 12)
    monkeypatch.setattr(sys, "argv", ["capture", "some-capture"])
    monkeypatch.setattr(capture, "ServiceClient", lambda url, **kwargs: built.update(url=url, **kwargs) or "client")
    monkeypatch.setattr(capture, "run_capture", lambda capture_id, store, **deps: built.update(client=deps["client"]))
    capture.main()
    assert (built["token"], built["client"]) == (token, "client")
