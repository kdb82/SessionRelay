"""Running a capture in the background (spec §7, plan Task 16).

start_capture   records a "running" capture and starts `python -m relay.local.capture <id>`
                as a detached process, so the MCP tool or hook returns at once.
run_capture     what that process does: read the transcript, run the pipeline, then publish
                or keep the handoff locally. It continues from the session's last capture
                when there is one (only the new events are processed), unless full=True. It writes the outcome to the store and never
                raises, because nobody is waiting on it to catch an error.
publish_local   sends a handoff captured with local=True.

Outcomes of run_capture:
  pipeline failure                 -> failed, with the pipeline's reason
  local=True                       -> done; record and evidence kept locally
  local=False, publish succeeds    -> done, with the handoff ID
  local=False, publish fails       -> failed, and the handoff is still kept locally so
                                      relay_publish can retry without capturing again
  anything else                    -> failed, with the error's type and message
"""

import os
import subprocess
import sys
import time
import traceback

from relay.local.adapters.base import get_adapter
from relay.local.config import load_config
from relay.local.distill.base import Distiller
from relay.local.distill.session import make_distiller
from relay.local.jev import TypeSafeJev
from relay.local.judge import Judge
from relay.local.pipeline import CaptureState, Previous, run_pipeline
from relay.local.service_client import ServiceClient, ServiceError
from relay.local.sessions import Session, SessionStore


def start_capture(store: SessionStore, session: Session, *, local: bool, full: bool = False) -> str:
    capture = store.begin_capture(session.session_id, local)
    logs = store.home / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    try:
        with open(logs / f"{capture.id}.log", "a") as log:
            subprocess.Popen(
                [sys.executable, "-m", "relay.local.capture", capture.id, *(["--full"] if full else [])],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "RELAY_HOME": str(store.home)},
                start_new_session=True,  # outlives the hook or server that started it
            )
    except Exception as error:
        store.finish_capture(capture.id, "failed", reason=f"could not start the capture: {_describe(error)}")
    return capture.id


def run_capture(capture_id: str, store: SessionStore, *, judge: Judge, distiller: Distiller,
                client: ServiceClient, full: bool = False) -> None:
    capture = store.get_capture(capture_id)
    if capture is None:
        print(f"no capture {capture_id}", file=sys.stderr)
        return
    try:
        session = store.get(capture.session_id)
        if session is None:
            raise LookupError(f"session {capture.session_id} is not registered")
        started = time.perf_counter()
        captured = get_adapter(session.tool).read(session.transcript_path)
        read_done = time.perf_counter()
        result = run_pipeline(captured, judge, distiller, relay_id=store.relay_id, capture_version=capture.version,
                              previous=None if full else _previous(store, capture.session_id))
        print(f"read {read_done - started:.3f}s, pipeline {time.perf_counter() - read_done:.3f}s", file=sys.stderr)
        if result.record is None:
            store.finish_capture(capture_id, "failed", reason=result.failure)
            return
        print(f"{result.mode} capture: {len(captured.events)} events, {result.record.usage}", file=sys.stderr)
        saved = dict(record=result.record, evidence=result.evidence, state=result.state.model_dump_json())
        if capture.local:
            store.finish_capture(capture_id, "done", **saved)
            return
        publish_started = time.perf_counter()
        try:
            handoff_id = client.publish(result.record, result.evidence)
        except ServiceError as error:
            store.finish_capture(
                capture_id, "failed",
                reason=f"publish failed: {error} (handoff kept locally; run relay_publish to retry)",
                **saved,
            )
            return
        print(f"publish {time.perf_counter() - publish_started:.3f}s", file=sys.stderr)
        store.finish_capture(capture_id, "done", handoff_id=handoff_id, **saved)
    except Exception as error:
        traceback.print_exc()  # goes to <home>/logs/<capture_id>.log
        store.finish_capture(capture_id, "failed", reason=_describe(error))


def publish_local(store: SessionStore, client: ServiceClient, session_id: str) -> str:
    """Publish the newest captured handoff of this session. Raises LookupError or ServiceError.

    Refuses when a newer capture than the stored handoff is running or failed, since
    publishing then would share an older view of the session without saying so.
    """
    local = store.local_handoff(session_id)
    if local is None:
        raise LookupError(f"no captured handoff for session {session_id}; run relay_capture first")
    record, evidence = local
    newest = store.last_capture(session_id)
    if newest is not None and newest.version > record.capture_version:
        state = "is still running" if newest.status == "running" else f"failed: {newest.reason}"
        raise LookupError(
            f"the newest capture of session {session_id} (version {newest.version}) {state}; "
            f"publishing now would share the older version {record.capture_version}. "
            "Wait for it, or run relay_capture again."
        )
    handoff_id = client.publish(record, evidence)
    store.mark_published(session_id, handoff_id)
    return handoff_id


def _previous(store: SessionStore, session_id: str) -> Previous | None:
    """The capture to continue from, or None to start over (none yet, or its checkpoint is unreadable)."""
    saved = store.checkpoint(session_id)
    if saved is None:
        return None
    record, evidence, state = saved
    try:
        return Previous(record=record, evidence=evidence, state=CaptureState.model_validate_json(state))
    except ValueError:
        return None


def main() -> None:
    capture_id = sys.argv[1]
    full = "--full" in sys.argv[2:]
    config = load_config()
    store = SessionStore(config.home)
    try:
        jev_key = os.environ.get("TYPESAFE_API_KEY")
        if not jev_key:
            raise LookupError("TYPESAFE_API_KEY is not set")
        judge = Judge(TypeSafeJev(jev_key, config.jev_model))
        distiller = make_distiller(config)
    except Exception as error:
        store.finish_capture(capture_id, "failed", reason=_describe(error))
        return
    client = ServiceClient(config.service_url, token=os.environ.get("RELAY_TOKEN"))
    run_capture(capture_id, store, judge=judge, distiller=distiller, client=client, full=full)


def _describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"[:1_000]


if __name__ == "__main__":
    main()
