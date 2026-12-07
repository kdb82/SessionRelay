"""Running a capture in the background (spec §7, plan Task 16).

start_capture   records a "running" capture and starts `python -m relay.local.capture <id>`
                as a detached process, so the MCP tool or hook returns at once.
run_capture     what that process does: read the transcript, run the pipeline, then publish
                or keep the handoff locally. It writes the outcome to the store and never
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
import traceback

from relay.local.adapters.base import get_adapter
from relay.local.config import load_config
from relay.local.distill.base import Distiller
from relay.local.distill.session import make_distiller
from relay.local.jev import TypeSafeJev
from relay.local.judge import Judge
from relay.local.pipeline import run_pipeline
from relay.local.service_client import ServiceClient, ServiceError
from relay.local.sessions import Session, SessionStore


def start_capture(store: SessionStore, session: Session, *, local: bool) -> str:
    capture = store.begin_capture(session.session_id, local)
    logs = store.home / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    try:
        with open(logs / f"{capture.id}.log", "a") as log:
            subprocess.Popen(
                [sys.executable, "-m", "relay.local.capture", capture.id],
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
                client: ServiceClient) -> None:
    capture = store.get_capture(capture_id)
    if capture is None:
        print(f"no capture {capture_id}", file=sys.stderr)
        return
    try:
        session = store.get(capture.session_id)
        if session is None:
            raise LookupError(f"session {capture.session_id} is not registered")
        captured = get_adapter(session.tool).read(session.transcript_path)
        result = run_pipeline(captured, judge, distiller, relay_id=store.relay_id, capture_version=capture.version)
        if result.record is None:
            store.finish_capture(capture_id, "failed", reason=result.failure)
            return
        if capture.local:
            store.finish_capture(capture_id, "done", record=result.record, evidence=result.evidence)
            return
        try:
            handoff_id = client.publish(result.record, result.evidence)
        except ServiceError as error:
            store.finish_capture(
                capture_id, "failed",
                reason=f"publish failed: {error} (handoff kept locally; run relay_publish to retry)",
                record=result.record, evidence=result.evidence,
            )
            return
        store.finish_capture(capture_id, "done", record=result.record, evidence=result.evidence,
                             handoff_id=handoff_id)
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


def main() -> None:
    capture_id = sys.argv[1]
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
    run_capture(capture_id, store, judge=judge, distiller=distiller, client=ServiceClient(config.service_url, token=os.environ.get("RELAY_TOKEN")))


def _describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"[:1_000]


if __name__ == "__main__":
    main()
