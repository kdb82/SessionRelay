"""Every secret below is fake and built at run time, so no scanner flags this repo."""

from datetime import UTC, datetime

import pytest

from relay.common.events import Event
from relay.common.models import Decision, Handoff, HandoffRecord, RepoInfo, SourceInfo
from relay.local.jev import JevError
from relay.local.judge import SECRET_CLEAR_BELOW, Judge
from relay.local.redaction import final_scan, redact, redact_record
from relay.local.redaction.rules import mask
from tests.fakes import FakeJev

NOW = datetime(2026, 12, 1, tzinfo=UTC)
KEY = "sk-proj-" + "a1B2c3D4" * 4
UUID = "550e8400-e29b-41d4-a716-446655440000"
RANDOM = "qX7v" + "Lp2Nw9Rt" * 4
PASSWORD = "hun" + "ter2"
COMMIT = "3f" + "9a1c4e7b2d" * 3 + "5e8f0a1b"


def ev(n: int, text: str, kind: str = "assistant_message", **extra) -> Event:
    return Event(id=f"e{n:04d}", kind=kind, timestamp=NOW, text=text, **extra)


def judge(answer=0.9) -> Judge:
    return Judge(FakeJev(answer))


def all_requests(fake: FakeJev) -> str:
    return " ".join(str(state) + " ".join(q.text for q in questions.values()) for state, questions in fake.requests)


def record(summary: str = "Added retry.") -> HandoffRecord:
    return HandoffRecord(
        schema_version=1,
        handoff=Handoff(title="t", goal="g", status="done", summary=summary, decisions=[], dead_ends=[],
                        findings=[], open_tasks=[], next_step=None, open_questions=[], constraints=[],
                        files=[], commands=[], gotchas=[], references=[]),
        unverified=[], claim_confidence={},
        repo=RepoInfo(remote="github.com/o/n", branch="main", commit=COMMIT, captured_at=NOW),
        source=SourceInfo(tool="codex", session_id=UUID, models=[], author=None, started_at=NOW, ended_at=NOW),
        distiller="fake:model", capture_version=1, usage={}, owner_relay_id="r" * 32, diagnostics=[],
    )


def test_sensitive_file_result_is_dropped():
    events = [ev(1, "Read .env", "tool_call", call_id="c1", path=".env"),
              ev(2, "API_KEY=whatever", "tool_result", call_id="c1", path=".env")]
    assert redact(events, judge()).events[1].text == "[REDACTED:sensitive_file]"


def test_cat_env_result_is_dropped():
    events = [ev(1, "exec cat .env", "tool_call", call_id="c1"),
              ev(2, "DEBUG=1\nNAME=app", "tool_result", call_id="c1")]
    result = redact(events, judge()).events
    # The call is dropped too: a command naming a sensitive file can carry its contents.
    assert [e.text for e in result] == ["[REDACTED:sensitive_file]", "[REDACTED:sensitive_file]"]


def test_certain_hit_redacted_without_jev():
    fake = FakeJev(0.0)
    result = redact([ev(1, f"export OPENAI_API_KEY={KEY}")], Judge(fake))
    assert result.events[0].text == "export OPENAI_API_KEY=[REDACTED:openai_key]"
    assert fake.requests == []


def test_cleared_token_survives_and_is_on_clearance_list():
    result = redact([ev(1, f"session {UUID} started")], judge(0.05))
    assert result.events[0].text == f"session {UUID} started"
    assert UUID in result.clearance


def test_unsure_token_is_redacted():
    result = redact([ev(1, f"token {RANDOM} set")], judge(0.5))
    assert result.events[0].text == "token [REDACTED:high_entropy] set"
    assert result.clearance == frozenset()


def test_jev_never_sees_raw_candidate():
    fake = FakeJev(0.05)
    redact([ev(1, f"key {KEY} and token {RANDOM} and id {UUID}"), ev(2, f"again {RANDOM}")], Judge(fake))
    sent = all_requests(fake)
    assert fake.requests
    for raw in (KEY, RANDOM, UUID):
        assert raw not in sent


def test_each_unclear_token_asked_once():
    fake = FakeJev(0.05)
    redact([ev(1, f"id {UUID}"), ev(2, f"same id {UUID}")], Judge(fake))
    assert sum(len(q) for _, q in fake.requests) == 1


def test_jev_failure_redacts_everything_uncertain():
    def fail(state, qid, q):
        raise JevError("down")
    result = redact([ev(1, f"session {UUID}")], Judge(FakeJev(fail)))
    assert result.events[0].text == "session [REDACTED:high_entropy]"


def test_final_scan_passes_cleared_tokens_and_metadata():
    evidence = [ev(1, f"session {UUID} at commit {COMMIT}"), ev(2, f"cleared {RANDOM}")]
    assert final_scan(record(), evidence, frozenset({RANDOM})) == []


def test_final_scan_blocks_new_token():
    reasons = final_scan(record(summary=f"The key is {KEY}"), [], frozenset())
    assert reasons == ["record.handoff.summary: openai_key"]
    assert KEY not in " ".join(reasons)


def test_final_scan_blocks_uncleared_entropy_token():
    assert final_scan(record(summary=f"see {RANDOM}"), [], frozenset()) == ["record.handoff.summary: high_entropy"]


def test_final_scan_checks_evidence_events():
    reasons = final_scan(record(), [ev(7, f"leaked {KEY}")], frozenset())
    assert reasons == ["evidence.e0007.text: openai_key"]


def test_final_scan_accepts_redacted_output():
    events = redact([ev(1, f"postgres://u:{'pw' + 'Secret99'}@db/app key {KEY}")], judge(0.9)).events
    assert final_scan(record(), events, frozenset()) == []


def test_paths_are_redacted_like_text():
    result = redact([ev(1, "edited", "file_edit", path=f"/tmp/{RANDOM}/config.py")], judge(0.9))
    assert RANDOM not in result.events[0].path
    assert final_scan(record(), result.events, result.clearance) == []


class RecordingJudge:
    """Records the masked candidates redact sends; answers every one with `answer`."""

    def __init__(self, answer: float = 0.9):
        self.answer = answer
        self.candidates: list = []

    def secret_probabilities(self, candidates):
        self.candidates += candidates
        return [self.answer] * len(candidates)


def test_file_content_is_dropped_by_its_own_path():
    # The calls name no sensitive file, so only the events' own paths can mark them.
    events = [ev(1, "Read", "tool_call", call_id="c1"),
              ev(2, "API_KEY=whatever", "tool_result", call_id="c1", path=".env"),
              ev(3, "Write API_KEY=whatever", "file_edit", call_id="c2", path=".env")]
    result = redact(events, judge()).events
    assert [e.text for e in result] == ["Read", "[REDACTED:sensitive_file]", "[REDACTED:sensitive_file]"]


def test_only_events_naming_sensitive_files_are_dropped():
    events = [ev(1, "Read .env", "tool_call", call_id="c1", path=".env"),
              ev(2, "Read src/app.py", "tool_call", call_id="c2", path="src/app.py"),
              ev(3, "print('hi')", "tool_result", call_id="c2", path="src/app.py"),
              ev(4, "Edit src/app.py", "file_edit", call_id="c3", path="src/app.py"),
              ev(5, "I will not open .env", "assistant_message")]
    assert [e.text for e in redact(events, judge()).events] == ["[REDACTED:sensitive_file]"] + [
        e.text for e in events[1:]]


def test_result_of_a_patch_that_touched_a_sensitive_file_is_dropped():
    patch = "apply_patch *** Update File: src/app.py\n+x = 1\n*** Update File: .env\n+DEBUG=1"
    events = [ev(1, patch, "file_edit", call_id="c1", path="src/app.py"),
              ev(2, "Success. Updated src/app.py and .env: DEBUG=1", "tool_result", call_id="c1", path="src/app.py")]
    assert redact(events, judge()).events[1].text == "[REDACTED:sensitive_file]"


def test_jev_sees_context_with_every_hit_replaced():
    fake = RecordingJudge()
    redact([ev(1, f"x {KEY} near {RANDOM} y")], fake)
    assert [c.context for c in fake.candidates] == [f"x [REDACTED:openai_key] near {mask(RANDOM)} y"]


def test_context_window_stops_exactly_200_chars_from_the_hit():
    # A hit ending exactly where the window starts, or starting exactly where it ends, is outside it.
    fake = RecordingJudge()
    pad = " " * 200
    redact([ev(1, KEY + pad + RANDOM + pad + KEY)], fake)
    assert [c.context for c in fake.candidates] == [pad + mask(RANDOM) + pad]


def test_hits_after_a_cleared_token_are_still_redacted():
    result = redact([ev(1, f"session {UUID} key {KEY}")], judge(0.05))
    assert result.events[0].text == f"session {UUID} key [REDACTED:openai_key]"


def test_token_at_exactly_the_clear_threshold_is_redacted():
    result = redact([ev(1, f"session {UUID}")], judge(SECRET_CLEAR_BELOW))
    assert result.events[0].text == "session [REDACTED:high_entropy]"
    assert result.clearance == frozenset()


def test_final_scan_names_list_items():
    leaky = record()
    leaky.handoff.decisions = [Decision(what=f"Use {KEY}", why="w", evidence=["e0001"])]
    assert final_scan(leaky, [], frozenset()) == ["record.handoff.decisions[0].what: openai_key"]


def test_final_scan_evidence_paths_add_to_earlier_reasons():
    evidence = [ev(1, f"leaked {KEY}"), ev(2, "edited", "file_edit", path="src/app.py"),
                ev(3, "edited", "file_edit", path=f"{RANDOM}.py")]
    assert final_scan(record(summary=f"key {KEY}"), evidence, frozenset()) == [
        "record.handoff.summary: openai_key", "evidence.e0001.text: openai_key", "evidence.e0003.path: high_entropy",
    ]


def test_final_scan_applies_clearance_to_paths():
    evidence = [ev(1, "edited", "file_edit", path=f"{RANDOM}.py")]
    assert final_scan(record(), evidence, frozenset({RANDOM})) == []


def test_result_is_dropped_when_any_edit_of_its_call_touched_a_sensitive_file():
    # A multi-file patch arrives as one file_edit per file, all with the same call_id.
    env_edit = ev(1, f"apply_patch *** Update File: .env\n+DB_PASSWORD={PASSWORD}", kind="file_edit",
                  call_id="c1", path=".env")
    app_edit = ev(2, "apply_patch *** Update File: src/app.py\n+x = 1", kind="file_edit", call_id="c1",
                  path="src/app.py")
    result = ev(3, "Success. Updated the following files:\nM src/app.py", kind="tool_result", call_id="c1",
                path="src/app.py")
    out = redact([env_edit, app_edit, result], judge(0.05)).events
    assert [e.text for e in out] == ["[REDACTED:sensitive_file]", app_edit.text, "[REDACTED:sensitive_file]"]


def test_call_that_writes_a_sensitive_file_is_dropped():
    call = ev(1, f'Bash {{"command": "cat > .env <<EOF\\nDB_PASSWORD={PASSWORD}\\nEOF"}}', kind="tool_call",
              call_id="c1")
    out = redact([call, ev(2, "done", kind="tool_result", call_id="c1")], judge(0.05)).events
    assert [e.text for e in out] == ["[REDACTED:sensitive_file]", "[REDACTED:sensitive_file]"]


def test_patch_that_renames_a_file_to_a_sensitive_name_is_dropped():
    edit = ev(1, f"exec *** Update File: config.example\n*** Move to: .env\n+DB_PASSWORD={PASSWORD}",
              kind="file_edit", call_id="c1", path="config.example")
    assert redact([edit], judge(0.05)).events[0].text == "[REDACTED:sensitive_file]"


def test_search_result_lines_from_sensitive_files_are_dropped():
    call = ev(1, 'Grep {"pattern": "PASSWORD", "output_mode": "content"}', kind="tool_call", call_id="c1")
    result = ev(2, f"src/db.py:12:password = os.environ['DB_PASSWORD']\n.env:3:DB_PASSWORD={PASSWORD}\n"
                   f"config/.env.local:1:API_TOKEN={PASSWORD}", kind="tool_result", call_id="c1")
    out = redact([call, result], judge(0.05)).events
    assert out[0].text == call.text
    assert out[1].text == ("src/db.py:12:password = os.environ['DB_PASSWORD']\n"
                           "[REDACTED:sensitive_file]\n[REDACTED:sensitive_file]")


ADDRESS = "jane.doe" + "@" + "mail.example.org"


@pytest.fixture
def home_is_ana(monkeypatch):
    monkeypatch.setenv("HOME", "/Users/ana")


def test_home_folders_are_hidden_in_text_and_paths(home_is_ana):
    event = ev(1, "Edit /Users/ana/proj/src/a.py done", kind="file_edit", path="/Users/ana/proj/src/a.py")
    out = redact([event], judge()).events[0]
    assert (out.text, out.path) == ("Edit ~/proj/src/a.py done", "~/proj/src/a.py")


def test_email_addresses_are_redacted_without_jev():
    fake = FakeJev(0.0)
    out = redact([ev(1, f"git config user.email {ADDRESS}")], Judge(fake)).events[0]
    assert out.text == "git config user.email [REDACTED:email]"
    assert fake.requests == []


def test_final_scan_blocks_home_paths_and_emails(home_is_ana):
    assert final_scan(record("Edited /Users/ana/proj/a.py."), [], frozenset()) == ["record.handoff.summary: home_path"]
    assert final_scan(record(f"Ask {ADDRESS}."), [], frozenset()) == ["record.handoff.summary: email"]
    evidence = [ev(1, "ok", kind="tool_result", path="/Users/ana/a.py")]
    assert final_scan(record(), evidence, frozenset()) == [f"evidence.e0001.path: home_path"]


def test_container_paths_in_code_are_not_rewritten(home_is_ana):
    edit = ev(1, 'Write {"content": "FROM node\\nWORKDIR /home/app\\nCOPY . /home/node/app"}', kind="file_edit", path="Dockerfile")
    assert redact([edit], judge()).events[0].text == edit.text


# --- reusing earlier verdicts (plan D18, D19) --------------------------------------

OTHER_RANDOM = "Zk3w" + "Hq8Ty5Vb" * 4


def test_verdicts_come_back_keyed_by_hash_never_by_token():
    result = redact([ev(1, f"id {RANDOM} and {OTHER_RANDOM}")],
                    Judge(FakeJev(lambda state, qid, q: 0.05 if qid == "c0" else 0.9)))
    assert sorted(result.verdicts.values()) == [False, True]
    assert all(len(key) == 64 and key not in (RANDOM, OTHER_RANDOM) for key in result.verdicts)
    assert RANDOM not in str(result.verdicts) and OTHER_RANDOM not in str(result.verdicts)


def test_known_verdicts_are_not_asked_again():
    events = [ev(1, f"id {RANDOM} and {OTHER_RANDOM}")]
    first = redact(events, Judge(FakeJev(lambda state, qid, q: 0.05 if qid == "c0" else 0.9)))
    again = FakeJev(0.9)
    second = redact(events, Judge(again), known=first.verdicts)
    assert again.requests == []
    assert (second.events, second.clearance, second.verdicts) == (first.events, first.clearance, first.verdicts)


def test_only_tokens_without_a_verdict_are_asked():
    first = redact([ev(1, f"id {RANDOM}")], judge(0.05))
    fake = FakeJev(0.9)
    second = redact([ev(1, f"id {RANDOM}"), ev(2, f"key {OTHER_RANDOM}")], Judge(fake), known=first.verdicts)
    [(_, questions)] = fake.requests
    assert len(questions) == 1
    assert [e.text for e in second.events] == [f"id {RANDOM}", "key [REDACTED:high_entropy]"]
    assert second.clearance == frozenset({RANDOM}) and len(second.verdicts) == 2


def test_jev_failure_records_no_verdicts():
    def fail(state, qid, q):
        raise JevError("down")

    result = redact([ev(1, f"id {RANDOM}")], Judge(FakeJev(fail)))
    assert result.verdicts == {} and RANDOM not in result.events[0].text


# --- redact_record: unclear values the distiller wrote into the handoff --------------------

# A path the distiller put together from pieces that were harmless one by one.
JOINED_PATH = "tests/fixtures/claude_code/" + "-".join(["11111111", "2222", "3333", "4444", "555555555555"]) + ".jsonl"


def test_redact_record_replaces_an_unclear_value_and_names_its_field():
    cleaned, fields = redact_record(record(summary=f"see {RANDOM} for details"), frozenset())
    assert cleaned.handoff.summary == "see [REDACTED:high_entropy] for details"
    assert fields == ["record.handoff.summary"]
    assert final_scan(cleaned, [], frozenset()) == []


def test_redact_record_keeps_what_jev_cleared_and_what_code_wrote():
    original = record(summary=f"session {RANDOM}")
    cleaned, fields = redact_record(original, frozenset({RANDOM}))
    assert (cleaned, fields) == (original, [])  # the commit, session ID and relay ID stay too


def test_redact_record_leaves_a_known_secret_format_for_the_final_scan_to_block():
    cleaned, fields = redact_record(record(summary=f"key {KEY} near {RANDOM}"), frozenset())
    assert cleaned.handoff.summary == f"key {KEY} near [REDACTED:high_entropy]"
    assert fields == ["record.handoff.summary"]
    assert final_scan(cleaned, [], frozenset()) == ["record.handoff.summary: openai_key"]


def test_redact_record_reaches_list_items_and_names_each_field_once():
    from relay.common.models import FileTouched

    original = record(summary=f"{RANDOM} and again {RANDOM}")
    files = [FileTouched(path="src/a.py", change="edited", role="r"), FileTouched(path=f"logs/{RANDOM}.json", change="created", role="r")]
    original = original.model_copy(update={"handoff": original.handoff.model_copy(update={"files": files})})
    cleaned, fields = redact_record(original, frozenset())
    assert [f.path for f in cleaned.handoff.files] == ["src/a.py", "logs/[REDACTED:high_entropy].json"]
    assert cleaned.handoff.summary == "[REDACTED:high_entropy] and again [REDACTED:high_entropy]"
    assert fields == ["record.handoff.summary", "record.handoff.files[1].path"]


def test_redact_record_replaces_an_assigned_value():
    cleaned, fields = redact_record(record(summary=f"set password = {PASSWORD} in the config"), frozenset())
    assert cleaned.handoff.summary == "set password = [REDACTED:assigned_secret] in the config"
    assert fields == ["record.handoff.summary"]


# --- a file path in the handoff is judged one folder or file name at a time (plan D27) ------

def with_file(path: str, summary: str = "Done."):
    from relay.common.models import FileTouched

    original = record(summary=summary)
    files = [FileTouched(path=path, change="created", role="r")]
    return original.model_copy(update={"handoff": original.handoff.model_copy(update={"files": files})})


def test_file_path_made_of_harmless_names_is_published_whole():
    original = with_file(JOINED_PATH)  # as one token it looks random; no name in it does
    assert redact_record(original, frozenset()) == (original, [])
    assert final_scan(original, [], frozenset()) == []


def test_only_the_unclear_name_in_a_file_path_is_redacted():
    original = with_file(f"logs/runs/{RANDOM}.json")
    assert final_scan(original, [], frozenset()) == ["record.handoff.files[0].path: high_entropy"]
    cleaned, fields = redact_record(original, frozenset())
    assert cleaned.handoff.files[0].path == "logs/runs/[REDACTED:high_entropy].json"
    assert fields == ["record.handoff.files[0].path"]
    assert final_scan(cleaned, [], frozenset()) == []


def test_name_from_a_path_jev_cleared_is_clear_in_another_file_path():
    cleared = frozenset({f"sessions/2026/{RANDOM}"})  # Jev cleared the whole path it saw in the session
    original = with_file(f"tests/fixtures/{RANDOM}.jsonl")
    assert redact_record(original, cleared) == (original, [])
    assert final_scan(original, [], cleared) == []


def test_name_from_a_cleared_path_is_not_clear_outside_a_file_path():
    cleared = frozenset({f"sessions/2026/{RANDOM}"})
    original = record(summary=f"see {RANDOM}")
    assert final_scan(original, [], cleared) == ["record.handoff.summary: high_entropy"]
    assert redact_record(original, cleared)[0].handoff.summary == "see [REDACTED:high_entropy]"


def test_path_in_ordinary_text_is_still_judged_as_one_token():
    cleaned, fields = redact_record(with_file("src/a.py", summary=f"see {JOINED_PATH}"), frozenset())
    assert cleaned.handoff.summary == "see [REDACTED:high_entropy].jsonl"
    assert fields == ["record.handoff.summary"]


def test_known_secret_format_in_a_file_path_still_blocks():
    original = with_file(f"config/{KEY}/settings.py")
    cleaned, fields = redact_record(original, frozenset())
    assert (cleaned, fields) == (original, [])
    assert final_scan(cleaned, [], frozenset()) == ["record.handoff.files[0].path: openai_key"]


def test_evidence_paths_are_still_judged_as_one_token():
    evidence = [ev(1, "ok", kind="tool_result", path=JOINED_PATH)]
    assert final_scan(record(), evidence, frozenset()) == ["evidence.e0001.path: high_entropy"]


def test_every_unclear_name_in_a_file_path_is_redacted_where_it_stands():
    original = with_file(f"{RANDOM}/logs/{OTHER_RANDOM}.json")
    cleaned, fields = redact_record(original, frozenset())
    assert cleaned.handoff.files[0].path == "[REDACTED:high_entropy]/logs/[REDACTED:high_entropy].json"
    assert fields == ["record.handoff.files[0].path"]
    assert final_scan(original, [], frozenset()) == ["record.handoff.files[0].path: high_entropy"] * 2
