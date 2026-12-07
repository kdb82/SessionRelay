"""Golden transcripts (spec §11, plan Task 19): the real pipeline on real, redacted sessions.

Calls TypeSafe (Jev) and the configured distiller (OpenAI by default) and costs money.
Opt-in: uv run pytest -m live tests/live/test_golden.py -s

For each fixture in tests/fixtures/golden/:
  - the pipeline must succeed, which includes a clean final scan
  - no decision in the handoff may make the same point as a replaced decision (anti-goal 2: a
    hard requirement). A decision counts when Judge.same_point puts it at or above SUPPORT_MIN
    against the replaced text and no lower than against what replaced it: a decision that makes
    the new choice often names the old one, and on its own that looks like a match.
  - at least COVERAGE of the expected decisions and dead ends must be matched by a claim, with
    Judge.same_point at or above SAME_POINT_AT. The distiller words things differently on each
    run, so this is a quality bar, not all-or-nothing.
Each run writes the handoff and the match table to .golden/<fixture>.json for tuning.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from relay.common.events import CapturedSession
from relay.common.models import DeadEnd, Decision
from relay.local.config import load_config
from relay.local.distill.session import make_distiller
from relay.local.jev import TypeSafeJev
from relay.local.judge import SAME_POINT_AT, SUPPORT_MIN, Judge
from relay.local.pipeline import run_pipeline
from tests.conftest import FIXTURES

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("TYPESAFE_API_KEY"), reason="TYPESAFE_API_KEY not set"),
]

GOLDEN = FIXTURES / "golden"
COVERAGE = 0.6
RESULTS = Path(__file__).resolve().parents[2] / ".golden"


def claim_text(claim: Decision | DeadEnd) -> str:
    if isinstance(claim, Decision):
        return f"Decision: {claim.what}. Reason: {claim.why}"
    return f"Tried and dropped: {claim.approach}. Why it was dropped: {claim.why_dropped}"


def best_match(judge: Judge, expected: str, claims: list) -> tuple[float, str | None]:
    """The claim that best makes the same point as the expected text, and how strongly."""
    scored = _scored(judge, expected, claims)
    return scored[0] if scored else (0.0, None)


def replaced_row(judge: Judge, item: dict, decisions: list[Decision]) -> dict:
    """One row of the match table: does a decision in the handoff still make a replaced choice?"""
    row = {"group": "replaced", "expected": item["text"], "score": 0.0, "best_claim": None,
           "replacement_score": None, "ok": True}
    scored = _scored(judge, item["text"], decisions)
    if scored:
        row["score"], row["best_claim"] = round(scored[0][0], 3), scored[0][1]
    for old, claim in scored:
        if old < SUPPORT_MIN:
            break
        new = judge.same_point(item["replaced_by"], claim)
        row |= {"score": round(old, 3), "best_claim": claim, "replacement_score": round(new, 3), "ok": old < new}
        if not row["ok"]:
            break
    return row


def _scored(judge: Judge, expected: str, claims: list) -> list[tuple[float, str]]:
    """(same_point score, claim text) for every claim, best first."""
    texts = [claim_text(claim) for claim in claims]
    with ThreadPoolExecutor(8) as pool:
        scores = list(pool.map(lambda text: judge.same_point(expected, text), texts))
    return sorted(zip(scores, texts), key=lambda pair: -pair[0])


@pytest.mark.parametrize("name", sorted(p.name for p in GOLDEN.iterdir() if (p / "expected.json").exists()))
def test_golden(name: str):
    session = CapturedSession.model_validate_json((GOLDEN / name / "session.json").read_text())
    expected = json.loads((GOLDEN / name / "expected.json").read_text())
    judge = Judge(TypeSafeJev(os.environ["TYPESAFE_API_KEY"], load_config().jev_model))

    result = run_pipeline(session, judge, make_distiller(load_config()), relay_id="golden", capture_version=1)
    assert result.failure is None, result.failure
    handoff = result.record.handoff

    table = []
    for group, claims in (("decisions", handoff.decisions), ("dead_ends", handoff.dead_ends)):
        for item in expected[group]:
            score, match = best_match(judge, item["text"], claims)
            table.append({"group": group, "expected": item["text"], "score": round(score, 3), "best_claim": match,
                          "ok": score >= SAME_POINT_AT})
    table += [replaced_row(judge, item, handoff.decisions) for item in expected["replaced_decisions"]]

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(
        {"record": result.record.model_dump(mode="json"), "kept": [e.id for e in result.evidence], "matches": table},
        indent=1, ensure_ascii=False))
    for row in table:
        print(f"{'ok ' if row['ok'] else 'BAD'} {row['group']:10} {row['score']:.2f}  {row['expected'][:90]}")

    present = [row["expected"] for row in table if row["group"] == "replaced" and not row["ok"]]
    assert not present, f"replaced decisions appear in the handoff: {present}; see .golden/{name}.json"
    wanted = [row for row in table if row["group"] != "replaced"]
    found = sum(row["ok"] for row in wanted) / len(wanted)
    print(f"coverage {found:.0%} (need {COVERAGE:.0%})")
    assert found >= COVERAGE, f"found {found:.0%} of expected claims; see .golden/{name}.json"
