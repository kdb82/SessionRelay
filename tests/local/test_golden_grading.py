"""The golden test's check that a replaced decision is gone, graded here with a fake Jev."""

from relay.common.models import Decision
from relay.local.judge import SUPPORT_MIN, Judge
from tests.fakes import FakeJev
from tests.live.test_golden import replaced_row

ITEM = {"text": "Use the MCP session as the second fixture.", "replaced_by": "Use the game session."}
STALE = Decision(what="Use the MCP session as the second fixture", why="it was imported first", evidence=["e0001"])
CURRENT = Decision(what="Use the game session, not the MCP one", why="the MCP one has no tool calls", evidence=["e0002"])
OTHER = Decision(what="Use uv", why="fast", evidence=["e0003"])


def judge(scores: dict[tuple[str, str], float]) -> tuple[Judge, FakeJev]:
    """Answers same_point(expected, claim) by which expected text and which decision are compared."""
    def answer(state, qid, q):
        side = "old" if state["a"] == ITEM["text"] else "new"
        return next((p for (which, what), p in scores.items() if which == side and what in state["b"]), 0.1)

    fake = FakeJev(answer)
    return Judge(fake), fake


def test_decision_that_makes_the_replaced_choice_fails_the_check():
    row = replaced_row(*judge({("old", STALE.what): 0.9, ("new", STALE.what): 0.2})[:1], ITEM, [OTHER, STALE])
    assert (row["ok"], row["score"], row["replacement_score"]) == (False, 0.9, 0.2)
    assert row["group"] == "replaced" and row["expected"] == ITEM["text"] and STALE.what in row["best_claim"]


def test_decision_that_names_the_old_choice_but_makes_the_new_one_passes():
    row = replaced_row(*judge({("old", CURRENT.what): 0.72, ("new", CURRENT.what): 0.84})[:1], ITEM, [CURRENT, OTHER])
    assert (row["ok"], row["score"], row["replacement_score"]) == (True, 0.72, 0.84)
    assert CURRENT.what in row["best_claim"]


def test_stale_decision_is_found_behind_a_current_one_that_scores_higher():
    scores = {("old", CURRENT.what): 0.8, ("new", CURRENT.what): 0.9, ("old", STALE.what): 0.75, ("new", STALE.what): 0.3}
    row = replaced_row(*judge(scores)[:1], ITEM, [CURRENT, STALE])
    assert (row["ok"], row["score"]) == (False, 0.75) and STALE.what in row["best_claim"]


def test_tie_between_old_and_new_fails_the_check():
    row = replaced_row(*judge({("old", STALE.what): 0.8, ("new", STALE.what): 0.8})[:1], ITEM, [STALE])
    assert row["ok"] is False


def test_replacement_is_only_asked_about_for_decisions_that_match_the_replaced_text():
    grader, fake = judge({("old", STALE.what): SUPPORT_MIN - 0.01, ("old", OTHER.what): 0.2})
    row = replaced_row(grader, ITEM, [STALE, OTHER])
    assert (row["ok"], row["score"], row["replacement_score"]) == (True, SUPPORT_MIN - 0.01, None)
    assert all(state["a"] == ITEM["text"] for state, _ in fake.requests) and len(fake.requests) == 2


def test_match_exactly_at_the_bar_counts():
    row = replaced_row(*judge({("old", STALE.what): SUPPORT_MIN, ("new", STALE.what): 0.1})[:1], ITEM, [STALE])
    assert row["ok"] is False


def test_handoff_with_no_decisions_passes():
    grader, fake = judge({})
    row = replaced_row(grader, ITEM, [])
    assert (row["ok"], row["score"], row["best_claim"], row["replacement_score"]) == (True, 0.0, None, None)
    assert fake.requests == []
