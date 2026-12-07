"""The four judgments Session Relay asks of Jev, and the only place their wording lives.

  trim                  which events are worth handing off (spec §5.3)
  secret_probabilities  is an unclear token a credential? (spec §5.2, step 4)
  support               do a claim's cited events back it up? (spec §5.5)
  replaced              did a later event replace a decision? (spec §5.5, plan D24)
  outdated              did a later event show a finding or dead end is wrong? (plan D20, D25)
  same_point            do two statements make the same point? (the golden tests, plan Task 19)

Jev answers judgments; the decisions (thresholds, what to keep or drop) are made by
the callers in code. Each question asks for one judgment, phrased so "true" means yes.
Thresholds start at the values in plan decision D10 and are tuned in Task 19.
"""

import json

from pydantic import BaseModel

from relay.common.events import Event, estimate_tokens
from relay.common.models import Decision
from relay.local.jev import MAX_QUESTION_TOKENS, MAX_REQUEST_TOKENS, Jev, Question
from relay.local.parallel import run_all

KEEP_AT = 0.3             # trim keeps an event if any of its questions reaches this
SECRET_CLEAR_BELOW = 0.3  # an unclear token is cleared only below this
SUPPORT_MIN = 0.7         # a claim is supported at or above this
REPLACED_AT = 0.5         # a decision counts as replaced at or above this
SAME_POINT_AT = 0.5       # golden grading: a claim matches an expected one at or above this

TOOL_OUTPUT_HEAD = 2_000  # characters Jev sees from each end of a long event
TOOL_OUTPUT_TAIL = 2_000

# Leave room under Jev's limits for the questions and for estimate error.
_STATE_BUDGET = MAX_QUESTION_TOKENS * 3 // 4
_REQUEST_BUDGET = MAX_REQUEST_TOKENS * 3 // 4
_EVENTS_PER_TRIM_REQUEST = 100
_CLAIMS_BUDGET = 4_000    # tokens of claims shown beside each window of events in `replaced` and `outdated`
_CLAIMS_PER_REQUEST = 40

_SESSION_NOTE = (
    "Each entry is one step of a coding session between a person and an AI coding agent: "
    "a message, the agent's reasoning, a tool call, a tool's output, or a file edit."
)

# One question per kind of content worth handing off (spec §5.3).
_TRIM_QUESTIONS = {
    "decision": Question(
        text="Does `events.{id}` state a decision about how to do the work?",
        true_when="The person or agent chooses an approach, design, tool or value.",
        false_when="The step only reports, asks, or runs something without choosing.",
    ),
    "abandoned": Question(
        text="Does `events.{id}` show an approach being given up or rejected?",
        true_when="Something that was tried or proposed is dropped, reverted, or ruled out.",
        false_when="Nothing is dropped; the work continues as planned.",
    ),
    "finding": Question(
        text="Does `events.{id}` reveal a fact learned about the code, tools or problem?",
        true_when="It shows a cause, behavior, result or detail that was not known before.",
        false_when="It repeats known information or routine output with nothing new.",
    ),
    "change": Question(
        text="Does `events.{id}` make or describe a meaningful change to code or files?",
        true_when="Code, config or files are created, edited or deleted in a way that matters.",
        false_when="Nothing changes, or the change is trivial such as whitespace.",
    ),
    "constraint": Question(
        text="Does `events.{id}` state a requirement or limit the work must respect?",
        true_when="It names a rule, requirement, deadline, or something that must or must not be done.",
        false_when="It states no rule or limit.",
    ),
    "open_question": Question(
        text="Does `events.{id}` raise a question that the session has not answered?",
        true_when="It asks or leaves open something that still needs an answer or decision.",
        false_when="It asks nothing, or the question is answered in the same step.",
    ),
}


class MaskedCandidate(BaseModel):
    """An unclear token as Jev may see it: never the raw value (spec §5.2)."""

    description: str  # e.g. '[48-char high-entropy string starting "sk-"]'
    context: str      # surrounding text, with every candidate replaced by its description


class Judge:
    def __init__(self, jev: Jev):
        self.jev = jev

    def trim(self, events: list[Event]) -> list[Event]:
        """Keep the events worth handing off, in order, with their full text."""
        keep: set[str] = set()
        question_cost = sum(_tokens(q.model_dump()) for q in _TRIM_QUESTIONS.values())
        for batch in _batches(events, _event_view, _STATE_BUDGET, _EVENTS_PER_TRIM_REQUEST, question_cost):
            state = {"about": _SESSION_NOTE, "events": {e.id: _event_view(e) for e in batch}}
            questions = {
                f"{e.id}:{aspect}": q.model_copy(update={"text": q.text.format(id=e.id)})
                for e in batch
                for aspect, q in _TRIM_QUESTIONS.items()
            }
            answers = self.jev.ask(state, questions)
            keep |= {qid.split(":")[0] for qid, p in answers.items() if p >= KEEP_AT}
        return [e for e in events if e.id in keep]

    def secret_probabilities(self, candidates: list[MaskedCandidate]) -> list[float]:
        """P(the token is a credential), one per candidate, in order."""
        results: list[float] = []
        state = {"about": "Text from a coding session in which possible secrets were masked."}
        for batch in _batches(candidates, lambda c: _secret_question(c).model_dump(), _REQUEST_BUDGET, 200):
            offset = len(results)
            questions = {f"c{offset + i}": _secret_question(c) for i, c in enumerate(batch)}
            answers = self.jev.ask(state, questions)
            results.extend(answers[f"c{offset + i}"] for i in range(len(batch)))
        return results

    def support(self, claim_text: str, cited: list[Event]) -> float:
        """P(the cited events support the claim)."""
        state = {
            "about": _SESSION_NOTE,
            "claim": claim_text,
            "cited_events": _fit([_event_view(e) | {"id": e.id} for e in cited]),
        }
        question = Question(
            text="Do the events in `cited_events` support `claim`?",
            true_when="The events show or state what the claim says.",
            false_when="The claim adds facts, reasons or outcomes the events do not show, or the events contradict it.",
        )
        return self.jev.ask(state, {"supported": question})["supported"]

    def replaced(self, asks: list[tuple[Decision, int]], events: list[Event]) -> list[float]:
        """P(a later event replaced the decision), one per decision, in order; the highest answer
        over its later events wins. Each decision comes with where its later events start: only
        `events[start:]` count for it, so it is never shown its own evidence or what came before."""
        return self._ask_about_later(
            asks, events, "decisions", "d", "rep", _decision_view,
            lambda decision: Question(
                text=f'Does any event in `later_events` replace or reverse the decision "{decision.what}", made '
                     f'because "{decision.why}"?',
                true_when="A later event chooses a different approach, undoes the decision, or says it no longer holds.",
                false_when="Later events follow the decision, build on it, or are unrelated to it.",
            ),
        )

    def outdated(self, asks: list[tuple[str, int]], events: list[Event]) -> list[float]:
        """P(a later event changes what the claim describes), one per claim, in order.
        Each claim comes with where its later events start, as in `replaced`.

        The question asks about change, not contradiction: asked whether a claim "is wrong or no
        longer true", Jev also said yes to records of what happened, such as an earlier test
        count once a later run printed a different one (plan D28)."""
        return self._ask_about_later(
            asks, events, "claims", "c", "out", str,
            lambda claim: Question(
                text=f'Does any event in `later_events` change what the claim "{claim}" describes, so that it no '
                     "longer describes how things are?",
                true_when="The claim describes how something is (what exists, how it works, how it is set up, what "
                          "fails), and a later event makes that different.",
                false_when="Later events leave things as the claim describes. A claim that records something done or "
                           "measured at one point (a commit, a test run, a count) still holds when later commits, "
                           "runs or counts follow it.",
            ),
        )

    def _ask_about_later(self, asks: list[tuple[object, int]], events: list[Event], key: str, name: str,
                         question_id: str, view, question) -> list[float]:
        """One question per item about the events after its start; the highest answer wins.

        Each item is listed in the state (as `view` shows it) and also written into its own
        question. Measured on real Jev, either one alone inflates every answer: named only by
        an ID in the list, or written only into the question, unaffected items crossed the bar
        (plan D29).

        Jev reads a request's events once however many questions go with them, so items share
        requests (plan D24). Every window of events is sent once for the items that came before
        all of it, and an item that starts inside a window is asked about the rest of that
        window, together with any others that start at the same event. No request depends on
        another's answer, so they are sent side by side (plan D36)."""
        requests: list[tuple[dict, dict[str, Question], list[int]]] = []
        window_start = 0
        for window in _batches(events, _event_view, _STATE_BUDGET - _CLAIMS_BUDGET, 200):
            window_end = window_start + len(window)
            by_first_later: dict[int, list[int]] = {}
            for i, (_, start) in enumerate(asks):
                if start < window_end:
                    by_first_later.setdefault(max(start, window_start), []).append(i)
            for first, indexes in sorted(by_first_later.items()):
                later = [_event_view(e) | {"id": e.id} for e in events[first:window_end]]
                for batch in _batches(indexes, lambda i: view(asks[i][0]), _CLAIMS_BUDGET, _CLAIMS_PER_REQUEST):
                    state = {"about": _SESSION_NOTE, key: {f"{name}{i}": view(asks[i][0]) for i in batch}, "later_events": later}
                    requests.append((state, {f"{question_id}{i}": question(asks[i][0]) for i in batch}, batch))
            window_start = window_end

        highest = [0.0] * len(asks)
        replies = run_all([lambda state=state, questions=questions: self.jev.ask(state, questions)
                           for state, questions, _ in requests])
        for (_, _, batch), answers in zip(requests, replies):
            for i in batch:
                highest[i] = max(highest[i], answers[f"{question_id}{i}"])
        return highest

    def same_point(self, a: str, b: str) -> float:
        """P(a and b state the same decision, approach or fact). Used to grade handoffs."""
        question = Question(
            text="Do `a` and `b` state the same decision, approach or fact?",
            true_when="Both describe the same choice, attempt or fact, even if one adds detail or reasons, "
                      "or uses different words.",
            false_when="They are about different choices, attempts or facts, or one contradicts the other.",
        )
        return self.jev.ask({"a": a, "b": b}, {"same": question})["same"]


# --- private -------------------------------------------------------------------

def _event_view(event: Event) -> dict:
    """What Jev sees of one event: long text cut to its head and tail."""
    return {"kind": event.kind, "text": _cut(event.text)}


def _decision_view(decision: Decision) -> dict:
    return {"what": decision.what, "why": decision.why}


def _cut(text: str) -> str:
    if len(text) <= TOOL_OUTPUT_HEAD + TOOL_OUTPUT_TAIL:
        return text
    removed = len(text) - TOOL_OUTPUT_HEAD - TOOL_OUTPUT_TAIL
    return f"{text[:TOOL_OUTPUT_HEAD]}\n[... {removed} characters cut ...]\n{text[-TOOL_OUTPUT_TAIL:]}"


def _tokens(value: object) -> int:
    return estimate_tokens(json.dumps(value, ensure_ascii=False))


def _batches(items: list, view, state_budget: int, max_items: int, per_item_questions: int = 0) -> list[list]:
    """Split items into consecutive groups whose views fit the state budget, and whose
    views plus questions (per_item_questions tokens per item) fit the request budget."""
    batches: list[list] = []
    current: list = []
    state_used = total_used = 0
    for item in items:
        size = _tokens(view(item))
        too_big = (
            state_used + size > state_budget
            or total_used + size + per_item_questions > _REQUEST_BUDGET
            or len(current) >= max_items
        )
        if current and too_big:
            batches.append(current)
            current, state_used, total_used = [], 0, 0
        current.append(item)
        state_used += size
        total_used += size + per_item_questions
    if current:
        batches.append(current)
    return batches


def _fit(views: list[dict]) -> list[dict]:
    """Shrink each event's text evenly until all of them fit one question's budget."""
    limit = TOOL_OUTPUT_HEAD + TOOL_OUTPUT_TAIL
    while _tokens(views) > _STATE_BUDGET and limit > 200:
        limit //= 2
        views = [v | {"text": v["text"][:limit]} for v in views]
    return views


def _secret_question(candidate: MaskedCandidate) -> Question:
    return Question(
        text=(
            f"In this text, is the value shown as {candidate.description} a secret credential?\n\n"
            f"Text: {candidate.context}"
        ),
        true_when="It is a secret that grants access, such as an API key, access token, password or private key.",
        false_when=(
            "It is an identifier that is safe to share, such as a session ID, git commit hash, "
            "UUID, request ID, or file checksum."
        ),
    )
