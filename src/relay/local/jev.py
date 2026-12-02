"""The raw Jev client: send yes/no questions about some state, get back the
probability that each one is true.

Jev is TypeSafe's judgment model. Session Relay uses it only for judgments,
never to write text (spec §3). Question wording lives in judge.py; this file only
knows how to send a request.

API (docs.typesafe.ai, checked 2026-12-01):
  POST https://api.typesafe.ai/v1/systemone, Authorization: Bearer <key>
  body:     {"model", "state", "questions": {id: {"type": "noul", "instructions", "criteria"}}}
  response: {"model", "answers": {id: {"type": "noul", "noul": <P(true)>}}, "usage": {...}}
The raw HTTP API is used instead of the SDK because its documented shape is
exact, while the SDK's docs disagree on the response attribute name.
"""

import json
from typing import Protocol

import httpx
from pydantic import BaseModel

from relay.common.events import estimate_tokens

MAX_REQUEST_TOKENS = 64_000  # Jev's default limits (spec §5.3)
MAX_QUESTION_TOKENS = 32_000
API_URL = "https://api.typesafe.ai"


class Question(BaseModel):
    text: str  # phrased so that "true" means yes
    true_when: str | None = None
    false_when: str | None = None


class JevError(Exception):
    """Any failed Jev call. Callers must never read a failure as a "no"."""


class Jev(Protocol):
    tokens_used: int
    requests_made: int

    def ask(self, state: dict, questions: dict[str, Question]) -> dict[str, float]: ...


class TypeSafeJev:
    def __init__(self, api_key: str, model: str, *, base_url: str = API_URL,
                 http: httpx.Client | None = None, timeout: float = 120.0):
        self.model = model
        self.tokens_used = 0
        self.requests_made = 0
        self._url = base_url.rstrip("/") + "/v1/systemone"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._http = http or httpx.Client(timeout=timeout)

    def ask(self, state: dict, questions: dict[str, Question]) -> dict[str, float]:
        _check_size(state, questions)
        body = {
            "model": self.model,
            "state": state,
            "questions": {qid: _question_json(q) for qid, q in questions.items()},
        }
        try:
            response = self._http.post(self._url, json=body, headers=self._headers)
        except httpx.HTTPError as error:
            raise JevError(f"request failed: {type(error).__name__}") from error
        if response.status_code != 200:
            raise JevError(f"HTTP {response.status_code}: {response.text[:300]}")

        self.requests_made += 1
        try:
            data = response.json()
            usage = data.get("usage") or {}
            self.tokens_used += int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0))
            return {qid: float(data["answers"][qid]["noul"]) for qid in questions}
        except (ValueError, KeyError, TypeError) as error:
            raise JevError(f"unexpected response: {type(error).__name__}: {error}") from error


def _question_json(question: Question) -> dict:
    out: dict = {"type": "noul", "instructions": question.text}
    if question.true_when or question.false_when:
        out["criteria"] = {"true": question.true_when or "", "false": question.false_when or ""}
    return out


def _check_size(state: dict, questions: dict[str, Question]) -> None:
    state_tokens = estimate_tokens(json.dumps(state, ensure_ascii=False))
    question_tokens = [estimate_tokens(q.model_dump_json()) for q in questions.values()]
    if state_tokens + sum(question_tokens) > MAX_REQUEST_TOKENS:
        raise JevError("request over Jev's per-request token limit")
    if any(state_tokens + tokens > MAX_QUESTION_TOKENS for tokens in question_tokens):
        raise JevError("request over Jev's per-question token limit")
