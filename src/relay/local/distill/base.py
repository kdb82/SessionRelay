"""The Distiller interface (spec §5.4).

A distiller does one thing: send a prompt to a model and get back a validated
Handoff plus token usage. Prompts, chunking and retries live outside the
implementations (spec §3), in prompts.py and session.py.
"""

from typing import Protocol

from pydantic import BaseModel

from relay.common.models import Handoff


class DistillRequest(BaseModel):
    system: str
    user: str


class Usage(BaseModel):
    model: str
    input_tokens: int
    output_tokens: int


class DistillResult(BaseModel):
    handoff: Handoff
    usage: Usage


class DistillError(Exception):
    """Any failed distiller call: provider error, refusal, or a reply that isn't a valid Handoff."""


class Distiller(Protocol):
    name: str  # "openai:<model>" or "anthropic:<model>"
    max_input_tokens: int

    def distill(self, request: DistillRequest) -> DistillResult: ...
