from types import SimpleNamespace

import anthropic
import httpx
import openai
import pytest
from pydantic import ValidationError

from relay.common.models import Handoff
from relay.local.distill.anthropic import AnthropicDistiller
from relay.local.distill.base import DistillError, DistillRequest
from relay.local.distill.openai import OpenAIDistiller
from tests.fakes import make_handoff

REQUEST = DistillRequest(system="rules", user="[e0001 user_message]\nhi")
USAGE = SimpleNamespace(input_tokens=120, output_tokens=40)


class Recorder:
    """Stands in for an SDK method: records its keyword arguments and returns or raises."""

    def __init__(self, result):
        self.result = result
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def openai_with(result) -> tuple[OpenAIDistiller, Recorder]:
    parse = Recorder(result)
    client = SimpleNamespace(responses=SimpleNamespace(parse=parse))
    return OpenAIDistiller("key", "gpt-test", client=client), parse


def anthropic_with(result) -> tuple[AnthropicDistiller, Recorder]:
    parse = Recorder(result)
    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(parse=parse)))
    return AnthropicDistiller("key", "claude-test", client=client), parse


def invalid_handoff_error() -> ValidationError:
    try:
        Handoff.model_validate({"title": "missing everything else"})
    except ValidationError as error:
        return error
    raise AssertionError("expected a ValidationError")


def test_openai_returns_validated_handoff_and_usage():
    distiller, parse = openai_with(SimpleNamespace(output_parsed=make_handoff(), usage=USAGE, model="gpt-test-2026"))
    result = distiller.distill(REQUEST)
    assert result.handoff == make_handoff()
    assert (result.usage.model, result.usage.input_tokens, result.usage.output_tokens) == ("gpt-test-2026", 120, 40)
    call = parse.calls[0]
    assert call["text_format"] is Handoff
    assert call["input"][0] == {"role": "developer", "content": "rules"}


def test_anthropic_returns_validated_handoff_and_usage():
    distiller, parse = anthropic_with(
        SimpleNamespace(parsed_output=make_handoff(), usage=USAGE, model="claude-test", stop_reason="end_turn")
    )
    result = distiller.distill(REQUEST)
    assert result.handoff == make_handoff()
    assert result.usage.input_tokens == 120
    call = parse.calls[0]
    assert call["output_format"] is Handoff
    assert call["system"] == "rules"
    assert call["fallbacks"] == "default"


def test_openai_provider_error_becomes_distill_error():
    error = openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1/responses"))
    with pytest.raises(DistillError):
        openai_with(error)[0].distill(REQUEST)


def test_anthropic_provider_error_becomes_distill_error():
    error = anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    with pytest.raises(DistillError):
        anthropic_with(error)[0].distill(REQUEST)


@pytest.mark.parametrize("make", [openai_with, anthropic_with])
def test_invalid_reply_becomes_distill_error(make):
    with pytest.raises(DistillError):
        make(invalid_handoff_error())[0].distill(REQUEST)


def test_openai_empty_output_is_an_error():
    with pytest.raises(DistillError):
        openai_with(SimpleNamespace(output_parsed=None, usage=USAGE))[0].distill(REQUEST)


def test_anthropic_refusal_is_an_error():
    reply = SimpleNamespace(parsed_output=None, usage=USAGE, model="claude-test", stop_reason="refusal")
    with pytest.raises(DistillError, match="refusal"):
        anthropic_with(reply)[0].distill(REQUEST)


def test_name_format():
    assert openai_with(None)[0].name == "openai:gpt-test"
    assert anthropic_with(None)[0].name == "anthropic:claude-test"
