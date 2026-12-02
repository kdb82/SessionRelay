from types import SimpleNamespace

import anthropic
import httpx
import openai
import pytest
from pydantic import ValidationError

from relay.common.models import Handoff
from relay.local.distill import anthropic as anthropic_distill
from relay.local.distill import openai as openai_distill
from relay.local.distill.anthropic import EFFORT, FALLBACK_BETA, MAX_OUTPUT_TOKENS, AnthropicDistiller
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


OPENAI_ERROR = openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1/responses"))
ANTHROPIC_ERROR = anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))


def anthropic_reply(stop_reason: str = "end_turn", parsed=None, **extra) -> SimpleNamespace:
    return SimpleNamespace(parsed_output=parsed, usage=USAGE, stop_reason=stop_reason, **extra)


def distill_error(distiller) -> str:
    with pytest.raises(DistillError) as caught:
        distiller.distill(REQUEST)
    return str(caught.value)


def test_openai_sends_one_unstored_structured_request():
    distiller, parse = openai_with(SimpleNamespace(output_parsed=make_handoff(), usage=USAGE, model="gpt-test-2026"))
    result = distiller.distill(REQUEST)
    assert result.handoff == make_handoff()
    assert result.usage.model_dump() == {"model": "gpt-test-2026", "input_tokens": 120, "output_tokens": 40}
    assert parse.calls == [
        {
            "model": "gpt-test",
            "input": [
                {"role": "developer", "content": "rules"},
                {"role": "user", "content": "[e0001 user_message]\nhi"},
            ],
            "text_format": Handoff,
            "store": False,
        }
    ]


def test_anthropic_sends_one_structured_request_with_fallbacks():
    distiller, parse = anthropic_with(anthropic_reply(parsed=make_handoff(), model="claude-test-2026"))
    result = distiller.distill(REQUEST)
    assert result.handoff == make_handoff()
    assert result.usage.model_dump() == {"model": "claude-test-2026", "input_tokens": 120, "output_tokens": 40}
    assert parse.calls == [
        {
            "model": "claude-test",
            "max_tokens": MAX_OUTPUT_TOKENS,
            "system": "rules",
            "messages": [{"role": "user", "content": "[e0001 user_message]\nhi"}],
            "output_format": Handoff,
            "output_config": {"effort": EFFORT},
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }
    ]


def test_usage_model_falls_back_to_the_configured_model():
    openai_reply = SimpleNamespace(output_parsed=make_handoff(), usage=USAGE)  # no `model` attribute
    assert openai_with(openai_reply)[0].distill(REQUEST).usage.model == "gpt-test"
    assert anthropic_with(anthropic_reply(parsed=make_handoff()))[0].distill(REQUEST).usage.model == "claude-test"


def test_provider_errors_become_distill_errors_naming_the_cause():
    assert distill_error(openai_with(OPENAI_ERROR)[0]) == "OpenAI call failed: APIConnectionError: Connection error."
    assert (
        distill_error(anthropic_with(ANTHROPIC_ERROR)[0])
        == "Anthropic call failed: APIConnectionError: Connection error."
    )


@pytest.mark.parametrize("make", [openai_with, anthropic_with])
def test_invalid_reply_becomes_distill_error(make):
    assert "call failed: ValidationError:" in distill_error(make(invalid_handoff_error())[0])


def test_openai_empty_output_is_an_error():
    reply = SimpleNamespace(output_parsed=None, usage=USAGE)
    assert distill_error(openai_with(reply)[0]) == "OpenAI returned no valid handoff (refusal or empty output)"


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (anthropic_reply("refusal"), "Anthropic declined the request (refusal)"),
        (anthropic_reply("max_tokens"), "Anthropic reply hit the output limit before the handoff was complete"),
        (anthropic_reply("end_turn"), "Anthropic returned no valid handoff"),
    ],
)
def test_anthropic_unusable_reply_is_an_error(reply, message):
    assert distill_error(anthropic_with(reply)[0]) == message


def test_settings_are_kept():
    client = SimpleNamespace()
    assert OpenAIDistiller("k", "gpt-test", max_input_tokens=1_234, client=client).max_input_tokens == 1_234
    assert AnthropicDistiller("k", "claude-test", max_input_tokens=1_234, client=client).max_input_tokens == 1_234


def test_default_client_gets_the_api_key(monkeypatch):
    key = "test-" + "k1" * 8
    built: list[dict] = []
    monkeypatch.setattr(openai_distill.openai, "OpenAI", lambda **kwargs: built.append(kwargs))
    monkeypatch.setattr(anthropic_distill.anthropic, "Anthropic", lambda **kwargs: built.append(kwargs))
    OpenAIDistiller(key, "gpt-test")
    AnthropicDistiller(key, "claude-test")
    assert built == [{"api_key": key}, {"api_key": key}]


def test_name_format():
    assert openai_with(None)[0].name == "openai:gpt-test"
    assert anthropic_with(None)[0].name == "anthropic:claude-test"
