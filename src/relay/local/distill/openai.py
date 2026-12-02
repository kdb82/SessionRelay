"""OpenAIDistiller: one prompt in, one validated Handoff out, via the Responses API.

Uses `client.responses.parse(..., text_format=Handoff)`, which sends Handoff as a strict
JSON schema and returns `output_parsed` (OpenAI structured-outputs guide, checked 2026-12-01).
No prompts, chunking or retries here (spec §3).
"""

import openai
from pydantic import ValidationError

from relay.common.models import Handoff
from relay.local.distill.base import DistillError, DistillRequest, DistillResult, Usage

# gpt-6-luna accepts up to 922k input tokens, but prompts over 272k are billed at 2x,
# so chunks are kept well under that.
DEFAULT_MAX_INPUT_TOKENS = 250_000


class OpenAIDistiller:
    def __init__(self, api_key: str, model: str, *, max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS, client=None):
        self.model = model
        self.name = f"openai:{model}"
        self.max_input_tokens = max_input_tokens
        self._client = client or openai.OpenAI(api_key=api_key)

    def distill(self, request: DistillRequest) -> DistillResult:
        try:
            response = self._client.responses.parse(
                model=self.model,
                input=[
                    {"role": "developer", "content": request.system},
                    {"role": "user", "content": request.user},
                ],
                text_format=Handoff,
                store=False,
            )
        except (openai.OpenAIError, ValidationError) as error:
            raise DistillError(f"OpenAI call failed: {type(error).__name__}: {error}") from error

        handoff = response.output_parsed
        if not isinstance(handoff, Handoff):
            raise DistillError("OpenAI returned no valid handoff (refusal or empty output)")
        usage = Usage(
            model=getattr(response, "model", None) or self.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
        return DistillResult(handoff=handoff, usage=usage)
