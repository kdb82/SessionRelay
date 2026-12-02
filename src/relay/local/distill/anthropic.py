"""AnthropicDistiller: one prompt in, one validated Handoff out, via the Claude API.

Uses `client.beta.messages.parse(..., output_format=Handoff)`, which enforces the schema
and returns `parsed_output` (claude-api skill, checked 2026-12-01). On Claude Opus 5.5:
  - thinking is always on; effort is set explicitly because the default changed to "medium"
  - server-side refusal fallbacks are enabled ("default" routing), so a policy decline is
    re-run on a fallback model inside the same call instead of failing the capture
No prompts, chunking or retries here (spec §3).
"""

import anthropic
from pydantic import ValidationError

from relay.common.models import Handoff
from relay.local.distill.base import DistillError, DistillRequest, DistillResult, Usage

DEFAULT_MAX_INPUT_TOKENS = 250_000
MAX_OUTPUT_TOKENS = 16_000
EFFORT = "medium"
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicDistiller:
    def __init__(self, api_key: str, model: str, *, max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS, client=None):
        self.model = model
        self.name = f"anthropic:{model}"
        self.max_input_tokens = max_input_tokens
        self._client = client or anthropic.Anthropic(api_key=api_key)

    def distill(self, request: DistillRequest) -> DistillResult:
        try:
            response = self._client.beta.messages.parse(
                model=self.model,
                max_tokens=MAX_OUTPUT_TOKENS,
                system=request.system,
                messages=[{"role": "user", "content": request.user}],
                output_format=Handoff,
                output_config={"effort": EFFORT},
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        except (anthropic.AnthropicError, ValidationError) as error:
            raise DistillError(f"Anthropic call failed: {type(error).__name__}: {error}") from error

        if response.stop_reason == "refusal":
            raise DistillError("Anthropic declined the request (refusal)")
        if response.stop_reason == "max_tokens":
            raise DistillError("Anthropic reply hit the output limit before the handoff was complete")
        handoff = response.parsed_output
        if not isinstance(handoff, Handoff):
            raise DistillError("Anthropic returned no valid handoff")
        usage = Usage(
            model=getattr(response, "model", None) or self.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
        return DistillResult(handoff=handoff, usage=usage)
