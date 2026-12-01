"""Local relay settings.

Loaded in three layers, each overriding the one before:
  1. the defaults below
  2. <home>/config.toml
  3. RELAY_* environment variables (RELAY_SERVICE_URL, RELAY_DISTILLER_PROVIDER, ...)

<home> is RELAY_HOME, or ~/.relay when unset.

API keys are never part of Config. Each client reads its key (OPENAI_API_KEY,
ANTHROPIC_API_KEY, TYPESAFE_API_KEY) from the environment when it is built, so
a key is never written to a file by Session Relay.
"""

import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

# Default models, checked against the providers' live docs on 2026-12-01.
#   OpenAI: gpt-6-luna is listed as "our most efficient model for focused,
#   high-volume tasks" (spec §12 asks for a current small, inexpensive model).
#   Anthropic: claude-opus-5-5 is the current default Claude model.
#   TypeSafe: jev-1.14.0 is the newest Jev release. It is pinned rather than
#   "jev-latest" because the judge's thresholds get tuned against one version.
DEFAULT_OPENAI_MODEL = "gpt-6-luna"
DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"
DEFAULT_JEV_MODEL = "jev-1.14.0"


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a typo or a stray API key in config.toml is an error

    home: Path
    service_url: str = "http://localhost:8787"
    distiller_provider: Literal["openai", "anthropic"] = "openai"
    openai_model: str = DEFAULT_OPENAI_MODEL
    anthropic_model: str = DEFAULT_ANTHROPIC_MODEL
    jev_model: str = DEFAULT_JEV_MODEL


_ENV_PREFIX = "RELAY_"


def load_config(env: Mapping[str, str] | None = None) -> Config:
    """Build the Config. `env` defaults to os.environ; tests pass their own."""
    env = os.environ if env is None else env
    home = Path(env.get("RELAY_HOME") or Path.home() / ".relay")

    values: dict[str, object] = {}
    config_file = home / "config.toml"
    if config_file.exists():
        values.update(tomllib.loads(config_file.read_text()))

    for field in Config.model_fields:
        if field == "home":
            continue
        env_value = env.get(_ENV_PREFIX + field.upper())
        if env_value:
            values[field] = env_value

    values["home"] = home
    return Config.model_validate(values)
