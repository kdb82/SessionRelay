from pathlib import Path

import pytest
from pydantic import ValidationError

from relay.local.config import load_config


def test_defaults(tmp_path: Path):
    config = load_config({"RELAY_HOME": str(tmp_path)})
    assert config.home == tmp_path
    assert config.distiller_provider == "openai"
    assert config.service_url == "http://localhost:8787"


def test_reads_the_process_environment_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RELAY_HOME", str(tmp_path))
    assert load_config().home == tmp_path


def test_home_defaults_to_dot_relay():
    assert load_config({}).home == Path.home() / ".relay"


def test_file_overrides_defaults(tmp_path: Path):
    (tmp_path / "config.toml").write_text('distiller_provider = "anthropic"\n')
    assert load_config({"RELAY_HOME": str(tmp_path)}).distiller_provider == "anthropic"


def test_env_overrides_file(tmp_path: Path):
    (tmp_path / "config.toml").write_text('service_url = "http://from-file:1"\n')
    config = load_config({"RELAY_HOME": str(tmp_path), "RELAY_SERVICE_URL": "http://from-env:2"})
    assert config.service_url == "http://from-env:2"


def test_unknown_key_is_rejected(tmp_path: Path):
    # Catches typos, and keeps API keys out of config files: they belong in the environment only.
    (tmp_path / "config.toml").write_text('openai_api_key = "not-a-real-key"\n')
    with pytest.raises(ValidationError):
        load_config({"RELAY_HOME": str(tmp_path)})


def test_unknown_provider_is_rejected(tmp_path: Path):
    with pytest.raises(ValidationError):
        load_config({"RELAY_HOME": str(tmp_path), "RELAY_DISTILLER_PROVIDER": "gemini"})
