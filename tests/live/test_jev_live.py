"""Calls the real TypeSafe API. Opt-in: uv run pytest -m live tests/live/test_jev_live.py"""

import os

import pytest

from relay.local.config import load_config
from relay.local.jev import Question, TypeSafeJev

pytestmark = pytest.mark.live


@pytest.mark.skipif(not os.environ.get("TYPESAFE_API_KEY"), reason="TYPESAFE_API_KEY not set")
def test_real_noul_returns_probability():
    jev = TypeSafeJev(os.environ["TYPESAFE_API_KEY"], load_config().jev_model)
    answers = jev.ask(
        {"message": "We decided to use exponential backoff for retries."},
        {"decision": Question(text="Does `message` state a decision?")},
    )
    assert 0.0 <= answers["decision"] <= 1.0
