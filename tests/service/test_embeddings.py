from types import SimpleNamespace

import httpx
import openai
import pytest

from relay.service.embeddings import EmbeddingError, OpenAIEmbedder
from tests.fakes import FakeEmbedder


class StubEmbeddings:
    def __init__(self, result):
        self.result = result
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_embed_returns_one_vector_per_text_in_order():
    data = [SimpleNamespace(index=1, embedding=[0.0, 1.0]), SimpleNamespace(index=0, embedding=[1.0, 0.0])]
    stub = StubEmbeddings(SimpleNamespace(data=data))
    embedder = OpenAIEmbedder("key", client=SimpleNamespace(embeddings=stub))
    assert embedder.embed(["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]
    assert stub.calls[0]["dimensions"] == 1536
    assert stub.calls[0]["model"] == "text-embedding-3-small"


def test_provider_error_becomes_embedding_error():
    error = openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1/embeddings"))
    embedder = OpenAIEmbedder("key", client=SimpleNamespace(embeddings=StubEmbeddings(error)))
    with pytest.raises(EmbeddingError):
        embedder.embed(["a"])


def test_fake_embedder_is_deterministic():
    assert FakeEmbedder().embed(["same"]) == FakeEmbedder().embed(["same"])
    assert FakeEmbedder().embed(["a"]) != FakeEmbedder().embed(["b"])


def test_missing_key_is_an_embedding_error():
    with pytest.raises(EmbeddingError, match="OPENAI_API_KEY"):
        OpenAIEmbedder("").embed(["a"])


def test_client_is_made_on_first_use_with_the_key(monkeypatch):
    fake_key = "sk-" + "a1B2" * 12
    stub = StubEmbeddings(SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1.0])]))
    made: list = []

    def fake_openai(api_key):
        made.append(api_key)
        return SimpleNamespace(embeddings=stub)
    monkeypatch.setattr(openai, "OpenAI", fake_openai)
    embedder = OpenAIEmbedder(fake_key)
    assert made == []
    assert embedder.embed(["a"]) == [[1.0]]
    assert made == [fake_key]


def test_texts_are_sent_to_the_provider():
    stub = StubEmbeddings(SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1.0])] * 2))
    OpenAIEmbedder("key", client=SimpleNamespace(embeddings=stub)).embed(["first", "second"])
    assert stub.calls[0]["input"] == ["first", "second"]


def test_provider_error_names_only_the_error_type():
    error = openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1/embeddings"))
    embedder = OpenAIEmbedder("key", client=SimpleNamespace(embeddings=StubEmbeddings(error)))
    with pytest.raises(EmbeddingError) as raised:
        embedder.embed(["a"])
    assert str(raised.value) == "embedding failed: APIConnectionError"
