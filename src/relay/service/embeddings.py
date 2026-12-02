"""The one embedding model (spec §3). Only the shared service runs it, both when a handoff
is saved and when a search arrives, so stored and query vectors always match."""

from typing import Protocol

import openai

# Checked 2026-12-01: text-embedding-3-small is OpenAI's small embedding model and returns
# 1536 numbers by default. The size is sent explicitly so it can never drift from the table.
DEFAULT_MODEL = "text-embedding-3-small"
DEFAULT_DIMENSIONS = 1536


class EmbeddingError(Exception):
    pass


class Embedder(Protocol):
    dimensions: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    def __init__(self, api_key: str, model: str = DEFAULT_MODEL, dimensions: int = DEFAULT_DIMENSIONS, client=None):
        self.model = model
        self.dimensions = dimensions
        self._api_key = api_key
        self._client = client  # made on first use, so the service can start before a key is set

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not self._api_key and self._client is None:
            raise EmbeddingError("OPENAI_API_KEY is not set on the shared service")
        self._client = self._client or openai.OpenAI(api_key=self._api_key)
        try:
            response = self._client.embeddings.create(model=self.model, input=texts, dimensions=self.dimensions)
        except openai.OpenAIError as error:
            raise EmbeddingError(f"embedding failed: {type(error).__name__}") from error
        ordered = sorted(response.data, key=lambda item: item.index)
        return [list(item.embedding) for item in ordered]
