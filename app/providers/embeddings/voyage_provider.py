import asyncio

import voyageai

from app.config import settings
from app.providers.embeddings.base import EmbeddingsProvider


class VoyageEmbeddingsProvider(EmbeddingsProvider):
    """Anthropic's recommended embeddings partner, for pairing with LLM_PROVIDER=anthropic."""

    def __init__(self) -> None:
        self.client = voyageai.Client(api_key=settings.voyage_api_key)
        self.model = settings.voyage_model

    async def embed(self, texts: list[str]) -> list[list[float]]:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None, lambda: self.client.embed(texts, model=self.model, input_type="document")
        )
        return result.embeddings

    async def embed_query(self, text: str) -> list[float]:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None, lambda: self.client.embed([text], model=self.model, input_type="query")
        )
        return result.embeddings[0]
