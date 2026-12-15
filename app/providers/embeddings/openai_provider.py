from openai import AsyncOpenAI

from app.config import settings
from app.providers.embeddings.base import EmbeddingsProvider
from app.services.usage import record_embedding

# USD per million input tokens (OpenAI list price); used only to show an estimate of what a run cost.
PRICE_PER_M_TOKENS = {"text-embedding-3-small": 0.02, "text-embedding-3-large": 0.13, "text-embedding-ada-002": 0.10}


class OpenAIEmbeddingsProvider(EmbeddingsProvider):
    def __init__(self) -> None:
        # A whole-corpus load makes thousands of calls: ride out rate limits (429) with more retries than the default 2.
        self.client = AsyncOpenAI(api_key=settings.openai_api_key, max_retries=8, timeout=120)
        self.model = settings.openai_embedding_model

    async def embed(self, texts: list[str]) -> list[list[float]]:
        response = await self.client.embeddings.create(model=self.model, input=texts)
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.tokens_used += usage.total_tokens
        record_embedding(self.model, usage)
        return [item.embedding for item in response.data]
