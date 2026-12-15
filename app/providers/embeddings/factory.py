from functools import lru_cache

from app.config import settings
from app.providers.embeddings.base import EmbeddingsProvider


@lru_cache
def get_embeddings_provider() -> EmbeddingsProvider:
    provider = settings.embeddings_provider.lower()
    if provider == "sentence_transformers":
        from app.providers.embeddings.sentence_transformers_provider import (
            SentenceTransformersProvider,
        )

        return SentenceTransformersProvider()
    if provider == "openai":
        from app.providers.embeddings.openai_provider import OpenAIEmbeddingsProvider

        return OpenAIEmbeddingsProvider()
    if provider == "voyage":
        from app.providers.embeddings.voyage_provider import VoyageEmbeddingsProvider

        return VoyageEmbeddingsProvider()
    raise ValueError(f"Unknown EMBEDDINGS_PROVIDER: {settings.embeddings_provider}")


def embedding_model_name() -> str:
    """Identifies the model behind the active provider, e.g. 'openai:text-embedding-3-small'.
    Stored on every loaded document: vectors from different models must never be mixed."""
    provider = settings.embeddings_provider.lower()
    model = {
        "sentence_transformers": settings.sentence_transformers_model,
        "openai": settings.openai_embedding_model,
        "voyage": settings.voyage_model,
    }.get(provider, "unknown")
    return f"{provider}:{model}:{settings.embedding_dim}"
