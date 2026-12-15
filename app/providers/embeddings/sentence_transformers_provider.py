import asyncio

from sentence_transformers import SentenceTransformer

from app.config import settings
from app.providers.embeddings.base import EmbeddingsProvider


def resolve_prefixes(
    model_name: str, query_prefix: str | None, passage_prefix: str | None
) -> tuple[str, str]:
    """(query prefix, passage prefix) for a model. The e5 family was trained with "query: " and
    "passage: " in front of the text and loses accuracy without them; explicit settings win."""
    if "e5" in model_name.lower():
        default_query, default_passage = "query: ", "passage: "
    else:
        default_query = default_passage = ""
    return (
        default_query if query_prefix is None else query_prefix,
        default_passage if passage_prefix is None else passage_prefix,
    )


class SentenceTransformersProvider(EmbeddingsProvider):
    def __init__(self) -> None:
        self.model = SentenceTransformer(settings.sentence_transformers_model)
        self.query_prefix, self.passage_prefix = resolve_prefixes(
            settings.sentence_transformers_model,
            settings.sentence_transformers_query_prefix,
            settings.sentence_transformers_passage_prefix,
        )

    async def _encode(self, texts: list[str], prefix: str) -> list[list[float]]:
        # sentence-transformers is CPU-bound and synchronous; keep it off the event loop.
        loop = asyncio.get_running_loop()
        vectors = await loop.run_in_executor(
            None,
            lambda: self.model.encode([prefix + t for t in texts], normalize_embeddings=True),
        )
        return [vector.tolist() for vector in vectors]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self._encode(texts, "")

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._encode(texts, self.passage_prefix)

    async def embed_query(self, text: str) -> list[float]:
        [vector] = await self._encode([text], self.query_prefix)
        return vector
