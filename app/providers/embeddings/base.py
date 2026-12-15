from abc import ABC, abstractmethod


class EmbeddingsProvider(ABC):
    # Tokens billed so far by this provider instance (only providers that report usage, i.e. OpenAI,
    # increase it). The library loader uses it for its spending cap and usage ledger.
    tokens_used: int = 0

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts, returning one vector per input in the same order."""

    # Some models (the e5 family, Voyage) embed a stored passage differently from a search
    # query and need to be told which is which. Callers must use these two methods rather than
    # embed(): documents/chunks being stored -> embed_documents, anything a user typed that is
    # being searched with or cached -> embed_query. The defaults suit models with no such split.
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self.embed(texts)

    async def embed_query(self, text: str) -> list[float]:
        [vector] = await self.embed([text])
        return vector
