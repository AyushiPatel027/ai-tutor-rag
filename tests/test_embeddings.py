"""Embedding providers: query vs passage handling, and that every caller uses the right side.
No model is loaded: SentenceTransformer is replaced by a recorder."""
import numpy as np
import pytest

from app.config import Settings, settings
from app.providers.embeddings import sentence_transformers_provider as stp
from app.providers.embeddings.base import EmbeddingsProvider
from app.providers.embeddings.sentence_transformers_provider import resolve_prefixes


def test_e5_models_get_query_and_passage_prefixes():
    assert resolve_prefixes("intfloat/multilingual-e5-small", None, None) == ("query: ", "passage: ")
    assert resolve_prefixes("intfloat/Multilingual-E5-Large", None, None) == ("query: ", "passage: ")


def test_other_models_get_no_prefix_and_explicit_settings_win():
    assert resolve_prefixes("sentence-transformers/all-MiniLM-L6-v2", None, None) == ("", "")
    assert resolve_prefixes("some/model", "Q: ", "P: ") == ("Q: ", "P: ")
    assert resolve_prefixes("intfloat/multilingual-e5-small", "", None) == ("", "passage: ")  # "" is explicit


def test_default_model_is_the_multilingual_one_with_the_same_dimension():
    # The benchmark showed the old English-only default is unusable for Gujarati.
    assert Settings.model_fields["sentence_transformers_model"].default == "intfloat/multilingual-e5-small"
    assert Settings.model_fields["embedding_dim"].default == 384


class _Recorder:
    def __init__(self, *_):
        self.seen = []

    def encode(self, texts, normalize_embeddings=True):
        self.seen.append(list(texts))
        return np.array([[0.5, 0.5] for _ in texts])


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setattr(stp, "SentenceTransformer", _Recorder)
    monkeypatch.setattr(settings, "sentence_transformers_model", "intfloat/multilingual-e5-small")
    monkeypatch.setattr(settings, "sentence_transformers_query_prefix", None)
    monkeypatch.setattr(settings, "sentence_transformers_passage_prefix", None)
    return stp.SentenceTransformersProvider()


async def test_documents_get_the_passage_prefix_and_queries_the_query_prefix(provider):
    docs = await provider.embed_documents(["chapter text", "more text"])
    query = await provider.embed_query("what is a metal?")
    assert provider.model.seen == [["passage: chapter text", "passage: more text"], ["query: what is a metal?"]]
    assert len(docs) == 2 and docs[0] == [0.5, 0.5] and query == [0.5, 0.5]


async def test_plain_embed_adds_no_prefix(provider):
    await provider.embed(["raw"])
    assert provider.model.seen == [["raw"]]


async def test_base_class_defaults_fall_back_to_embed():
    class Plain(EmbeddingsProvider):
        async def embed(self, texts):
            return [[float(len(t))] for t in texts]

    p = Plain()
    assert await p.embed_documents(["ab", "c"]) == [[2.0], [1.0]]
    assert await p.embed_query("abc") == [3.0]


async def test_callers_use_the_right_side(monkeypatch):
    """Retrieval and the cache search with queries; loading stores documents."""
    from app.services import cache_service, retrieval

    calls = []

    class Spy(EmbeddingsProvider):
        async def embed(self, texts):
            calls.append(("embed", texts))
            return [[0.0] * settings.embedding_dim for _ in texts]

        async def embed_documents(self, texts):
            calls.append(("documents", texts))
            return [[0.0] * settings.embedding_dim for _ in texts]

        async def embed_query(self, text):
            calls.append(("query", text))
            return [0.0] * settings.embedding_dim

    class DB:
        def add(self, obj): ...
        async def commit(self): ...
        async def execute(self, stmt):
            class R:
                def all(self): return []
                def scalars(self): return self
                def first(self): return None
            return R()

    spy = Spy()
    monkeypatch.setattr(retrieval, "get_embeddings_provider", lambda: spy)
    monkeypatch.setattr(cache_service, "get_embeddings_provider", lambda: spy)
    await retrieval.retrieve_chunks(DB(), "my question", "s", "std", None, "english")
    await cache_service.store_answer(DB(), "s", "std", None, "english", "my question", "a", [])
    await cache_service.find_cached_answer(DB(), "s", "std", None, "english", "my question")
    assert calls and all(kind == "query" for kind, _ in calls), calls
