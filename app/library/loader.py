"""Writes extracted library documents into the database: chunk, embed, store.

Safe to re-run: a file whose sha256 is already loaded for the school is skipped. Each document is
committed on its own, so an interruption loses at most the document in progress.

Vectors from different embedding models are not comparable (even at the same dimension), so
check_embedding_consistency() refuses to add vectors from a model that differs from what the
school's documents already use.
"""
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.models import Document, DocumentChunk
from app.library.extract import ExtractedDoc
from app.library.manifest import LibraryEntry
from app.providers.embeddings.base import EmbeddingsProvider
from app.providers.storage.base import StorageProvider
from app.services.chunking import chunk_text, chunk_text_smart

EMBED_BATCH = 64


class EmbeddingBudgetExceeded(Exception):
    """The embedding token cap for this run has been reached; nothing more was embedded."""


class EmbeddingModelMismatch(Exception):
    """The database already holds vectors from a different embedding model."""


async def check_embedding_consistency(db: AsyncSession, school_id: str, model_name: str) -> None:
    result = await db.execute(
        select(Document.embedding_model).where(Document.school_id == school_id).distinct()
    )
    others = {m for (m,) in result.all() if m is not None and m != model_name}
    if others:
        raise EmbeddingModelMismatch(
            f"'{school_id}' already has vectors from {sorted(others)}, but the active model is "
            f"'{model_name}'. Mixing models makes search results meaningless. Re-embed everything "
            "with one model (delete and reload), or load into a different tenant."
        )


def _same_copy(school_id: str, sha256: str, standard_id: str, medium: str, subject_id: str):
    """One PDF can legitimately be filed under several boards/mediums/subjects (a book DIKSHA lists
    under both CBSE English and CBSE Hindi). Retrieval is scoped by standard, subject and medium, so
    each of those filings needs its own copy: identity is the file hash *and* that scope."""
    return (
        Document.school_id == school_id,
        Document.source_sha256 == sha256,
        Document.standard_id == standard_id,
        Document.medium == medium,
        Document.subject_id == subject_id,
    )


async def is_loaded(
    db: AsyncSession, school_id: str, sha256: str, standard_id: str, medium: str, subject_id: str
) -> bool:
    result = await db.execute(
        select(Document.id).where(*_same_copy(school_id, sha256, standard_id, medium, subject_id))
    )
    return result.first() is not None


async def delete_loaded(
    db: AsyncSession, school_id: str, sha256: str, standard_id: str, medium: str, subject_id: str
) -> None:
    await db.execute(delete(Document).where(*_same_copy(school_id, sha256, standard_id, medium, subject_id)))
    await db.commit()


async def _embed_all(
    embeddings: EmbeddingsProvider, chunks: list[str], max_tokens: int | None = None
) -> list[list[float]]:
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), EMBED_BATCH):
        if max_tokens is not None and embeddings.tokens_used >= max_tokens:
            raise EmbeddingBudgetExceeded(f"{embeddings.tokens_used:,} tokens used, cap {max_tokens:,}")
        vectors.extend(await embeddings.embed_documents(chunks[start : start + EMBED_BATCH]))
    if len(vectors) != len(chunks):
        raise ValueError(f"embedding provider returned {len(vectors)} vectors for {len(chunks)} chunks")
    for vector in vectors:
        if len(vector) != settings.embedding_dim:
            raise ValueError(
                f"embedding has {len(vector)} dimensions but EMBEDDING_DIM is {settings.embedding_dim}; "
                "the vector columns were created with a different size (see CLAUDE.md)"
            )
    return vectors


async def load_document(
    db: AsyncSession,
    embeddings: EmbeddingsProvider,
    entry: LibraryEntry,
    extracted: ExtractedDoc,
    *,
    school_id: str,
    embedding_model: str,
    storage: StorageProvider | None = None,
    replace: bool = False,
    chunker: str = "smart",
    title_prefix: bool = True,
    max_embed_tokens: int | None = None,
) -> dict[str, Any]:
    """Returns {"status": "loaded" | "skipped" | "no_text", "chunks": int}."""
    scope = (entry.standard_id, entry.medium, entry.subject_id)
    if await is_loaded(db, school_id, entry.sha256, *scope):
        if not replace:
            return {"status": "skipped", "chunks": 0}
        await delete_loaded(db, school_id, entry.sha256, *scope)

    chunks = (chunk_text_smart if chunker == "smart" else chunk_text)(extracted.text)
    if not chunks:
        return {"status": "no_text", "chunks": 0}

    # Optionally embed the book and chapter title together with each chunk, so a chunk carries the
    # chapter it belongs to; the stored (and cited) text stays the plain chunk.
    to_embed = [f"{entry.title}\n{c}" for c in chunks] if title_prefix else chunks
    vectors = await _embed_all(embeddings, to_embed, max_embed_tokens)

    storage_key = None
    if storage is not None:
        storage_key = await storage.upload(entry.storage_key, entry.path.read_bytes(), "application/pdf")

    try:
        document = Document(
            title=entry.title,
            school_id=school_id,
            standard_id=entry.standard_id,
            subject_id=entry.subject_id,
            medium=entry.medium,
            board=entry.board,
            doc_type=entry.doc_type,
            source_filename=entry.filename,
            source_sha256=entry.sha256,
            embedding_model=embedding_model,
            storage_key=storage_key,
        )
        db.add(document)
        await db.flush()
        for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
            db.add(
                DocumentChunk(
                    document_id=document.id,
                    school_id=school_id,
                    standard_id=entry.standard_id,
                    subject_id=entry.subject_id,
                    medium=entry.medium,
                    doc_type=entry.doc_type,
                    chunk_index=index,
                    content=chunk,
                    embedding=vector,
                )
            )
        await db.commit()
    except Exception:
        await db.rollback()
        raise
    return {"status": "loaded", "chunks": len(chunks)}
