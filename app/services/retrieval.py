from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.models import Document, DocumentChunk
from app.providers.embeddings.factory import get_embeddings_provider
from app.services.tenancy import readable_school_ids


async def retrieve_chunks(
    db: AsyncSession,
    query: str,
    school_id: str,
    standard_id: str,
    subject_id: str | None,
    medium: str,
    top_k: int | None = None,
    max_distance: float | None = None,
    doc_types: tuple[str, ...] = ("textbook",),
) -> list[dict]:
    embeddings = get_embeddings_provider()
    query_vector = await embeddings.embed_query(query)
    top_k = top_k or settings.retrieval_top_k

    # school_id is the tenant boundary and is never optional -- callers must resolve it from
    # the caller's own JWT, never accept it as a client-supplied field (see app/api/deps.py).
    # subject_id is optional: some callers (e.g. a caller that only knows the student's
    # class, not which subject they're asking about) filter by standard_id alone and rely
    # on semantic similarity across all of that class's content to surface the right chunks.
    # medium is never optional -- Gujarati-medium and English-medium content for the same
    # standard_id/subject_id are different documents entirely (see alembic 0004); mixing them
    # would surface the wrong language's passages as "citations".
    # The caller's own school plus the shared curriculum library (see services/tenancy.py).
    # doc_types defaults to textbooks only, so a student's answers are not built from lesson
    # plans or exam papers unless a caller asks for those explicitly.
    filters = [
        DocumentChunk.school_id.in_(readable_school_ids(school_id)),
        DocumentChunk.standard_id == standard_id,
        DocumentChunk.medium == medium,
        DocumentChunk.doc_type.in_(doc_types),
    ]
    if subject_id:
        filters.append(DocumentChunk.subject_id == subject_id)

    # Cosine distance is scale-invariant, which suits sentence-transformers/OpenAI/Voyage
    # embeddings equally well without renormalizing per provider.
    distance = DocumentChunk.embedding.cosine_distance(query_vector).label("distance")
    stmt = (
        select(DocumentChunk, Document.title, distance)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(*filters)
        .order_by(distance)
        .limit(top_k)
    )
    result = await db.execute(stmt)

    cutoff = max_distance if max_distance is not None else settings.retrieval_max_distance
    return [
        {
            "chunk_id": str(chunk.id),
            "document_id": str(chunk.document_id),
            "content": chunk.content,
            "document_title": title,
            "distance": float(dist),
        }
        for chunk, title, dist in result.all()
        if cutoff is None or float(dist) <= cutoff
    ]
