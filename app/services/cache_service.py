"""Semantic + exact answer cache -- checked before any LLM/agent call.

Deliberately only consulted for the FIRST turn of a conversation (no prior chat history):
a follow-up like "explain more" or "what about the second one" is only answerable given the
preceding turns, which a cache keyed on the question text alone cannot capture. Serving a
cached answer for a contextual follow-up would silently ignore the conversation and give a
wrong (or just irrelevant) reply, which is worse than the cost of one extra LLM call -- see
HANDOVER_RAG_AGENT.md "Review items". app/services/chat_service.py enforces this by only
calling into this module when `history` is empty.
"""
import uuid
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AnswerCache
from app.providers.embeddings.factory import get_embeddings_provider

# Cosine distance cutoff for "close enough to reuse". Deliberately conservative (lower =
# stricter) -- a false cache hit serves a wrong answer silently, whereas a false miss just
# costs one normal LLM call. Tune down further if cache hits look too loose in practice.
MAX_CACHE_DISTANCE = 0.08


async def find_cached_answer(
    db: AsyncSession,
    school_id: str,
    standard_id: str,
    subject_id: str | None,
    medium: str,
    normalized_question: str,
    mode: str = "doubt",
    language: str = "en",
) -> dict | None:
    # mode and language are part of the scope: the same question has a different answer in
    # each tutor mode and answer language, so a hit must match both (alembic 0006).
    base_filters = [
        AnswerCache.school_id == school_id,
        AnswerCache.standard_id == standard_id,
        AnswerCache.medium == medium,
        AnswerCache.mode == mode,
        AnswerCache.language == language,
    ]
    if subject_id:
        base_filters.append(AnswerCache.subject_id == subject_id)

    # 1. Exact match first -- cheap, deterministic, no embedding call needed at all.
    exact_stmt = select(AnswerCache).where(
        *base_filters, AnswerCache.question_normalized == normalized_question
    )
    # .first(), not scalar_one_or_none(): two identical first-time questions asked at once both
    # miss and both store, so duplicates can exist -- that must not raise.
    row = (await db.execute(exact_stmt)).scalars().first()

    if row is None:
        # 2. Nearest-neighbor semantic match within the same scope.
        embeddings = get_embeddings_provider()
        query_vector = await embeddings.embed_query(normalized_question)
        distance_col = AnswerCache.question_embedding.cosine_distance(query_vector)
        semantic_stmt = (
            select(AnswerCache, distance_col.label("distance"))
            .where(*base_filters)
            .order_by(distance_col)
            .limit(1)
        )
        result = (await db.execute(semantic_stmt)).first()
        if result is None or result.distance > MAX_CACHE_DISTANCE:
            return None
        row = result[0]

    row.hit_count += 1
    row.last_used_at = datetime.now(timezone.utc)
    await db.commit()
    return {"answer": row.answer, "citations": row.citations or []}


async def store_answer(
    db: AsyncSession,
    school_id: str,
    standard_id: str,
    subject_id: str | None,
    medium: str,
    normalized_question: str,
    answer: str,
    citations: list[dict],
    mode: str = "doubt",
    language: str = "en",
) -> None:
    embeddings = get_embeddings_provider()
    vector = await embeddings.embed_query(normalized_question)
    db.add(
        AnswerCache(
            id=uuid.uuid4(),
            school_id=school_id,
            standard_id=standard_id,
            subject_id=subject_id,
            medium=medium,
            mode=mode,
            language=language,
            question_normalized=normalized_question,
            question_embedding=vector,
            answer=answer,
            citations=citations,
        )
    )
    await db.commit()
