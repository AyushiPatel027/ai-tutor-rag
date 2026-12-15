import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.services.usage import with_usage_scope
from app.db.models import ChatMessage, ChatSession
from app.providers.llm.factory import get_llm_provider
from app.services.agent_service import run_agent
from app.services.cache_service import find_cached_answer, store_answer
from app.services.language import LANGUAGE_NAMES, normalize_question, resolve_language


# Prior turns sent to the model: the last 6 exchanges. Older turns are dropped so a long
# conversation can't grow the prompt (and the OpenAI bill) without bound.
MAX_HISTORY_MESSAGES = 12


@with_usage_scope(lambda a: {"feature": f"chat:{a.get('mode', 'doubt')}", "portal": "student", "school_id": a.get("school_id")})
async def ask_question(
    db: AsyncSession,
    school_id: str,
    student_id: str,
    standard_id: str,
    subject_id: str | None,
    medium: str,
    question: str,
    session_id: uuid.UUID | None = None,
    mode: str = "doubt",
    language: str | None = None,
) -> dict:
    # Explicit language wins; otherwise the language the question is written in, then the medium's own.
    language = resolve_language(medium, language, question)
    session = await db.get(ChatSession, session_id) if session_id is not None else None
    if session is not None and (
        session.school_id != school_id or session.student_id != student_id
    ):
        # A session_id from another tenant -- or from another student in the same school --
        # (forged, or just a stale/reused UUID) must never continue that conversation. Treat
        # it exactly like "no session found" rather than erroring, which would confirm the
        # session_id exists at all.
        session = None
    if session is None:
        session = ChatSession(
            student_id=student_id, school_id=school_id, standard_id=standard_id,
            subject_id=subject_id, medium=medium,
        )
        db.add(session)
        await db.flush()
        history = []
    else:
        result = await db.execute(
            select(ChatMessage)
            .where(ChatMessage.session_id == session.id)
            .order_by(ChatMessage.created_at.desc())
            .limit(MAX_HISTORY_MESSAGES)
        )
        recent_first = result.scalars().all()
        history = [{"role": m.role, "content": m.content} for m in reversed(recent_first)]

    llm = get_llm_provider()
    normalized_question = await normalize_question(question, medium, llm)

    # Cache is only ever consulted on a fresh conversation turn (no prior history) -- see
    # app/services/cache_service.py module docstring for why follow-up turns always skip it.
    cache_result = None
    use_cache = not history and not settings.disable_answer_cache
    if use_cache:
        cache_result = await find_cached_answer(
            db, school_id, standard_id, subject_id, medium, normalized_question, mode, language
        )

    if cache_result is not None:
        answer, citations = cache_result["answer"], cache_result["citations"]
    else:
        agent_question = normalized_question
        if normalized_question != question.strip():
            # The question was translated only so the right textbooks are found; the student must still be answered
            # in the language they asked in, which a translated question would otherwise pull the model away from.
            agent_question = f"{normalized_question}\n\n(Write the answer in {LANGUAGE_NAMES[language]}.)"
        agent_result = await run_agent(
            db, llm, school_id, standard_id, subject_id, medium, agent_question, history,
            mode, language,
        )
        answer, citations = agent_result["answer"], agent_result["citations"]
        if use_cache:
            await store_answer(
                db, school_id, standard_id, subject_id, medium, normalized_question, answer,
                citations, mode, language,
            )

    db.add(ChatMessage(session_id=session.id, role="user", content=question))
    db.add(
        ChatMessage(
            session_id=session.id,
            role="assistant",
            content=answer,
            citations={"chunks": citations},
        )
    )
    await db.commit()

    return {
        "session_id": str(session.id),
        "answer": answer,
        "citations": citations,
        # True when the answer was built from retrieved class material. The app should show a
        # "not from your textbook" badge when false, rather than parsing the answer text.
        "grounded": bool(citations),
        "mode": mode,
        "language": language,
        # True when the answer was reused from the answer cache (no LLM call was made).
        "cached": cache_result is not None,
    }
