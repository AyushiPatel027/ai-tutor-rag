"""POST /v1/student/assist -- the endpoint the ERP's Student AI screens call.

Same request shape the Flutter app already sends the ERP ({prompt, contextType}), plus the class
scope the ERP knows (standard_id, subject_id, medium). The ERP backend proxies to this and returns
`reply` to the app unchanged. Everything else in the response is for screens that want more than
text (sources, the structured output, computed numbers for charts).
"""
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.assist_models import AssistRequest, citations, fit
from app.api.deps import CurrentUser, require_roles
from app.api.routes.tools import get_llm, get_records
from app.db.base import get_db
from app.providers.llm.base import LLMProvider
from app.records.repository import RecordsRepository
from app.services.chat_service import ask_question
from app.services.language import resolve_language
from app.services.tool_runner import ToolError, run_tool
from app.tools.registry import get_tool
from app.tools.render import render_markdown
from app.tools.student_assist import CONTEXT_ROUTES, PromptError, route_for

router = APIRouter(prefix="/v1/student")

PROVIDER = "ai_service"


_fit = fit
_citations = citations


@router.get("/context-types")
async def context_types(user: CurrentUser = Depends(require_roles("student"))) -> list[dict]:
    """Which contextType values this endpoint understands and what answers each one."""
    return [
        {
            "contextType": key,
            "kind": route.kind,
            "target": route.target,
            "needs_records": route.needs_records,
            "uses_class_textbooks": route.needs_class,
        }
        for key, route in CONTEXT_ROUTES.items()
    ]


@router.post("/assist")
async def assist(
    payload: AssistRequest,
    db: AsyncSession = Depends(get_db),
    llm: LLMProvider = Depends(get_llm),
    records: RecordsRepository | None = Depends(get_records),
    user: CurrentUser = Depends(require_roles("student")),
) -> dict[str, Any]:
    if not user.school_id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Token missing school context")

    context_type, route = route_for(payload.contextType)
    prompt = (payload.prompt or payload.question or "").strip()
    language = payload.language or (resolve_language(payload.medium, None) if payload.medium else "en")
    has_class = bool(payload.standard_id and payload.medium)

    try:
        if route.kind == "chat" and has_class:
            result = await ask_question(
                db=db, school_id=user.school_id, student_id=user.student_id,
                standard_id=payload.standard_id, subject_id=payload.subject_id, medium=payload.medium,
                question=prompt, session_id=payload.session_id, mode=route.target,
                language=payload.language,
            )
            return {
                "reply": result["answer"], "answer": result["answer"], "provider": PROVIDER,
                "contextType": context_type, "mode": route.target, "grounded": result["grounded"],
                "language": result["language"], "citations": result["citations"],
                "session_id": result["session_id"],
                "cached": result.get("cached", False),
            }

        if route.kind == "chat":
            # No class known: a textbook tutor has nothing to search, so answer as the general helper.
            route = CONTEXT_ROUTES["general"]

        spec = get_tool(route.target)
        try:
            tool_input = _fit(route.build(prompt) if route.build else {}, spec.input_schema)
        except PromptError as exc:
            raise ToolError(422, str(exc)) from exc
        result = await run_tool(
            spec=spec, db=db, llm=llm, school_id=user.school_id, user_id=user.student_id,
            role=user.role, tool_input=tool_input, language=language,
            standard_id=payload.standard_id, subject_id=payload.subject_id, medium=payload.medium,
            records=records, strict_scope=False,
        )
    except ToolError as exc:
        raise HTTPException(exc.status_code, detail=exc.detail) from exc

    reply = render_markdown(spec.id, result["output"], spec.output_schema)
    body: dict[str, Any] = {
        "reply": reply, "answer": reply, "provider": PROVIDER, "contextType": context_type,
        "tool_id": spec.id, "grounded": result["grounded"], "language": result["language"],
        "citations": _citations(result["sources"]), "output": result["output"],
    }
    if "data" in result:
        body["data"] = result["data"]
    return body
