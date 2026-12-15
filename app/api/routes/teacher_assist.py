"""POST /v1/teacher/assist -- the endpoint the ERP's Teacher AI screens call.

The same shape as /v1/student/assist: the app's {prompt, contextType} plus the class scope the ERP
knows (optional; with it, lesson plans, quizzes and papers draw on the class's textbooks, published
lesson plans, past papers and marking schemes). The ERP proxies to this and returns `reply`.

Context types whose tool is not built yet answer 503 so the ERP falls back to its generic prompt.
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
from app.services.language import resolve_language
from app.services.tool_runner import ToolError, run_tool
from app.tools.assist_routes import PromptError
from app.tools.registry import get_tool
from app.tools.render import render_markdown
from app.tools.teacher_assist import CONTEXT_ROUTES, route_for

router = APIRouter(prefix="/v1/teacher")

PROVIDER = "ai_service"


@router.get("/context-types")
async def context_types(user: CurrentUser = Depends(require_roles("teacher"))) -> list[dict]:
    """Which contextType values this endpoint understands, and which are built yet."""
    return [
        {
            "contextType": key,
            "kind": route.kind,
            "target": route.target,
            "available": route.kind != "pending",
            "needs_records": route.needs_records,
            "uses_class_library": route.needs_class,
        }
        for key, route in CONTEXT_ROUTES.items()
    ]


@router.post("/assist")
async def assist(
    payload: AssistRequest,
    db: AsyncSession = Depends(get_db),
    llm: LLMProvider = Depends(get_llm),
    records: RecordsRepository | None = Depends(get_records),
    user: CurrentUser = Depends(require_roles("teacher")),
) -> dict[str, Any]:
    if not user.school_id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Token missing school context")

    context_type, route = route_for(payload.contextType)
    if route.kind == "pending":
        # Not built yet: 503 is the contract for "use your own fallback" (see the integration guide).
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"The AI service does not provide '{context_type}' yet",
        )

    prompt = (payload.prompt or payload.question or "").strip()
    language = payload.language or (resolve_language(payload.medium, None) if payload.medium else "en")
    spec = get_tool(route.target)
    try:
        try:
            tool_input = fit(route.build(prompt) if route.build else {}, spec.input_schema)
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
        "citations": citations(result["sources"]), "output": result["output"],
        # Suggestions that need a teacher's decision (grading) say so, for the screen to show.
        "needs_teacher_review": bool(result["output"].get("needs_teacher_review", False)),
    }
    if "data" in result:
        # The computed numbers and lists (records tools), including opaque student ids: the app joins
        # names back on its side. The narrative in `reply` never contains an id.
        body["data"] = result["data"]
    return body
