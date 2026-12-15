"""POST /v1/admin/assist -- the endpoint the ERP's Admin AI screens call.

The same shape as the Student, Teacher and Parent endpoints: the app's {prompt, contextType}. Admin tools work
from what the administrator types, so no class scope is needed. Context types whose tool is not built yet
answer 503 so the ERP falls back to its own generic prompt.

Roles: `schooladmin` (the ERP's SCHOOLADMIN) and `admin`. SUPERADMIN and ACCOUNTANT reach the same screens in the
ERP but are not served here (see tools/admin.py).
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
from app.tools.admin_assist import CONTEXT_ROUTES, route_for
from app.tools.assist_routes import PromptError
from app.tools.registry import get_tool
from app.tools.render import render_markdown

router = APIRouter(prefix="/v1/admin")

PROVIDER = "ai_service"
ADMIN_ROLES = ("admin", "schooladmin")


@router.get("/context-types")
async def context_types(user: CurrentUser = Depends(require_roles(*ADMIN_ROLES))) -> list[dict]:
    """Which contextType values this endpoint understands, and which are built yet."""
    return [
        {
            "contextType": key,
            "kind": route.kind,
            "target": route.target,
            "available": route.kind != "pending",
            "needs_records": route.needs_records,
        }
        for key, route in CONTEXT_ROUTES.items()
    ]


@router.post("/assist")
async def assist(
    payload: AssistRequest,
    db: AsyncSession = Depends(get_db),
    llm: LLMProvider = Depends(get_llm),
    records: RecordsRepository | None = Depends(get_records),
    user: CurrentUser = Depends(require_roles(*ADMIN_ROLES)),
) -> dict[str, Any]:
    if not user.school_id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Token missing school context")

    context_type, route = route_for(payload.contextType)
    if route.kind == "pending":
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
            spec=spec, db=db, llm=llm, school_id=user.school_id, user_id=user.student_id, role=user.role,
            tool_input=tool_input, language=language, records=records, strict_scope=False,
        )
    except ToolError as exc:
        raise HTTPException(exc.status_code, detail=exc.detail) from exc

    reply = render_markdown(spec.id, result["output"], spec.output_schema)
    body: dict[str, Any] = {
        "reply": reply, "answer": reply, "provider": PROVIDER, "contextType": context_type,
        "tool_id": spec.id, "grounded": result["grounded"], "language": result["language"],
        "citations": citations(result["sources"]), "output": result["output"],
    }
    if "data" in result:
        body["data"] = result["data"]
    return body
