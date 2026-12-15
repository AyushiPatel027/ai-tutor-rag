"""POST /v1/parent/assist -- the endpoint the ERP's Parent AI screens call.

The same shape as the Student and Teacher endpoints: the app's {prompt, contextType} plus `child_id` (the ERP's
`childId`; the primary child when omitted) and, optionally, the class scope for textbook-based suggestions.
The ERP proxies to this and returns `reply`.

A parent can only ever read the children linked to their own account, and the service never needs the child's
name: send the child's id, not the name, class label or roll number the ERP's current handler puts in prompts.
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
from app.tools.parent_assist import CONTEXT_ROUTES, route_for
from app.tools.registry import get_tool
from app.tools.render import render_markdown

router = APIRouter(prefix="/v1/parent")

PROVIDER = "ai_service"


@router.get("/context-types")
async def context_types(user: CurrentUser = Depends(require_roles("parent"))) -> list[dict]:
    """Which contextType values this endpoint understands, and what answers each one."""
    return [
        {
            "contextType": key,
            "kind": route.kind,
            "target": route.target,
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
    user: CurrentUser = Depends(require_roles("parent")),
) -> dict[str, Any]:
    if not user.school_id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Token missing school context")

    context_type, route = route_for(payload.contextType)
    prompt = (payload.prompt or payload.question or "").strip()
    language = payload.language or (resolve_language(payload.medium, None) if payload.medium else "en")
    spec = get_tool(route.target)
    try:
        try:
            tool_input = route.build(prompt) if route.build else {}
        except PromptError as exc:
            raise ToolError(422, str(exc)) from exc
        if route.needs_records and payload.child_id:
            tool_input["child_id"] = payload.child_id  # checked against the parent's linked children in code
        result = await run_tool(
            spec=spec, db=db, llm=llm, school_id=user.school_id, user_id=user.student_id,
            role=user.role, tool_input=fit(tool_input, spec.input_schema), language=language,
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
    }
    if "data" in result:
        body["data"] = result["data"]  # the computed numbers and lists, for the app's own screens
    return body
