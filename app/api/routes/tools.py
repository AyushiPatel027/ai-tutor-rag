from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import CurrentUser, get_current_user
from app.db.base import get_db
from app.providers.llm.base import LLMProvider
from app.providers.llm.factory import get_llm_provider
from app.records.factory import get_records_repository
from app.records.repository import RecordsRepository
from app.services.tool_runner import ToolError, run_tool
from app.tools.registry import get_tool, list_tools

router = APIRouter(prefix="/v1")


def get_llm() -> LLMProvider:
    # A dependency (not a direct call) so tests can swap in a fake provider.
    return get_llm_provider()


def get_records() -> RecordsRepository | None:
    # Also a dependency so tests can supply a repository. None means "not configured".
    return get_records_repository()


class ToolRunRequest(BaseModel):
    tool_id: str
    input: dict[str, Any]
    language: Literal["en", "gu", "hi"] = "en"
    # Needed only by tools that search the class library.
    standard_id: str | None = None
    subject_id: str | None = None
    medium: str | None = None


@router.get("/tools")
async def tools_for_caller(user: CurrentUser = Depends(get_current_user)) -> list[dict]:
    """Tools the caller's role may run, with each tool's input schema (for the ERP team)."""
    return [
        {
            "id": t.id,
            "portal": t.portal,
            "title": t.title,
            "description": t.description,
            "grounded": t.grounded,
            "input_schema": t.input_schema,
        }
        for t in list_tools(role=user.role)
    ]


@router.post("/tools/run")
async def run(
    payload: ToolRunRequest,
    db: AsyncSession = Depends(get_db),
    llm: LLMProvider = Depends(get_llm),
    records: RecordsRepository | None = Depends(get_records),
    user: CurrentUser = Depends(get_current_user),
) -> dict:
    if not user.school_id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Token missing school context")
    spec = get_tool(payload.tool_id)
    if spec is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Unknown tool")
    try:
        return await run_tool(
            spec=spec,
            db=db,
            llm=llm,
            school_id=user.school_id,
            user_id=user.student_id,
            role=user.role,
            tool_input=payload.input,
            language=payload.language,
            standard_id=payload.standard_id,
            subject_id=payload.subject_id,
            medium=payload.medium,
            records=records,
        )
    except ToolError as exc:
        raise HTTPException(exc.status_code, detail=exc.detail) from exc
