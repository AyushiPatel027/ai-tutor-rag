from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import CurrentUser, get_current_user
from app.db.base import get_db
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chat_service import ask_question

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
) -> ChatResponse:
    if not user.school_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Token missing school context"
        )

    result = await ask_question(
        db=db,
        school_id=user.school_id,
        student_id=user.student_id,
        standard_id=payload.standard_id,
        subject_id=payload.subject_id,
        medium=payload.medium,
        question=payload.question,
        session_id=payload.session_id,
        mode=payload.mode,
        language=payload.language,
    )
    return ChatResponse(**result)
