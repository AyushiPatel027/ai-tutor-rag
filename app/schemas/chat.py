import uuid
from typing import Literal

from pydantic import BaseModel, Field, field_validator

# Keep in sync with app/services/agent_service.MODE_PROMPTS and language.LANGUAGE_NAMES.
Mode = Literal["doubt", "teaching_assistant", "exam_prep"]
Language = Literal["en", "gu", "hi"]


class ChatRequest(BaseModel):
    standard_id: str
    subject_id: str | None = None
    # Language of instruction, e.g. "gujarati" | "english" -- selects which corpus is
    # searched and which script the answer comes back in (see app/services/language.py).
    medium: str
    question: str = Field(min_length=1, max_length=2000)
    session_id: uuid.UUID | None = None
    # Which tutor behaviour to use: Doubt Solver, Teaching Assistant or Exam Preparation.
    mode: Mode = "doubt"
    # Answer language. Omit to use the medium's own language.
    language: Language | None = None

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value


class Citation(BaseModel):
    chunk_id: str
    # The library document the passage came from; GET /v1/library/documents/{document_id}/file returns its original PDF.
    document_id: str | None = None
    content: str
    document_title: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    citations: list[Citation]
    # False when no class material was found and the answer came from general knowledge.
    grounded: bool = True
    mode: Mode = "doubt"
    language: Language = "en"
