"""Request model and helpers shared by the per-portal "assist" endpoints (/v1/student/assist,
/v1/teacher/assist): the app sends one free-text prompt plus a contextType."""
import uuid
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field, model_validator


class AssistRequest(BaseModel):
    # What the app already sends the ERP.
    prompt: str | None = Field(default=None, max_length=12000)
    question: str | None = Field(default=None, max_length=12000)  # the ERP accepts either
    contextType: str | None = Field(default=None, max_length=80)
    # Class scope, filled in by the ERP. Optional: without it the answer is general-knowledge
    # (grounded=false) instead of textbook-based.
    standard_id: str | None = Field(default=None, validation_alias=AliasChoices("standard_id", "standardId"))
    subject_id: str | None = Field(default=None, validation_alias=AliasChoices("subject_id", "subjectId"))
    medium: str | None = None
    # Parent screens: which linked child (the ERP's id). Optional: the primary child is used. Ignored elsewhere.
    child_id: str | None = Field(default=None, max_length=100, validation_alias=AliasChoices("child_id", "childId"))
    language: Literal["en", "gu", "hi"] | None = None
    session_id: uuid.UUID | None = Field(default=None, validation_alias=AliasChoices("session_id", "sessionId"))

    @model_validator(mode="after")
    def need_text(self) -> "AssistRequest":
        if not ((self.prompt or "").strip() or (self.question or "").strip()):
            raise ValueError("prompt or question is required")
        return self


def fit(tool_input: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """The app allows long free text; each tool field has its own maximum. Keep the start of an
    over-long text rather than rejecting the whole request."""
    props = schema.get("properties", {})
    out = dict(tool_input)
    for key, value in tool_input.items():
        limit = props.get(key, {}).get("maxLength")
        if isinstance(value, str) and limit and len(value) > limit:
            out[key] = value[:limit]
    return out


def citations(sources: list[dict]) -> list[dict]:
    return [
        {"chunk_id": s["chunk_id"], "document_title": s["document_title"], **({"document_id": s["document_id"]} if s.get("document_id") else {})}
        for s in sources
    ]
