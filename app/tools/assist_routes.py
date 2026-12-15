"""Shared building blocks for the per-portal contextType -> tool tables (student_assist.py,
teacher_assist.py)."""
from collections.abc import Callable
from dataclasses import dataclass

MIN_PASTED_CHARS = 20


class PromptError(ValueError):
    """The free text cannot be used for this context type (shown to the user)."""


@dataclass(frozen=True)
class ContextRoute:
    # "tool"    -> run a registry tool
    # "chat"    -> the textbook tutor (/chat modes)
    # "pending" -> no tool yet: answers 503 so the ERP falls back to its own generic prompt
    kind: str
    target: str  # tool id, /chat mode, or (pending) the planned tool's name
    build: Callable[[str], dict] | None = None  # free text -> tool input (tools only)
    needs_records: bool = False  # reads the user's / class's records
    needs_class: bool = False  # answers from the class's textbooks when it knows the class


def field(name: str) -> Callable[[str], dict]:
    return lambda prompt: {name: prompt}


def min_text(name: str, what: str, minimum: int = MIN_PASTED_CHARS) -> Callable[[str], dict]:
    """Free text that must be a real paste (a paper, notes, a student's work), not a few words."""

    def build(prompt: str) -> dict:
        if len(prompt) < minimum:
            raise PromptError(f"Paste at least {minimum} characters of {what}.")
        return {name: prompt}

    return build
