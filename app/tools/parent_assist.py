"""How the ERP's Parent AI screens map onto this service.

The app sends ONE free-text `prompt` plus a `contextType` (backend-school `parent.ai.handlers.js`
-> PARENT_AI_CONTEXT_TYPES, and `parent_ai_catalog.dart`) and optionally a `childId`. This table says,
for each contextType, which tool answers it. Unknown context types are treated as "general", exactly as
the ERP does.

Eight of the fifteen read the child's own records (marks, attendance, fees, calendar, teacher notes). They
ignore the free text: today the screens ask the parent to PASTE marks or attendance, but the school already
has them. Until a records source is connected they answer 503, and the ERP should fall back to its current
generic prompt, which keeps working with what the parent pastes.
"""
from app.tools.assist_routes import ContextRoute, field, min_text

_REQUEST = field("request")


def _nothing(prompt: str) -> dict:
    return {}


def _text(tool_id: str, *, needs_class: bool = False, paste: str | None = None) -> ContextRoute:
    build = min_text("request", paste) if paste else _REQUEST
    return ContextRoute("tool", tool_id, build, needs_class=needs_class)


def _records(tool_id: str, *, needs_class: bool = False) -> ContextRoute:
    return ContextRoute("tool", tool_id, _nothing, needs_records=True, needs_class=needs_class)


CONTEXT_ROUTES: dict[str, ContextRoute] = {
    # --- from what the parent types ---------------------------------------------------------------
    "general": _text("parent.helper"),
    "message_summarization": _text("parent.message_summarization", paste="the message"),
    "parent_teacher_communication": _text("parent.teacher_communication"),
    "homework_support_suggestions": _text("parent.homework_support"),
    "learning_resource_recommendations": _text("parent.resource_recommendations", needs_class=True),
    "book_recommendations": _text("parent.book_recommendations"),
    "career_guidance": _text("parent.career_guidance"),
    # --- from the child's own records ---------------------------------------------------------------
    "progress_insights": _records("parent.progress_insights"),
    "weak_subject_detection": _records("parent.weak_subject_detection"),
    "marks_analysis": _records("parent.marks_analysis"),
    "improvement_plans": _records("parent.improvement_plans", needs_class=True),
    "behavior_analysis": _records("parent.behavior_analysis"),
    "attendance_alerts": _records("parent.attendance_alerts"),
    "fee_exam_event_reminders": _records("parent.fee_exam_event_reminders"),
    "event_notifications": _records("parent.event_notifications"),
}


def route_for(context_type: str | None) -> tuple[str, ContextRoute]:
    """(canonical contextType, route). Unknown or missing -> general, like the ERP."""
    key = (context_type or "general").strip().lower()
    if key not in CONTEXT_ROUTES:
        key = "general"
    return key, CONTEXT_ROUTES[key]
