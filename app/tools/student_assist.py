"""How the ERP's Student AI screens map onto this service.

The app sends ONE free-text `prompt` plus a `contextType` (backend-school
`student.ai.handlers.js` -> STUDENT_AI_CONTEXT_TYPES, and `student_ai_catalog.dart`). This table
says, for each contextType, which tool (or /chat mode) answers it and how the free text becomes
that tool's input. Unknown context types are treated as "general", exactly as the ERP does.

Adding a new Student screen means adding a row here, not an endpoint.
"""
from app.tools.assist_routes import MIN_PASTED_CHARS, ContextRoute, PromptError, field, min_text

MIN_SUMMARY_CHARS = MIN_PASTED_CHARS
_field = field


def _summary(prompt: str) -> dict:
    return min_text("text", "text to summarize")(prompt)


def _nothing(prompt: str) -> dict:
    return {}


CONTEXT_ROUTES: dict[str, ContextRoute] = {
    "general": ContextRoute("tool", "student.helper", _field("message")),
    "lesson_generator": ContextRoute("tool", "student.lesson_generator", _field("topic"), needs_class=True),
    "quiz": ContextRoute("tool", "student.quiz_generator", _field("topic"), needs_class=True),
    "question_generator": ContextRoute("tool", "student.question_generator", _field("topic"), needs_class=True),
    "answer_explanation": ContextRoute("tool", "student.answer_explanation", _field("question"), needs_class=True),
    "learning_resource_recommendations": ContextRoute(
        "tool", "student.resource_recommendations", _field("topic"), needs_class=True
    ),
    "book_recommendations": ContextRoute("tool", "student.book_recommendations", _field("interests")),
    "content_summarizer": ContextRoute("tool", "student.content_summarizer", _summary),
    "career_guide": ContextRoute("tool", "student.career_guide", _field("interests")),
    "study_planner": ContextRoute("tool", "student.study_planner", _field("request")),
    "productivity_suggestions": ContextRoute("tool", "student.productivity_suggestions", _field("situation")),
    "revision_assistant": ContextRoute("tool", "student.revision_assistant", _field("topic"), needs_class=True),
    # Records tools: they work from the student's own recorded marks/attendance/timetable, so the
    # free text is not used. Until the ERP views exist they answer 503 and the ERP should fall
    # back to its own general prompt (which is what it does today).
    "weak_subject_analysis": ContextRoute("tool", "student.weak_subject_analysis", _nothing, needs_records=True),
    "improvement_plans": ContextRoute(
        "tool", "student.improvement_plan", _nothing, needs_records=True, needs_class=True
    ),
    "student_progress_prediction": ContextRoute(
        "tool", "student.progress_prediction", _nothing, needs_records=True
    ),
    "schedule_reminders": ContextRoute("tool", "student.schedule_reminders", _nothing, needs_records=True),
    # Curriculum Q&A: the textbook-grounded tutor (/chat), with history and a cache.
    "doubt_solver": ContextRoute("chat", "doubt", needs_class=True),
    "exam_preparation": ContextRoute("chat", "exam_prep", needs_class=True),
    # Not an ERP context type today: the app's "Teaching Assistant Chatbot" sends "general". Send
    # this value instead to get the textbook-grounded assistant.
    "teaching_assistant": ContextRoute("chat", "teaching_assistant", needs_class=True),
}

# Aliases the ERP uses for the same screen.
ALIASES = {"quiz_generator": "quiz"}


def route_for(context_type: str | None) -> tuple[str, ContextRoute]:
    """(canonical contextType, route). Unknown or missing -> general, like the ERP."""
    key = (context_type or "general").strip().lower()
    key = ALIASES.get(key, key)
    if key not in CONTEXT_ROUTES:
        key = "general"
    return key, CONTEXT_ROUTES[key]
