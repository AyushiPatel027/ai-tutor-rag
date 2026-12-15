"""How the ERP's Teacher AI screens map onto this service.

The app sends ONE free-text `prompt` plus a `contextType` (backend-school
`staff.handlers.js` -> postStaffAiAssist, and `teacher_ai_catalog.dart`). This table says, for each
contextType, which tool answers it. Unknown context types are treated as "general", exactly as the
ERP does.

Records contexts (class results, weak students, syllabus pace, workload, tasks, reminders) read the
teacher's own classes' records and answer 503 until a records source is connected. Context types whose
tool is not built yet are `pending` and also answer 503; both are the signal for the ERP to fall back
to its own generic prompt (what it does for everything today). See TEACHER_AI_PLAN.md.
"""
from app.tools.assist_routes import ContextRoute, field, min_text
from app.tools.engines import build_plagiarism, build_rooms

_REQUEST = field("request")


def _nothing(prompt: str) -> dict:
    return {}


def _tool(tool_id: str, *, needs_class: bool = False, paste: str | None = None) -> ContextRoute:
    build = min_text("request", paste) if paste else _REQUEST
    return ContextRoute("tool", tool_id, build, needs_class=needs_class)


def _records(tool_id: str, *, needs_class: bool = False) -> ContextRoute:
    """A tool that works from the teacher's own classes' records; the free text is not used, because
    which classes and students it covers comes from the school's records (assigned classes only)."""
    return ContextRoute("tool", tool_id, _nothing, needs_records=True, needs_class=needs_class)


def _pending(planned: str, *, records: bool = False) -> ContextRoute:
    return ContextRoute("pending", planned, None, needs_records=records)


CONTEXT_ROUTES: dict[str, ContextRoute] = {
    # --- built: work from what the teacher types ---------------------------------------------------
    "general": _tool("teacher.helper"),
    "teaching_assistant_chatbot": _tool("teacher.helper"),
    "homework": _tool("teacher.helper"),
    "lesson": _tool("teacher.lesson_plan", needs_class=True),
    "lesson_plan_generator": _tool("teacher.lesson_plan", needs_class=True),
    "lesson_generator": _tool("teacher.lesson_generator", needs_class=True),
    "teaching_suggestions": _tool("teacher.teaching_suggestions"),
    "quiz": _tool("teacher.quiz_generator", needs_class=True),
    "quiz_generator": _tool("teacher.quiz_generator", needs_class=True),
    "question_generator": _tool("teacher.question_generator", needs_class=True),
    "answer_explanation": _tool("teacher.answer_explanation", needs_class=True),
    "question_paper_generator": _tool("teacher.question_paper_generator", needs_class=True),
    "exam_difficulty_analyzer": _tool("teacher.exam_difficulty_analyzer", paste="the question paper"),
    "homework_checker": _tool("teacher.homework_checker", paste="the assignment and the student's work"),
    "assignment_improvement": _tool("teacher.assignment_improvement", paste="the assignment"),
    "auto_grading": _tool("teacher.auto_grading", paste="the rubric and the student's work"),
    "message_generator": _tool("teacher.message_generator"),
    "communication": _tool("teacher.message_generator"),
    "communication_suggestions": _tool("teacher.communication_suggestions"),
    "meeting_summarization": _tool("teacher.meeting_summarization", paste="the meeting notes"),
    "meeting_notes": _tool("teacher.meeting_summarization", paste="the meeting notes"),
    "message_summarization": _tool("teacher.meeting_summarization", paste="the messages"),
    "content_summarizer": _tool("teacher.content_summarizer", paste="text to summarize"),
    "learning_resource_recommendations": _tool("teacher.resource_recommendations", needs_class=True),
    "event_planning_suggestions": _tool("teacher.event_planning"),
    "book_recommendation": _tool("teacher.book_recommendations"),
    "career_guide": _tool("teacher.career_guide"),
    # --- built: read the teacher's own classes' records (T2) ---------------------------------------------
    "class_performance": _records("teacher.class_performance"),
    "performance_insights": _records("teacher.class_performance"),
    "academic_insights": _records("teacher.class_performance"),
    "marks_analysis": _records("teacher.marks_analysis"),
    "weak_student_detection": _records("teacher.weak_student_detection"),
    "student_progress_prediction": _records("teacher.student_progress_prediction"),
    "personalized_improvement_plans": _records("teacher.improvement_plan", needs_class=True),
    "improvement_plans": _records("teacher.improvement_plan", needs_class=True),
    "syllabus_completion_alerts": _records("teacher.syllabus_completion_alerts"),
    "workload_analysis": _records("teacher.workload_analysis"),
    "task_prioritization": _records("teacher.task_prioritization"),
    "schedule_reminders": _records("teacher.schedule_reminders"),
    "participation_analysis": _records("teacher.participation_analysis"),
    # --- engines (T3): work on what the teacher sends, no records needed -------------------------------------
    "plagiarism_detection": ContextRoute("tool", "teacher.plagiarism_check", build_plagiarism),
    "room_allocation_optimization": ContextRoute("tool", "teacher.room_allocation", build_rooms),
    # --- pending (T3): no data source, or a dedicated engine is still to be built --------------------------
    "teaching_performance_analysis": _pending("teaching performance analysis (needs observation data)", records=True),
    "demand_prediction": _pending("demand prediction", records=True),
}

ALIASES = {"book_recommendations": "book_recommendation"}


def route_for(context_type: str | None) -> tuple[str, ContextRoute]:
    """(canonical contextType, route). Unknown or missing -> general, like the ERP."""
    key = (context_type or "general").strip().lower()
    key = ALIASES.get(key, key)
    if key not in CONTEXT_ROUTES:
        key = "general"
    return key, CONTEXT_ROUTES[key]
