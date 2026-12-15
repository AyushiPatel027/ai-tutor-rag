"""How the ERP's Admin AI screens map onto this service.

The app sends ONE free-text `prompt` plus a `contextType` (backend-school `school.admin.ai.handlers.js`
-> ADMIN_AI_CONTEXT_TYPES, and `admin_ai_catalog.dart`). This table says, for each contextType, which tool
answers it. Unknown context types are treated as "general", exactly as the ERP does.

Eleven of the thirty work from what the administrator types. Sixteen read the school's own records (results,
attendance, staff, tasks, fees, admissions) and answer 503 until a records source is connected. One (room_allocation) is an
engine that works on the rooms and sessions the administrator sends as JSON. The last one (teaching_performance) is `pending`
on purpose: the endpoint answers 503, the cue for the ERP to fall back to its own generic prompt. See ADMIN_AI_PLAN.md.
"""
from app.tools.assist_routes import ContextRoute, field, min_text
from app.tools.engines import build_rooms

_REQUEST = field("request")


def _tool(tool_id: str, *, paste: str | None = None) -> ContextRoute:
    return ContextRoute("tool", tool_id, min_text("request", paste) if paste else _REQUEST)


def _nothing(prompt: str) -> dict:
    return {}


def _records(tool_id: str) -> ContextRoute:
    """A tool that reads the school's own records; the free text is not used, because what it covers (every
    class, every staff member) comes from the records."""
    return ContextRoute("tool", tool_id, _nothing, needs_records=True)


def _engine(tool_id: str, build) -> ContextRoute:
    """An engine that works on what the administrator sends (rooms and sessions as JSON)."""
    return ContextRoute("tool", tool_id, build)


def _pending(waiting_for: str) -> ContextRoute:
    return ContextRoute("pending", waiting_for, None, needs_records=True)


CONTEXT_ROUTES: dict[str, ContextRoute] = {
    # --- built: work from what the administrator types ---------------------------------------------
    "general": _tool("admin.helper"),
    "communication_suggestions": _tool("admin.communication_suggestions"),
    "message_generator": _tool("admin.message_generator"),
    "message_summarization": _tool("admin.message_summarization", paste="the messages or document"),
    "meeting_notes": _tool("admin.meeting_notes", paste="the meeting notes"),
    "content_summarizer": _tool("admin.content_summarizer", paste="text to summarize"),
    "parent_communication": _tool("admin.parent_communication"),
    "event_planning": _tool("admin.event_planning"),
    "admission_inquiry": _tool("admin.admission_inquiry"),
    "automated_reminders": _tool("admin.reminder_sequences"),
    "exam_difficulty_analyzer": _tool("admin.exam_difficulty_analyzer", paste="the question paper"),
    # --- built: school-wide student results (read the school's records) -----------------------------------------------------------
    "class_performance": _records("admin.class_performance"),
    "marks_analysis": _records("admin.marks_analysis"),
    "academic_insights": _records("admin.academic_insights"),
    "weak_student_detection": _records("admin.weak_student_detection"),
    "student_progress_prediction": _records("admin.student_progress_prediction"),
    "improvement_plans": _records("admin.improvement_plans"),
    "behavior_participation": _records("admin.behavior_participation"),
    "participation_analysis": _records("admin.participation_analysis"),
    # --- staff and operations (records tools built; teaching_performance and lesson_tracking pending) ---------------------------------------------------------------------
    "teacher_attendance_pattern": _records("admin.teacher_attendance_pattern"),
    "teacher_workload_alerts": _records("admin.teacher_workload_alerts"),
    "workload_analysis": _records("admin.workload_analysis"),
    "teaching_performance": _pending("left out on purpose: it compares people, so the school must first decide whether and how (see ADMIN_AI_PLAN.md)"),
    "syllabus_completion_alerts": _records("admin.syllabus_completion_alerts"),
    "lesson_tracking": _records("admin.lesson_tracking"),
    "task_prioritization": _records("admin.task_prioritization"),
    "performance_insights": _records("admin.performance_insights"),
    "report_generator": _records("admin.report_generator"),
    # --- engines (demand forecast built; room allocation pending) -------------------------------------------------------------------------
    "demand_prediction": _records("admin.demand_prediction"),
    "room_allocation": _engine("admin.room_allocation", build_rooms),
}


def route_for(context_type: str | None) -> tuple[str, ContextRoute]:
    """(canonical contextType, route). Unknown or missing -> general, like the ERP."""
    key = (context_type or "general").strip().lower()
    if key not in CONTEXT_ROUTES:
        key = "general"
    return key, CONTEXT_ROUTES[key]
