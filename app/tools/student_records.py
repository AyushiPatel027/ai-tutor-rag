"""Student-portal tools that read the student's own school records (the 'needs school data'
group): weak-subject analysis, improvement plan, progress outlook, class reminders.

Each one computes its numbers in code (app/analytics/student.py) from a RecordsRepository,
scoped to the caller's own school and student id. The model, where used, only explains the
finished JSON. Which repository is behind it (fake demo data, or the ERP's read-only views) is
a deployment setting -- see app/records/factory.py.
"""
from typing import Any

from app.analytics import student as analytics
from app.records.repository import NoRecordsError
from app.tools.context import ComputeContext
from app.tools.registry import register
from app.tools.schema import array, integer, obj, text
from app.tools.spec import ToolSpec

STUDENT = frozenset({"student"})

_NARRATION_RULES = (
    "Speak directly to the student in a warm, encouraging, practical tone. Never alarm or shame "
    "them. These are signs to act on, not a verdict on them. Do not predict exact marks."
)


# --- compute steps ------------------------------------------------------------------------


async def _marks_analysis(ctx: ComputeContext, tool_input: dict[str, Any]) -> dict[str, Any]:
    rows = await ctx.records.get_assessments(ctx.school_id, ctx.student_id)
    result = analytics.weak_subject_analysis(rows, tool_input.get("subject"))
    if not result["has_data"]:
        raise NoRecordsError(
            "No marks found for that subject" if tool_input.get("subject") else "No marks are recorded yet"
        )
    return result


async def _improvement_data(ctx: ComputeContext, tool_input: dict[str, Any]) -> dict[str, Any]:
    result = await _marks_analysis(ctx, {})
    return {
        **result,
        "plan_weeks": tool_input.get("weeks", 4),
        "hours_per_week": tool_input.get("hours_per_week"),
    }


def _improvement_queries(tool_input: dict[str, Any], data: dict[str, Any]) -> list[str]:
    """Search the library for the weakest subjects (or the lowest one if none is weak)."""
    names = [w["subject"] for w in data["weak_subjects"][:3]] or [data["subjects"][0]["subject"]]
    return names


async def _progress_data(ctx: ComputeContext, tool_input: dict[str, Any]) -> dict[str, Any]:
    marks = await ctx.records.get_assessments(ctx.school_id, ctx.student_id)
    attendance = await ctx.records.get_attendance(ctx.school_id, ctx.student_id)
    result = analytics.progress_outlook(marks, attendance, ctx.today)
    if not result["has_data"]:
        raise NoRecordsError("No marks are recorded yet")
    return result


async def _reminder_data(ctx: ComputeContext, tool_input: dict[str, Any]) -> dict[str, Any]:
    slots = await ctx.records.get_timetable(ctx.school_id, ctx.student_id)
    if not slots:
        raise NoRecordsError("No timetable is recorded for this student yet")
    lead = tool_input.get("lead_minutes", 15)
    days = tool_input.get("days", 1)
    items = analytics.upcoming_reminders(slots, ctx.now, lead, days)
    return {
        "lead_minutes": lead,
        "days": days,
        "reminders": items,
        "count": len(items),
        # This tool works out WHAT to remind and WHEN. Sending is done by the app's
        # notification system (see the alerts step), so nothing has been sent here.
        "delivery": "not_sent",
    }


# --- tool specs ---------------------------------------------------------------------------

register(
    ToolSpec(
        id="student.weak_subject_analysis",
        portal="student",
        title="Weak Subject Analysis",
        description="Finds the student's weaker subjects from their recorded marks and explains why.",
        roles=STUDENT,
        compute=_marks_analysis,
        system_prompt=(
            "You explain the student's marks analysis. For each subject in weak_subjects, say in "
            "plain words why it is flagged (use its reasons) and give 2-3 concrete things to try. "
            "Mention strong_subjects as strengths. If weak_subjects is empty, say that no subject "
            "needs urgent attention and suggest how to keep improving. " + _NARRATION_RULES
        ),
        input_schema={
            "type": "object",
            "properties": {"subject": {"type": "string", "minLength": 1, "maxLength": 80}},
            "required": [],
            "additionalProperties": False,
        },
        output_schema=obj(
            summary=text(),
            weak_subjects=array(obj(subject=text(), why=text(), suggestions=array(text()))),
            strengths=array(text()),
            next_steps=array(text()),
        ),
    )
)

register(
    ToolSpec(
        id="student.improvement_plan",
        portal="student",
        title="Personalized Improvement Plan",
        description="Builds a week-by-week plan to improve the student's weakest subjects.",
        roles=STUDENT,
        compute=_improvement_data,
        grounded=True,
        grounding_optional=True,
        queries_from_data=_improvement_queries,
        system_prompt=(
            "Write a week-by-week improvement plan covering plan_weeks weeks, focused on the "
            "subjects in weak_subjects (or, if there are none, on the lowest-average subject and "
            "keeping the rest strong). Each week has a focus, 2-4 specific actions and a small "
            "checkpoint the student can self-check. If hours_per_week is given, keep the plan "
            "within it. When CLASS_MATERIAL is given, name the relevant chapters or topics from "
            "it. " + _NARRATION_RULES
        ),
        input_schema={
            "type": "object",
            "properties": {
                "weeks": {"type": "integer", "minimum": 1, "maximum": 12},
                "hours_per_week": {"type": "number", "minimum": 1, "maximum": 40},
            },
            "required": [],
            "additionalProperties": False,
        },
        output_schema=obj(
            summary=text(),
            weekly_plan=array(
                obj(week=integer(), focus=text(), actions=array(text()), checkpoint=text())
            ),
            study_tips=array(text()),
        ),
    )
)

register(
    ToolSpec(
        id="student.progress_prediction",
        portal="student",
        title="Student Progress Prediction",
        description="Shows a risk band (low / medium / high) from marks trend and attendance, with reasons.",
        roles=STUDENT,
        compute=_progress_data,
        system_prompt=(
            "You explain the student's progress outlook. The band in COMPUTED_DATA is final: state "
            "it as given (low, medium, high, or insufficient_data) and never change it. Explain it "
            "using the factors, say what would help, and finish with genuine encouragement. If the "
            "band is insufficient_data, say more exams are needed before a trend can be seen. "
            "Remind them this is guidance and not a prediction of their marks. " + _NARRATION_RULES
        ),
        input_schema={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        output_schema=obj(
            summary=text(),
            reasons=array(text()),
            what_helps=array(text()),
            encouragement=text(),
        ),
    )
)

register(
    ToolSpec(
        id="student.schedule_reminders",
        portal="student",
        title="Schedule Reminders",
        description="Works out reminder times for the student's upcoming classes from their timetable.",
        roles=STUDENT,
        compute=_reminder_data,
        uses_llm=False,
        system_prompt="",
        input_schema={
            "type": "object",
            "properties": {
                "lead_minutes": {"type": "integer", "minimum": 5, "maximum": 120},
                "days": {"type": "integer", "minimum": 1, "maximum": 7},
            },
            "required": [],
            "additionalProperties": False,
        },
        output_schema=obj(
            lead_minutes=integer(),
            days=integer(),
            reminders=array(
                obj(
                    subject=text(),
                    start=text(),
                    end=text(),
                    remind_at=text(),
                    room=text(),
                    teacher=text(),
                )
            ),
            count=integer(),
            delivery=text(),
        ),
    )
)
