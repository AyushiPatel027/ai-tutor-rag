"""Teacher-portal tools that read the teacher's own classes' records: class results, marks, weak and
at-risk students, progress outlook, improvement plans, syllabus pace, workload, tasks and reminders.

Each computes its numbers in code (app/analytics/teacher.py) from a RecordsRepository. The model, where
used, only explains the finished JSON, and is never allowed to repeat a student id (the app joins
names back on its side): `_no_ids_leaked` rejects a reply that does.

What a teacher can read is limited, in code, to the CLASSES assigned to them and, within a class, to
the SUBJECTS they teach there. A class id from the request that is not theirs looks exactly like a
class with no records.
"""
from dataclasses import dataclass
from typing import Any

from app.analytics import admin as aa
from app.analytics import teacher as ta
from app.records.models import ClassAssessment, ClassAttendanceDay
from app.records.repository import NoRecordsError
from app.tools.common import in_schema, str_field
from app.tools.context import ComputeContext
from app.tools.registry import register
from app.tools.schema import array, integer, obj, text
from app.tools.spec import ToolSpec

TEACHER = frozenset({"teacher"})

_NARRATION = (
    "Speak to the teacher in a practical, supportive tone. COMPUTED_DATA contains opaque student ids: "
    "NEVER write an id or a name in your answer; refer to groups and counts ('the 2 students below 40%'). "
    "Do not invent students, dates, marks or causes that are not in the data, and do not judge any child."
)

_CLASS_ID = {"class_id": str_field(100)}


# --- scope: which classes, subjects and rows a teacher may read ------------------------------------------


@dataclass
class ClassScope:
    class_id: str
    class_name: str
    subjects: list[str]
    assessments: list[ClassAssessment]
    attendance: list[ClassAttendanceDay]


async def _classes(ctx: ComputeContext, class_id: str | None) -> dict[str, tuple[str, set[str]]]:
    """{class_id: (class name, subjects this teacher teaches there)}, limited to the request if it names one."""
    assigned: dict[str, tuple[str, set[str]]] = {}
    for c in await ctx.records.get_teacher_classes(ctx.school_id, ctx.user_id):
        name, subjects = assigned.get(c.class_id, (c.class_name, set()))
        subjects.add(c.subject.lower())
        assigned[c.class_id] = (name, subjects)
    if not assigned:
        raise NoRecordsError("No classes are assigned to you yet")
    if class_id is not None:
        if class_id not in assigned:
            # The same answer for "not your class" and "no such class": never confirm a class exists.
            raise NoRecordsError("No records found for that class")
        assigned = {class_id: assigned[class_id]}
    return dict(list(assigned.items())[: ta.MAX_CLASSES])


async def _scopes(ctx: ComputeContext, tool_input: dict[str, Any]) -> list[ClassScope]:
    scopes = []
    for class_id, (name, subjects) in (await _classes(ctx, tool_input.get("class_id"))).items():
        rows = await ctx.records.get_class_assessments(ctx.school_id, class_id)
        scopes.append(ClassScope(
            class_id, name, sorted(subjects),
            [r for r in rows if r.subject.lower() in subjects],  # only the subjects this teacher teaches
            await ctx.records.get_class_attendance(ctx.school_id, class_id),
        ))
    return scopes


def _per_class(scopes: list[ClassScope], analyse) -> list[dict[str, Any]]:
    out = []
    for s in scopes:
        result = analyse(s)
        if result.get("has_data"):
            out.append({"class_id": s.class_id, "class_name": s.class_name, "subjects": s.subjects,
                        **{k: v for k, v in result.items() if k != "has_data"}})
    if not out:
        raise NoRecordsError("No marks are recorded for your classes yet")
    return out


def _find_student(scopes: list[ClassScope], student_id: str) -> ClassScope:
    for s in scopes:
        if any(a.student_id == student_id for a in s.assessments):
            return s
    raise NoRecordsError("No records found for that student")  # not in any of this teacher's classes


# --- compute steps -------------------------------------------------------------------------------------------


async def _class_performance(ctx, tool_input):
    scopes = await _scopes(ctx, tool_input)
    return {"as_of": ctx.today.isoformat(),
            "classes": _per_class(scopes, lambda s: ta.class_performance(s.assessments, s.attendance, ctx.today))}


async def _marks_analysis(ctx, tool_input):
    scopes = await _scopes(ctx, tool_input)
    return {"as_of": ctx.today.isoformat(), "classes": _per_class(scopes, lambda s: ta.marks_analysis(s.assessments))}


async def _weak_students(ctx, tool_input):
    scopes = await _scopes(ctx, tool_input)
    return {"as_of": ctx.today.isoformat(),
            "classes": _per_class(scopes, lambda s: ta.weak_students(s.assessments, s.attendance, ctx.today))}


async def _progress(ctx, tool_input):
    scopes = await _scopes(ctx, tool_input)
    student_id = tool_input.get("student_id")
    if student_id:
        scope = _find_student(scopes, student_id)
        outlook = ta.student_outlook(student_id, scope.assessments, scope.attendance, ctx.today)
        return {"as_of": ctx.today.isoformat(), "scope": "student", "class_name": scope.class_name, "student": outlook}
    return {"as_of": ctx.today.isoformat(), "scope": "class",
            "classes": _per_class(scopes, lambda s: ta.class_outlook(s.assessments, s.attendance, ctx.today))}


async def _improvement(ctx, tool_input):
    scopes = await _scopes(ctx, tool_input)
    base = {"as_of": ctx.today.isoformat(), "plan_weeks": tool_input.get("weeks", 4),
            "hours_per_week": tool_input.get("hours_per_week")}
    student_id = tool_input.get("student_id")
    if student_id:
        scope = _find_student(scopes, student_id)
        rows = [a for a in scope.assessments if a.student_id == student_id]
        flags = ta._student_flags(student_id, rows, [d for d in scope.attendance if d.student_id == student_id], ctx.today)
        summary = ta._student_summary(rows)
        return {**base, "scope": "student", "class_name": scope.class_name, "subjects": scope.subjects,
                "student": {"student_id": student_id, "average": round(summary["average"], 1),
                            "latest": round(summary["latest"], 1), "flags": flags}}
    classes = _per_class(scopes, lambda s: ta.weak_students(s.assessments, s.attendance, ctx.today))
    for c in classes:
        c["flagged"] = c["flagged"][:5]  # a group plan for the students who need it most
    return {**base, "scope": "group", "classes": classes}


def _improvement_queries(tool_input, data) -> list[str]:
    subjects = data["subjects"] if data["scope"] == "student" else [s for c in data["classes"] for s in c["subjects"]]
    return list(dict.fromkeys(subjects))[:3]


async def _syllabus(ctx, tool_input):
    out = []
    for class_id, (name, subjects) in (await _classes(ctx, tool_input.get("class_id"))).items():
        units = [u for u in await ctx.records.get_syllabus_progress(ctx.school_id, class_id)
                 if u.subject.lower() in subjects]
        status = ta.syllabus_status(units, ctx.today)
        if status["has_data"]:
            out.append({"class_id": class_id, "class_name": name, "subjects": status["subjects"]})
    if not out:
        raise NoRecordsError("No syllabus progress is recorded for your classes yet")
    return {"as_of": ctx.today.isoformat(), "classes": out}


async def _workload(ctx, tool_input):
    periods = await ctx.records.get_teacher_timetable(ctx.school_id, ctx.user_id)
    tasks = await ctx.records.get_teacher_tasks(ctx.school_id, ctx.user_id)
    result = ta.workload(periods, tasks, ctx.today)
    if not result["has_data"]:
        raise NoRecordsError("No timetable or tasks are recorded for you yet")
    return {"as_of": ctx.today.isoformat(), **{k: v for k, v in result.items() if k != "has_data"}}


async def _tasks(ctx, tool_input):
    result = ta.prioritize_tasks(await ctx.records.get_teacher_tasks(ctx.school_id, ctx.user_id), ctx.today)
    if not result["has_data"]:
        raise NoRecordsError("No tasks are recorded for you yet")
    return {k: v for k, v in result.items() if k != "has_data"}


async def _reminders(ctx, tool_input):
    periods = await ctx.records.get_teacher_timetable(ctx.school_id, ctx.user_id)
    tasks = await ctx.records.get_teacher_tasks(ctx.school_id, ctx.user_id)
    if not periods and not tasks:
        raise NoRecordsError("No timetable or tasks are recorded for you yet")
    return ta.teacher_reminders(periods, tasks, ctx.now, tool_input.get("lead_minutes", 15), tool_input.get("days", 1))


async def _participation(ctx, tool_input):
    classes = await _classes(ctx, tool_input.get("class_id"))
    events = [e for e in await ctx.records.get_event_participation(ctx.school_id) if e.class_id in classes]
    out = aa.participation_overview(events)
    if not out["has_data"]:
        raise NoRecordsError("No event participation is recorded for your classes yet")
    return {k: v for k, v in out.items() if k != "has_data"}


# --- keeping ids out of the narrative ----------------------------------------------------------------------------


def _collect_ids(value: Any, out: set[str]) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            if k == "student_id" and isinstance(v, str):
                out.add(v)
            elif k == "student_ids" and isinstance(v, list):
                out.update(i for i in v if isinstance(i, str))
            else:
                _collect_ids(v, out)
    elif isinstance(value, list):
        for item in value:
            _collect_ids(item, out)


def _strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def _no_ids_leaked(output: dict[str, Any], data: dict[str, Any]) -> str | None:
    ids: set[str] = set()
    _collect_ids(data, ids)
    for s in _strings(output):
        for i in ids:
            if i in s:
                return "the reply repeats a student id"
    return None


# --- tool specs --------------------------------------------------------------------------------------------------


def _llm_tool(tool_id, title, description, prompt, compute, schema_in, schema_out, **extra) -> ToolSpec:
    return register(ToolSpec(
        id=tool_id, portal="teacher", title=title, description=description, roles=TEACHER,
        compute=compute, check_against_data=_no_ids_leaked, system_prompt=prompt + " " + _NARRATION,
        input_schema=schema_in, output_schema=schema_out, **extra))


_OPTIONAL_CLASS = in_schema([], **_CLASS_ID)

_llm_tool(
    "teacher.class_performance", "Class Performance Insights",
    "Class averages, trend, score spread, pass line and attendance for the teacher's classes, explained.",
    "You explain class-level performance: strengths, gaps, and a short remediation roadmap for each class in "
    "COMPUTED_DATA (use the exam means and trend, the score distribution, how many are below or near the pass "
    "mark, and attendance).",
    _class_performance, _OPTIONAL_CLASS,
    obj(summary=text(), strengths=array(text()), gaps=array(text()),
        per_class=array(obj(class_name=text(), takeaway=text())), recommended_actions=array(text())))

_llm_tool(
    "teacher.marks_analysis", "Marks Analysis",
    "Per-exam statistics, top and bottom performers (by id), pass-risk group and trends for the teacher's classes.",
    "You help a teacher read their marks data: averages and spread, which exams were hardest, how many students "
    "are improving or declining, and who is close to the pass line (counts only). Finish with short next steps.",
    _marks_analysis, _OPTIONAL_CLASS,
    obj(summary=text(), observations=array(text()), pass_risk_note=text(), next_steps=array(text())))

_llm_tool(
    "teacher.weak_student_detection", "Weak Student Detection",
    "Flags students who are weak or at risk (marks, trend, attendance) with the reasons and an urgency level.",
    "You help a teacher understand which students are flagged and why, by pattern (low marks, falling results, "
    "low attendance) and urgency, then suggest supportive interventions for each group and a follow-up routine. "
    "Use the counts and the signals in the data; never name or identify an individual.",
    _weak_students, _OPTIONAL_CLASS,
    obj(summary=text(), patterns=array(text()),
        interventions=array(obj(group=text(), actions=array(text()))), follow_up=array(text())))

_llm_tool(
    "teacher.student_progress_prediction", "Student Progress Prediction",
    "A risk band (low, medium, high) for every student in the class, or the detail for one student, with reasons.",
    "You explain progress outlooks. The bands in COMPUTED_DATA are final: state them as given and never change "
    "them. Explain the factors, say what would help, and remind the teacher this is guidance, not a prediction of "
    "marks. If a band is insufficient_data, say more exams are needed.",
    _progress, in_schema([], student_id=str_field(100), **_CLASS_ID),
    obj(summary=text(), reasons=array(text()), what_helps=array(text()), follow_up=array(text())))

_llm_tool(
    "teacher.improvement_plan", "Personalized Improvement Plan",
    "A week-by-week plan for one student, or for the students who need it most in the teacher's class.",
    "Write a week-by-week improvement plan covering plan_weeks weeks for the student (or for the group of flagged "
    "students) in COMPUTED_DATA: weekly focus, 2-4 concrete actions, a self-check checkpoint, then teacher "
    "checkpoints and ways the family can support. Keep it within hours_per_week if given. When CLASS_MATERIAL is "
    "given, name its chapters or topics.",
    _improvement,
    in_schema([], student_id=str_field(100), weeks={"type": "integer", "minimum": 1, "maximum": 12},
              hours_per_week={"type": "number", "minimum": 1, "maximum": 40}, **_CLASS_ID),
    obj(summary=text(),
        weekly_plan=array(obj(week=integer(), focus=text(), actions=array(text()), checkpoint=text())),
        teacher_checkpoints=array(text()), family_support=array(text())),
    grounded=True, grounding_optional=True, queries_from_data=_improvement_queries)

_llm_tool(
    "teacher.syllabus_completion_alerts", "Syllabus Completion Alerts",
    "Syllabus progress against the plan for the teacher's classes: overdue and upcoming units, and a catch-up outline.",
    "You turn syllabus progress into alerts and a realistic catch-up outline. Use only the unit names and planned "
    "dates in COMPUTED_DATA: do not invent chapters, exam dates or completion percentages. Classes whose pace is "
    "'ahead' or 'on_track' need no catch-up plan, only a brief note.",
    _syllabus, _OPTIONAL_CLASS,
    obj(summary=text(), alerts=array(text()), catch_up_plan=array(obj(step=text(), action=text()))))

_llm_tool(
    "teacher.workload_analysis", "Workload Analysis",
    "Periods per day and week, back-to-back runs, tasks and flags, with practical ways to rebalance.",
    "You analyze the teacher's workload: where it is heavy (days over the guide limit, periods with no break, a "
    "heavy week, overdue tasks) and suggest realistic ways to redistribute or protect time. Use only what is in "
    "COMPUTED_DATA; do not propose changes that need information you were not given.",
    _workload, in_schema([]),
    obj(summary=text(), risks=array(text()), suggestions=array(text())))

_llm_tool(
    "teacher.participation_analysis", "Participation Analysis",
    "How many students of the teacher's classes took part in school events, by event and class, and ideas to raise it.",
    "You analyse event participation for the teacher's classes from COMPUTED_DATA: the overall rate, which events "
    "and classes are lowest, and which classes are below the threshold. Offer practical, encouraging ideas to "
    "raise participation, without singling out any child.",
    _participation, _OPTIONAL_CLASS,
    obj(summary=text(), observations=array(text()), low_participation_actions=array(text()), ideas=array(text())))

register(ToolSpec(
    id="teacher.task_prioritization", portal="teacher", title="Task Prioritization",
    description="Ranks the teacher's open tasks by urgency and importance, with the reason for each. No AI model involved.",
    roles=TEACHER, compute=_tasks, uses_llm=False, system_prompt="",
    input_schema=in_schema([]),
    output_schema=obj(
        open_tasks=integer(), overdue=integer(), due_today=integer(), minutes_overdue_and_today=integer(),
        tasks=array(obj(rank=integer(), title=text(), due=text(), bucket=text(), rationale=text(),
                        estimated_minutes=integer())))))

register(ToolSpec(
    id="teacher.schedule_reminders", portal="teacher", title="Schedule Reminders",
    description="Reminder times for the teacher's upcoming classes and tasks that fall due. Works out what and when; the app sends them.",
    roles=TEACHER, compute=_reminders, uses_llm=False, system_prompt="",
    input_schema=in_schema([], lead_minutes={"type": "integer", "minimum": 5, "maximum": 120},
                           days={"type": "integer", "minimum": 1, "maximum": 7}),
    output_schema=obj(
        lead_minutes=integer(), days=integer(),
        reminders=array(obj(kind=text(), title=text(), when=text(), remind_at=text(), detail=text())),
        count=integer(), delivery=text())))
