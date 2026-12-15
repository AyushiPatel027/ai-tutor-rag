"""Admin-portal tools that read school-wide records: results by class and subject, weak and at-risk students,
improvement focus, syllabus pace, staff attendance and workload, tasks, participation and behaviour counts,
fees and admissions KPIs, a report, and a demand forecast.

Each computes its numbers in code (app/analytics/admin.py) from a RecordsRepository. The model, where used,
only explains the finished JSON and is never allowed to repeat a student or staff id (the app joins names back
on its side): `_no_ids_leaked` rejects a reply that does. Three tools are rules-only and make no model call.

An administrator reads the whole school, so the only boundary is `school_id`, which comes from the token. A
class id from the request that is not in the school looks exactly like a class with no records.
"""
from datetime import timedelta
from typing import Any

from app.analytics import admin as aa
from app.analytics import teacher as ta
from app.records.repository import NoRecordsError
from app.tools.admin import ADMIN
from app.tools.common import in_schema, str_field
from app.tools.registry import register
from app.tools.schema import array, integer, nullable_number, number, obj, text
from app.tools.spec import ToolSpec

_NARRATION = (
    "Speak to the school administrator in a practical, measured tone. COMPUTED_DATA contains opaque student and "
    "staff ids: NEVER write an id or a name in your answer; refer to groups and counts ('the 3 students with "
    "repeated notes'). Do not invent figures, dates, causes or policies that are not in the data. Describe "
    "patterns, never judge an individual child or staff member."
)

_CLASS_ID = {"class_id": str_field(100)}
_OPTIONAL_CLASS = in_schema([], **_CLASS_ID)
_NO_INPUT = in_schema([])


# --- loading -----------------------------------------------------------------------------------------------------


async def _classes(ctx, class_id: str | None):
    classes = await ctx.records.get_school_classes(ctx.school_id)
    if not classes:
        raise NoRecordsError("No classes are recorded for this school yet")
    if class_id is not None:
        classes = [c for c in classes if c.class_id == class_id]
        if not classes:
            # The same answer for "not a class here" and "no such class".
            raise NoRecordsError("No records found for that class")
    return classes[: aa.MAX_CLASSES]


async def _marks(ctx, tool_input: dict[str, Any]):
    out = []
    for cls in await _classes(ctx, tool_input.get("class_id")):
        out.append((cls,
                    await ctx.records.get_class_assessments(ctx.school_id, cls.class_id),
                    await ctx.records.get_class_attendance(ctx.school_id, cls.class_id)))
    return out


def _result(out: dict[str, Any], what: str, today=None) -> dict[str, Any]:
    if not out["has_data"]:
        raise NoRecordsError(f"No {what} are recorded for this school yet")
    data = {k: v for k, v in out.items() if k != "has_data"}
    return {"as_of": today.isoformat(), **data} if today is not None and "as_of" not in data else data


# --- compute steps -------------------------------------------------------------------------------------------------


async def _class_performance(ctx, tool_input):
    return _result(aa.class_overview(await _marks(ctx, tool_input), ctx.today), "marks", ctx.today)


async def _marks_analysis(ctx, tool_input):
    return _result(aa.marks_overview(await _marks(ctx, tool_input)), "marks", ctx.today)


async def _academic_insights(ctx, tool_input):
    return _result(aa.subject_insights(await _marks(ctx, tool_input)), "marks", ctx.today)


async def _weak_students(ctx, tool_input):
    return _result(aa.weak_overview(await _marks(ctx, tool_input), ctx.today), "marks", ctx.today)


async def _progress(ctx, tool_input):
    return _result(aa.outlook_overview(await _marks(ctx, tool_input), ctx.today), "marks", ctx.today)


async def _improvement(ctx, tool_input):
    out = _result(aa.improvement_focus(await _marks(ctx, tool_input), ctx.today), "marks", ctx.today)
    return {**out, "plan_weeks": tool_input.get("weeks", 4)}


def _improvement_queries(tool_input, data) -> list[str]:
    return list(dict.fromkeys(a["subject"] for a in data["focus_areas"] if a["needs_attention"]))[:3]


async def _syllabus(ctx, tool_input):
    per_class = [(c, await ctx.records.get_syllabus_progress(ctx.school_id, c.class_id))
                 for c in await _classes(ctx, tool_input.get("class_id"))]
    return _result(aa.syllabus_overview(per_class, ctx.today), "syllabus records")


async def _staff_attendance(ctx, tool_input):
    days = await ctx.records.get_staff_attendance(ctx.school_id)
    return _result(aa.staff_attendance_pattern(days, ctx.today), "staff attendance records")


async def _workload(ctx, tool_input):
    return _result(aa.staff_workload(await ctx.records.get_staff_assignments(ctx.school_id)), "teacher assignments")


async def _workload_with_tasks(ctx, tool_input):
    out = await _workload(ctx, tool_input)
    tasks = await ctx.records.get_admin_tasks(ctx.school_id, ctx.user_id)
    prioritised = ta.prioritize_tasks(tasks, ctx.today)
    if prioritised["has_data"]:
        out["admin_tasks"] = {"open": prioritised["open_tasks"], "overdue": prioritised["overdue"],
                              "due_today": prioritised["due_today"]}
    return out


async def _tasks(ctx, tool_input):
    result = ta.prioritize_tasks(await ctx.records.get_admin_tasks(ctx.school_id, ctx.user_id), ctx.today)
    if not result["has_data"]:
        raise NoRecordsError("No tasks are recorded for you yet")
    return {k: v for k, v in result.items() if k != "has_data"}


async def _participation(ctx, tool_input):
    return _result(aa.participation_overview(await ctx.records.get_event_participation(ctx.school_id)),
                   "event participation records")


async def _behaviour(ctx, tool_input):
    since = ctx.today - timedelta(days=aa.BEHAVIOUR_WINDOW_DAYS - 1)
    out = aa.behaviour_overview(await ctx.records.get_school_remarks(ctx.school_id, since=since),
                                await ctx.records.get_event_participation(ctx.school_id), ctx.today)
    return _result(out, "remarks or event participation records")


async def _lessons(ctx, tool_input):
    return _result(aa.lesson_tracking(await ctx.records.get_lesson_records(ctx.school_id), ctx.today),
                   "lesson plan records")


async def _kpis(ctx, tool_input):
    classes = await _classes(ctx, None)
    marks = [(c, await ctx.records.get_class_assessments(ctx.school_id, c.class_id), []) for c in classes]
    attendance = [d for c in classes for d in await ctx.records.get_class_attendance(ctx.school_id, c.class_id)]
    out = aa.school_kpis(
        aa.class_overview([(c, a, []) for c, a, _ in marks], ctx.today), attendance,
        await ctx.records.get_school_invoices(ctx.school_id), await ctx.records.get_admissions(ctx.school_id),
        ctx.today)
    return _result(out, "figures")


async def _forecast(ctx, tool_input):
    out = aa.demand_forecast(await ctx.records.get_admissions(ctx.school_id), ctx.today)
    if not out["has_data"]:
        raise NoRecordsError(f"At least {aa.MIN_YEARS_FOR_FORECAST} full years of admissions are needed for a forecast")
    return {k: v for k, v in out.items() if k != "has_data"}


# --- keeping ids out of the narrative --------------------------------------------------------------------------------

_ID_KEYS = {"student_id", "staff_id"}
_ID_LIST_KEYS = {"student_ids", "staff_ids"}


def _collect_ids(value: Any, out: set[str]) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            if k in _ID_KEYS and isinstance(v, str):
                out.add(v)
            elif k in _ID_LIST_KEYS and isinstance(v, list):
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
                return "the reply repeats a student or staff id"
    return None


# --- tool specs ---------------------------------------------------------------------------------------------------------


def _llm_tool(tool_id, title, description, prompt, compute, schema_in, schema_out, **extra) -> ToolSpec:
    return register(ToolSpec(
        id=tool_id, portal="admin", title=title, description=description, roles=ADMIN,
        compute=compute, check_against_data=_no_ids_leaked, system_prompt=prompt + " " + _NARRATION,
        input_schema=schema_in, output_schema=schema_out, **extra))


_llm_tool(
    "admin.class_performance", "Class Performance Insights",
    "Latest results, trend, pass line and attendance for every class, with the strongest and weakest classes, explained.",
    "You explain school-wide class performance from COMPUTED_DATA: which classes are strongest and weakest on the "
    "latest exam, which are declining, how many students are below or near the pass mark, and where attendance "
    "is low. Finish with a short remediation roadmap.",
    _class_performance, _OPTIONAL_CLASS,
    obj(summary=text(), strengths=array(text()), gaps=array(text()),
        class_highlights=array(obj(class_name=text(), takeaway=text())), recommended_actions=array(text())))

_llm_tool(
    "admin.marks_analysis", "Marks Analysis",
    "Per-exam school statistics, class averages and spread, and pass-risk counts, explained.",
    "You help an administrator read the school's marks: the school-wide exam trend, which classes have the highest "
    "and lowest averages, where results are most uneven, and how many students are close to the pass line "
    "(counts only). Finish with short next steps.",
    _marks_analysis, _OPTIONAL_CLASS,
    obj(summary=text(), observations=array(text()),
        classes_needing_attention=array(obj(class_name=text(), reason=text())), next_steps=array(text())))

_llm_tool(
    "admin.academic_insights", "Academic Insights",
    "Subject-by-subject results across the school: weakest subjects, differences between classes, and what to do.",
    "You give a principal's view of academics from COMPUTED_DATA: the weakest and strongest subjects, the subjects "
    "that are declining, and where one class lags well behind the others in the same subject (the gap between "
    "classes). Suggest a few school-level actions.",
    _academic_insights, _OPTIONAL_CLASS,
    obj(summary=text(), subject_findings=array(obj(subject=text(), finding=text())),
        class_gaps=array(text()), recommended_actions=array(text())))

_llm_tool(
    "admin.weak_student_detection", "Weak Student Detection",
    "How many students are flagged weak or at risk in each class, the main patterns, and supportive interventions.",
    "You help an administrator understand how many students are flagged and why, by class and by pattern (low "
    "marks, falling results, low attendance) and urgency. Suggest supportive interventions per group and a "
    "follow-up routine. Use counts and signals only; never identify an individual.",
    _weak_students, _OPTIONAL_CLASS,
    obj(summary=text(), patterns=array(text()), class_priorities=array(obj(class_name=text(), note=text())),
        interventions=array(obj(group=text(), actions=array(text()))), follow_up=array(text())))

_llm_tool(
    "admin.student_progress_prediction", "Student Progress Prediction",
    "Risk bands across the school (how many students are low, medium or high risk, by class), with the main factors.",
    "You explain progress outlooks across the school. The band counts in COMPUTED_DATA are final: state them as "
    "given. Explain the main factors, which classes have the most students at high risk, and what would help. "
    "Remind the reader this is guidance, not a prediction of marks, and that 'insufficient_data' means more exams "
    "are needed.",
    _progress, _OPTIONAL_CLASS,
    obj(summary=text(), reasons=array(text()), what_helps=array(text()), follow_up=array(text())))

_llm_tool(
    "admin.improvement_plans", "Improvement Plans",
    "A week-by-week plan for the class-subject groups that need it most, with staff support and review points.",
    "Write a school-level, week-by-week improvement plan covering plan_weeks weeks for the focus areas in "
    "COMPUTED_DATA that have needs_attention true (class, subject, mean, students below the pass mark; if none do, say no group needs a plan right now and keep the plan short): weekly focus, 2-4 concrete actions, a "
    "checkpoint, support the school can give teachers, and when to review. When CLASS_MATERIAL is given, name "
    "its chapters or topics.",
    _improvement,
    in_schema([], weeks={"type": "integer", "minimum": 1, "maximum": 12}, **_CLASS_ID),
    obj(summary=text(), weekly_plan=array(obj(week=integer(), focus=text(), actions=array(text()), checkpoint=text())),
        staff_support=array(text()), review_points=array(text())),
    grounded=True, grounding_optional=True, queries_from_data=_improvement_queries)

_llm_tool(
    "admin.syllabus_completion_alerts", "Syllabus Completion Alerts",
    "Which classes and subjects are behind the syllabus plan, which units are overdue or due soon, and a catch-up outline.",
    "You turn school-wide syllabus progress into alerts and a realistic catch-up outline. Use only the unit names "
    "and planned dates in COMPUTED_DATA: do not invent chapters, exam dates or percentages. Classes whose pace is "
    "'ahead' or 'on_track' need no catch-up plan.",
    _syllabus, _OPTIONAL_CLASS,
    obj(summary=text(), alerts=array(text()), catch_up_plan=array(obj(step=text(), action=text()))))

_llm_tool(
    "admin.workload_analysis", "Workload Analysis",
    "How teaching load is spread across staff: heavy and light loads, classes per teacher, and ways to rebalance.",
    "You analyze how teaching load is distributed: who carries a heavy week or too many classes (counts and "
    "patterns), how many carry a light load, and where the load is unknown (no period counts recorded). Suggest "
    "realistic ways to rebalance without inventing timetable facts.",
    _workload_with_tasks, _NO_INPUT,
    obj(summary=text(), risks=array(text()), suggestions=array(text())))

_llm_tool(
    "admin.lesson_tracking", "Lesson Tracking",
    "Planned lessons against delivered ones by class and subject: delivery rate, late and overdue lessons, and what to follow up.",
    "You report on lesson delivery from COMPUTED_DATA: the school's overall delivery rate, which class-subject groups "
    "need attention (low delivery rate or several overdue lessons), how many were delivered late, and how many "
    "staff members need a follow-up (counts only). Lessons planned for the future are not counted and a lesson is "
    "only overdue after the grace period in `rules`. Suggest supportive follow-up steps; this is about the plan "
    "being delivered, not about judging a teacher.",
    _lessons, _NO_INPUT,
    obj(summary=text(), attention_areas=array(obj(class_name=text(), subject=text(), note=text())),
        follow_up=array(text()), suggestions=array(text())))

_llm_tool(
    "admin.behavior_participation", "Behavior & Participation",
    "School-wide counts of teacher remarks by topic, repeated discipline notes, and event participation.",
    "You summarise behaviour and participation from COMPUTED_DATA, which holds counts only (the text of staff "
    "remarks is never provided). Describe the mix of topics, the classes with the most discipline notes, how many "
    "students have repeated notes, and where event participation is low. Suggest supportive, non-punitive steps.",
    _behaviour, _NO_INPUT,
    obj(summary=text(), behaviour_observations=array(text()), participation_observations=array(text()),
        suggestions=array(text())))

_llm_tool(
    "admin.participation_analysis", "Participation Analysis",
    "Event participation rates overall, by event and by class, with the classes below the threshold and ideas to raise it.",
    "You analyse event participation from COMPUTED_DATA: overall rate, which events and classes are lowest, "
    "and which classes fall below the threshold. Offer practical ideas to raise participation.",
    _participation, _NO_INPUT,
    obj(summary=text(), observations=array(text()), low_participation_actions=array(text()), ideas=array(text())))

_llm_tool(
    "admin.performance_insights", "Performance Insights",
    "The school's key figures (results, attendance, fees, admissions) read together: highlights, concerns and priorities.",
    "You give a principal's overview from COMPUTED_DATA (results, attendance, fees, admissions): the highlights, "
    "the concerns and the top priorities. Sections named in missing_sections are not available: say so rather "
    "than guessing.",
    _kpis, _NO_INPUT,
    obj(summary=text(), highlights=array(text()), concerns=array(text()), priorities=array(text())))

_llm_tool(
    "admin.report_generator", "Report Generator",
    "A structured school report from the key figures: title, executive summary, sections, actions and data gaps.",
    "You write a school status report for the management from COMPUTED_DATA (results, attendance, fees, "
    "admissions): a title, an executive summary, one section per topic with 2-4 bullet points each, recommended "
    "actions, and `data_gaps` listing every section in missing_sections. Use only numbers in the data.",
    _kpis, _NO_INPUT,
    obj(title=text(), executive_summary=text(),
        sections=array(obj(heading=text(), points=array(text()))), recommended_actions=array(text()),
        data_gaps=array(text())))

_llm_tool(
    "admin.demand_prediction", "Admission Demand Prediction",
    "A simple trend forecast of next year's admissions with a range, and what it means for planning.",
    "You explain the admissions forecast in COMPUTED_DATA. The figures (expected, low, high) are final: state them "
    "as given and never change them. Explain that it is a straight-line trend of past years, how many years it "
    "used and the confidence, what it means for sections, staffing and fees planning, and what it cannot know "
    "(seat capacity, new competitors, policy changes).",
    _forecast, _NO_INPUT,
    obj(summary=text(), expectations=array(text()), planning_notes=array(text()), caveats=array(text())))

register(ToolSpec(
    id="admin.teacher_attendance_pattern", portal="admin", title="Teacher Attendance Pattern",
    description="Flags staff with low attendance, a recent drop, a run of absences or an absence weekday pattern. No AI model involved.",
    roles=ADMIN, compute=_staff_attendance, uses_llm=False, system_prompt="", input_schema=_NO_INPUT,
    output_schema=obj(
        as_of=text(), staff=integer(), school_rate=nullable_number(), threshold=number(), flagged_count=integer(),
        flagged=array(obj(
            staff_id=text(), days_recorded=integer(), attendance_rate=nullable_number(),
            last_30_days_rate=nullable_number(), change_points=nullable_number(), absences=integer(), late=integer(),
            leave_days=integer(), longest_absent_run=integer(), flags=array(obj(flag=text(), detail=text())))))))

register(ToolSpec(
    id="admin.teacher_workload_alerts", portal="admin", title="Teacher Workload Alerts",
    description="Flags teachers with a heavy week, too many classes or an unknown load, and counts light loads. No AI model involved.",
    roles=ADMIN, compute=_workload, uses_llm=False, system_prompt="", input_schema=_NO_INPUT,
    output_schema=obj(
        staff=integer(), staff_with_known_load=integer(), mean_periods=nullable_number(),
        median_periods=nullable_number(), limits=obj(periods_per_week=integer(), classes_per_teacher=integer()),
        light_load_count=integer(), flagged_count=integer(),
        flagged=array(obj(
            staff_id=text(), classes=integer(), subjects=integer(), assignments=integer(),
            periods_per_week=nullable_number(), assignments_without_periods=integer(),
            flags=array(obj(flag=text(), detail=text())))))))

register(ToolSpec(
    id="admin.task_prioritization", portal="admin", title="Task Prioritization",
    description="Ranks the administrator's open tasks by urgency and importance, with the reason for each. No AI model involved.",
    roles=ADMIN, compute=_tasks, uses_llm=False, system_prompt="", input_schema=_NO_INPUT,
    output_schema=obj(
        open_tasks=integer(), overdue=integer(), due_today=integer(), minutes_overdue_and_today=integer(),
        tasks=array(obj(rank=integer(), title=text(), due=text(), bucket=text(), rationale=text(),
                        estimated_minutes=integer())))))
