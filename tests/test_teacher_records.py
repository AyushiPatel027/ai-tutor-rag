"""T2: teacher records tools on fake data -- calculations (checked by hand against the demo class), what a
teacher may read, the no-student-ids rule, and the HTTP behaviour. No database, model or network."""
import json
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from app.analytics import teacher as ta
from app.api.deps import CurrentUser, get_current_user
from app.api.routes.tools import get_llm, get_records
from app.config import settings
from app.db.base import get_db
from app.main import app
from app.records.fake import demo_records
from app.records.fake_teacher import (
    CLASS_8A, CLASS_8B, CLASS_8C, DEMO_SCHOOL, OTHER_SCHOOL, OTHER_TEACHER, TEACHER, TEACHER_2, sid,
)
from app.records.models import ClassAttendanceDay, SyllabusUnit, TeacherPeriod, TeacherTask
from app.services import tool_runner
from app.services.tool_runner import ToolError, run_tool
from app.tools.registry import get_tool
from app.tools.teacher_assist import CONTEXT_ROUTES
from tests.conftest import FakeLLM

TODAY = date(2026, 10, 2)  # a Friday
NOW = datetime(2026, 10, 2, 3, 0, tzinfo=timezone.utc)  # 08:30 in India


@pytest.fixture
def repo():
    return demo_records(TODAY)


@pytest.fixture(autouse=True)
def no_retrieval(monkeypatch):
    async def boom(*a, **k):
        raise AssertionError("unexpected retrieval call")

    monkeypatch.setattr(tool_runner, "retrieve_chunks", boom)


async def maths(repo, class_id=CLASS_8A, school=DEMO_SCHOOL):
    rows = await repo.get_class_assessments(school, class_id)
    return [r for r in rows if r.subject == "Mathematics"], await repo.get_class_attendance(school, class_id)


async def run(tool_id, repo, *, teacher=TEACHER, school=DEMO_SCHOOL, role="teacher", tool_input=None, llm=None, **kw):
    return await run_tool(spec=get_tool(tool_id), db=None, llm=llm or FakeLLM(), school_id=school, user_id=teacher,
                          role=role, tool_input=tool_input or {}, records=repo, now=NOW, **kw)


# --- the demo data is what the tests below assume ------------------------------------------------------------


async def test_demo_class_shape(repo):
    rows, att = await maths(repo)
    assert len({r.student_id for r in rows}) == 12 and len(rows) == 45  # 11 students x 4 exams + 1 new student x 1
    science = [r for r in await repo.get_class_assessments(DEMO_SCHOOL, CLASS_8A) if r.subject == "Science"]
    assert len(science) == 11 and all(r.marks == 47.5 for r in science)
    assert len(await repo.get_teacher_timetable(DEMO_SCHOOL, TEACHER)) == 32


async def test_repository_never_crosses_schools(repo):
    ours = await repo.get_class_assessments(DEMO_SCHOOL, CLASS_8A)
    theirs = await repo.get_class_assessments(OTHER_SCHOOL, CLASS_8A)  # the same class id in another school
    assert {r.student_id for r in theirs} == {"other-s01", "other-s02", "other-s03"}
    assert not {r.student_id for r in ours} & {r.student_id for r in theirs}
    assert await repo.get_teacher_classes(OTHER_SCHOOL, TEACHER) == []
    assert await repo.get_teacher_classes(DEMO_SCHOOL, OTHER_TEACHER) == []


# --- calculations ---------------------------------------------------------------------------------------------


async def test_exam_stats_by_hand(repo):
    rows, _ = await maths(repo)
    stats = ta.exam_stats(rows)
    assert [e["exam"] for e in stats] == ["Unit Test 1", "Unit Test 2", "Midterm", "Unit Test 3"]
    assert [e["mean"] for e in stats] == [64.5, 63.5, 62.5, 61.8]  # e.g. UT1: (90+82+76+72+66+58+62+52+44+38+70)/11
    assert [e["pass_rate"] for e in stats] == [100.0, 100.0, 90.9, 91.7]  # the 32% and 29% fall below the 35% pass mark
    assert stats[3]["students"] == 12 and stats[0]["students"] == 11
    assert stats[3]["lowest"] == 29.0 and stats[3]["highest"] == 90.0


async def test_class_performance_by_hand(repo):
    rows, att = await maths(repo)
    out = ta.class_performance(rows, att, TODAY)
    assert out["students"] == 12 and out["latest_exam"]["exam"] == "Unit Test 3"
    assert out["latest_distribution"] == {"below_40": 2, "40_to_59": 2, "60_to_79": 6, "80_and_above": 2}
    assert (out["below_pass"], out["near_pass_line"]) == (1, 3)  # 29% / 37%, 44%, 44%
    assert out["trend_per_exam"] == -0.9 and out["direction"] == "steady"
    assert out["lowest_exam"] == {"exam": "Unit Test 3", "mean": 61.8}
    att = out["attendance"]
    assert att["overall_rate"] == 88.7 and att["students_below_threshold"] == 2  # 68% and 60%; 75.0% is not below 75


async def test_marks_analysis_by_hand(repo):
    rows, _ = await maths(repo)
    out = ta.marks_analysis(rows)
    assert [s["student_id"] for s in out["top_students"]] == ["8a-s01", "8a-s02", "8a-s03"]
    assert [s["student_id"] for s in out["bottom_students"]] == ["8a-s10", "8a-s09", "8a-s08"]
    assert out["class_average"] == 63.1 and out["spread"] == 16.2
    assert out["pass_risk"]["threshold"] == 45.0 and out["pass_risk"]["count"] == 4
    assert out["pass_risk"]["student_ids"] == ["8a-s07", "8a-s08", "8a-s09", "8a-s10"]
    assert (out["improving"], out["declining"]) == (2, 4)


async def test_weak_students_by_hand(repo):
    rows, att = await maths(repo)
    out = ta.weak_students(rows, att, TODAY)
    assert [(f["student_id"], f["urgency"]) for f in out["flagged"]] == [
        ("8a-s10", "high"), ("8a-s08", "high"), ("8a-s09", "medium"), ("8a-s07", "medium"), ("8a-s11", "medium")]
    assert out["counts"] == {"high": 2, "medium": 3} and out["not_enough_history"] == 1
    by_id = {f["student_id"]: f for f in out["flagged"]}
    assert "attendance is 60%, below 75%" in by_id["8a-s11"]["signals"]  # good marks, poor attendance
    assert by_id["8a-s09"]["signals"] == ["average is below 50%"] and by_id["8a-s09"]["direction"] == "steady"
    assert "latest result is below 40%" in by_id["8a-s08"]["signals"]
    assert "8a-s12" not in by_id and "8a-s01" not in by_id  # the new student and a strong one are not flagged


async def test_class_outlook_by_hand(repo):
    rows, att = await maths(repo)
    out = ta.class_outlook(rows, att, TODAY)
    assert out["counts"] == {"high": 2, "medium": 2, "low": 7, "insufficient_data": 1}
    assert [w["band"] for w in out["watch_list"]] == ["high", "high", "medium", "medium"]
    assert {w["student_id"] for w in out["watch_list"]} == {"8a-s08", "8a-s10", "8a-s07", "8a-s11"}


async def test_student_outlook(repo):
    rows, att = await maths(repo)
    assert ta.student_outlook("8a-s08", rows, att, TODAY)["band"] == "high"
    assert ta.student_outlook("8a-s12", rows, att, TODAY)["band"] == "insufficient_data"
    assert ta.student_outlook("nobody", rows, att, TODAY) == {"has_data": False}


def test_empty_inputs_have_no_data():
    assert ta.class_performance([], [], TODAY) == {"has_data": False}
    assert ta.marks_analysis([]) == {"has_data": False}
    assert ta.weak_students([], [], TODAY) == {"has_data": False}
    assert ta.class_outlook([], [], TODAY) == {"has_data": False}
    assert ta.syllabus_status([], TODAY) == {"has_data": False}
    assert ta.workload([], [], TODAY) == {"has_data": False}
    assert ta.prioritize_tasks([], TODAY) == {"has_data": False}


async def test_syllabus_by_hand(repo):
    behind = ta.syllabus_status(await repo.get_syllabus_progress(DEMO_SCHOOL, CLASS_8A), TODAY)["subjects"][0]
    assert (behind["completed"], behind["percent_complete"], behind["expected_by_now"], behind["pace"]) == (6, 60.0, 9, "behind")
    assert [(o["unit"], o["days_overdue"]) for o in behind["overdue"]] == [("Unit 7", 26), ("Unit 8", 14), ("Unit 9", 2)]
    assert [(d["unit"], d["in_days"]) for d in behind["due_soon"]] == [("Unit 10", 10)]
    ahead = ta.syllabus_status(await repo.get_syllabus_progress(DEMO_SCHOOL, CLASS_8B), TODAY)["subjects"][0]
    assert (ahead["pace"], ahead["percent_complete"], ahead["overdue"]) == ("ahead", 100.0, [])


def test_syllabus_edge_cases():
    d = TODAY
    on_track = ta.syllabus_status([SyllabusUnit("M", "U1", d - timedelta(days=5), d - timedelta(days=4)),
                                   SyllabusUnit("M", "U2", d, None)], d)["subjects"][0]
    assert on_track["pace"] == "on_track" and on_track["overdue"] == []  # planned today and not done is not yet overdue
    assert on_track["due_soon"] == [{"unit": "U2", "planned_on": d.isoformat(), "in_days": 0}]
    two = ta.syllabus_status([SyllabusUnit("B", "U", d, None), SyllabusUnit("A", "U", d, None)], d)["subjects"]
    assert [s["subject"] for s in two] == ["A", "B"]


async def test_workload_by_hand(repo):
    periods = await repo.get_teacher_timetable(DEMO_SCHOOL, TEACHER)
    out = ta.workload(periods, await repo.get_teacher_tasks(DEMO_SCHOOL, TEACHER), TODAY)
    assert out["periods_per_week"] == 32 and out["busiest_day"] == "Monday"
    assert [d["periods"] for d in out["days"]] == [7, 5, 6, 7, 4, 3]
    assert out["classes"] == ["Class 8A", "Class 8B"] and out["subjects"] == ["Mathematics"]
    flags = [(f["flag"], f["detail"]) for f in out["flags"]]
    assert ("heavy_day", "Monday has 7 periods (the guide limit is 6)") in flags
    assert ("heavy_day", "Thursday has 7 periods (the guide limit is 6)") in flags
    assert ("heavy_week", "32 periods a week (the guide limit is 30)") in flags
    assert sum(f == "no_breaks" for f, _ in flags) == 5  # Mon-Fri each run 4+ periods back to back
    assert ("no_breaks", "Monday: 7 periods in a row with no break") in flags
    assert out["tasks"] == {"open": 7, "overdue": 2, "due_in_the_next_7_days": 3, "estimated_minutes_open": 405}
    assert "overdue_tasks" not in [f for f, _ in flags]  # 2 overdue is below the threshold of 3


def _p(weekday, start, end):
    return TeacherPeriod(weekday, time(*start), time(*end), "c", "Class", "Maths")


def test_workload_breaks_and_overdue_threshold():
    five = [_p(0, (8, 0), (8, 45)), _p(0, (8, 50), (9, 35))]    # a 5-minute gap is still back to back
    six = [_p(0, (8, 0), (8, 45)), _p(0, (8, 51), (9, 36))]     # 6 minutes is a break
    assert ta.workload(five, [], TODAY)["days"][0]["longest_run_without_a_break"] == 2
    day = ta.workload(six, [], TODAY)["days"][0]
    assert day["longest_run_without_a_break"] == 1 and day["breaks"] == 1
    late = [TeacherTask(f"t{i}", TODAY - timedelta(days=i + 1)) for i in range(3)]
    assert "overdue_tasks" in [f["flag"] for f in ta.workload([], late, TODAY)["flags"]]
    done = [TeacherTask("x", TODAY - timedelta(days=3), "done")] * 5
    assert ta.workload([], done, TODAY)["tasks"]["overdue"] == 0 and ta.workload([], done, TODAY)["flags"] == []


async def test_task_priority_by_hand(repo):
    out = ta.prioritize_tasks(await repo.get_teacher_tasks(DEMO_SCHOOL, TEACHER), TODAY)
    assert [(t["rank"], t["title"], t["bucket"]) for t in out["tasks"]] == [
        (1, "Mark Class 8A UT3 notebooks", "overdue"), (2, "Review homework register", "overdue"),
        (3, "Submit Midterm marks", "today"), (4, "Prepare PTM notes", "this_week"),
        (5, "Set the unit test paper", "this_week"), (6, "Update lab inventory", "later"),
        (7, "Library duty roster", "no_date")]
    assert out["tasks"][0]["rationale"] == "Overdue by 2 days, high importance"
    assert out["tasks"][2]["rationale"] == "Due today, high importance"
    assert (out["open_tasks"], out["overdue"], out["due_today"], out["minutes_overdue_and_today"]) == (7, 2, 1, 205)
    assert "Send fee reminder" not in [t["title"] for t in out["tasks"]]  # done


def test_task_priority_edge_cases():
    only_done = ta.prioritize_tasks([TeacherTask("x", None, "done")], TODAY)
    assert only_done["has_data"] is True and only_done["tasks"] == []
    one_day = ta.prioritize_tasks([TeacherTask("late", TODAY - timedelta(days=1))], TODAY)["tasks"][0]
    assert one_day["rationale"] == "Overdue by 1 day"  # singular
    tie = ta.prioritize_tasks([TeacherTask("b", TODAY, estimated_minutes=60), TeacherTask("a", TODAY, estimated_minutes=60),
                               TeacherTask("quick", TODAY, estimated_minutes=10)], TODAY)["tasks"]
    assert [t["title"] for t in tie] == ["quick", "a", "b"]  # equal urgency: shortest first, then by title


async def test_teacher_reminders_by_hand(repo):
    now = NOW.astimezone(ZoneInfo(settings.school_timezone))  # Friday 08:30
    out = ta.teacher_reminders(await repo.get_teacher_timetable(DEMO_SCHOOL, TEACHER),
                               await repo.get_teacher_tasks(DEMO_SCHOOL, TEACHER), now, 15, 1)
    classes = [r for r in out["reminders"] if r["kind"] == "class"]
    assert [r["when"] for r in classes] == ["2026-10-02T08:45+05:30", "2026-10-02T09:30+05:30", "2026-10-02T10:15+05:30"]
    assert classes[0]["remind_at"] == "2026-10-02T08:30+05:30"  # lead would be 08:30: not in the past
    tasks = {r["title"]: r["detail"] for r in out["reminders"] if r["kind"] == "task"}
    assert tasks == {"Mark Class 8A UT3 notebooks": "overdue", "Submit Midterm marks": "due today",
                     "Review homework register": "overdue"}
    assert out["delivery"] == "not_sent"
    two = ta.teacher_reminders([], await repo.get_teacher_tasks(DEMO_SCHOOL, TEACHER), now, 15, 2)
    assert "Prepare PTM notes" in [r["title"] for r in two["reminders"]]


# --- what a teacher may read -----------------------------------------------------------------------------------


async def test_only_the_teachers_own_subject_is_analysed(repo):
    out = (await run("teacher.class_performance", repo))["data"]
    c8a = next(c for c in out["classes"] if c["class_id"] == CLASS_8A)
    assert c8a["subjects"] == ["mathematics"] and c8a["students"] == 12
    assert c8a["exams"][0]["mean"] == 64.5  # maths only: the all-95% science marks would have moved this


async def test_a_teacher_sees_all_their_classes_by_default(repo):
    out = (await run("teacher.class_performance", repo))["data"]
    assert [c["class_name"] for c in out["classes"]] == ["Class 8A", "Class 8B"]


async def test_class_id_narrows_the_analysis(repo):
    out = (await run("teacher.class_performance", repo, tool_input={"class_id": CLASS_8B}))["data"]
    assert [c["class_id"] for c in out["classes"]] == [CLASS_8B]


@pytest.mark.parametrize("class_id", [CLASS_8C, "class-9z", "../etc", "x" * 100])
async def test_other_classes_and_unknown_classes_look_identical(repo, class_id):
    with pytest.raises(ToolError) as exc:
        await run("teacher.class_performance", repo, tool_input={"class_id": class_id})
    assert exc.value.status_code == 404 and exc.value.detail == "No records found for that class"


async def test_another_teacher_cannot_read_this_class(repo):
    with pytest.raises(ToolError) as exc:
        await run("teacher.marks_analysis", repo, teacher=TEACHER_2, tool_input={"class_id": CLASS_8A})
    assert exc.value.detail == "No records found for that class"


async def test_the_same_class_id_in_another_school_is_a_different_class(repo):
    out = (await run("teacher.marks_analysis", repo, teacher=OTHER_TEACHER, school=OTHER_SCHOOL))["data"]
    assert [s["student_id"] for s in out["classes"][0]["top_students"]] == ["other-s01", "other-s02", "other-s03"]
    assert out["classes"][0]["class_average"] == 15.0  # not our class 8A's 63.1
    with pytest.raises(ToolError):  # and a school-demo teacher asking in the other school sees nothing
        await run("teacher.marks_analysis", repo, teacher=TEACHER, school=OTHER_SCHOOL)


async def test_a_teacher_with_no_classes_gets_a_clear_404(repo):
    with pytest.raises(ToolError) as exc:
        await run("teacher.class_performance", repo, teacher="brand-new-teacher")
    assert exc.value.status_code == 404 and "No classes are assigned" in exc.value.detail


@pytest.mark.parametrize("field", ["teacher_id", "teacherId", "school_id", "user_id"])
async def test_who_is_asking_cannot_be_supplied(repo, field):
    with pytest.raises(ToolError) as exc:
        await run("teacher.class_performance", repo, tool_input={field: TEACHER_2})
    assert exc.value.status_code == 422


@pytest.mark.parametrize("role", ["student", "parent", "admin", "hr", None])
async def test_only_teachers_can_run_records_tools(repo, role):
    with pytest.raises(ToolError) as exc:
        await run("teacher.class_performance", repo, role=role)
    assert exc.value.status_code == 403


async def test_no_records_source_is_a_503():
    with pytest.raises(ToolError) as exc:
        await run("teacher.class_performance", None)
    assert exc.value.status_code == 503


async def test_student_ids_must_belong_to_the_teachers_classes(repo):
    ok = await run("teacher.student_progress_prediction", repo, tool_input={"student_id": "8a-s08"})
    assert ok["data"]["scope"] == "student" and ok["data"]["student"]["band"] == "high"
    for student in (sid("class-8c", 1), "other-s01", "nobody"):  # another teacher's, another school's, unknown
        with pytest.raises(ToolError) as exc:
            await run("teacher.student_progress_prediction", repo, tool_input={"student_id": student})
        assert exc.value.status_code == 404 and exc.value.detail == "No records found for that student"


async def test_a_student_of_class_8b_is_not_reachable_through_a_class_8a_filter(repo):
    with pytest.raises(ToolError):
        await run("teacher.student_progress_prediction", repo, tool_input={"student_id": "8b-s01", "class_id": CLASS_8A})


# --- the tools --------------------------------------------------------------------------------------------------


async def test_the_model_gets_computed_data_and_no_identity(repo):
    llm = FakeLLM()
    result = await run("teacher.weak_student_detection", repo, llm=llm)
    call = llm.calls[0]
    user_msg = call["messages"][0]["content"]
    assert "COMPUTED_DATA" in user_msg and "8a-s10" in user_msg  # opaque ids are in the data...
    assert "NEVER write an id or a name" in call["system"]  # ...and the model is told never to repeat them
    assert TEACHER not in user_msg and DEMO_SCHOOL not in user_msg and TEACHER not in call["system"]
    assert json.loads(user_msg.split("COMPUTED_DATA:\n<<<\n")[1].split("\n>>>")[0]) == result["data"]
    assert result["data"]["classes"][0]["counts"] == {"high": 2, "medium": 3}


async def test_narrative_that_repeats_a_student_id_is_rejected_and_retried(repo):
    leaky = {"summary": "Student 8a-s10 needs urgent help", "patterns": [], "interventions": [], "follow_up": []}
    clean = {"summary": "Two students need urgent help", "patterns": ["falling marks"], "interventions": [], "follow_up": []}
    llm = FakeLLM([leaky, clean])
    result = await run("teacher.weak_student_detection", repo, llm=llm)
    assert len(llm.calls) == 2 and result["output"]["summary"] == "Two students need urgent help"


async def test_an_id_hidden_in_a_nested_field_is_also_caught(repo):
    leaky = {"summary": "ok", "patterns": [], "interventions": [{"group": "g", "actions": ["call home for 8a-s11"]}], "follow_up": []}
    llm = FakeLLM([leaky, leaky])
    with pytest.raises(ToolError) as exc:
        await run("teacher.weak_student_detection", repo, llm=llm)
    assert exc.value.status_code == 502 and len(llm.calls) == 2


async def test_progress_prediction_class_overview_and_prompt_rules(repo):
    llm = FakeLLM()
    out = (await run("teacher.student_progress_prediction", repo, llm=llm))["data"]
    assert out["scope"] == "class" and out["classes"][0]["counts"]["high"] == 2
    assert "never change" in llm.calls[0]["system"]


async def test_improvement_plan_group_and_student_scopes(repo, monkeypatch, chunks):
    queries = []

    async def fake(db, query, *a, **k):
        queries.append(query)
        return chunks

    monkeypatch.setattr(tool_runner, "retrieve_chunks", fake)
    group = await run("teacher.improvement_plan", repo, standard_id="std-8-gseb", medium="english",
                      tool_input={"weeks": 3})
    assert group["data"]["scope"] == "group" and group["data"]["plan_weeks"] == 3 and group["grounded"] is True
    assert len(group["data"]["classes"][0]["flagged"]) == 5 and queries == ["mathematics"]
    student = await run("teacher.improvement_plan", repo, standard_id="std-8-gseb", medium="english",
                        tool_input={"student_id": "8a-s09", "hours_per_week": 4})
    assert student["data"]["student"]["student_id"] == "8a-s09" and student["data"]["student"]["flags"]["urgency"] == "medium"
    assert student["data"]["hours_per_week"] == 4


async def test_improvement_plan_without_a_class_skips_the_library(repo):
    result = await run("teacher.improvement_plan", repo)  # retrieval would raise: not called
    assert result["grounded"] is False


async def test_syllabus_tool_data_and_prompt(repo):
    llm = FakeLLM()
    out = (await run("teacher.syllabus_completion_alerts", repo, llm=llm))["data"]
    by_class = {c["class_id"]: c["subjects"][0] for c in out["classes"]}
    assert by_class[CLASS_8A]["pace"] == "behind" and len(by_class[CLASS_8A]["overdue"]) == 3
    assert by_class[CLASS_8B]["pace"] == "ahead"
    assert "do not invent chapters, exam dates" in llm.calls[0]["system"]


async def test_workload_tool(repo):
    out = (await run("teacher.workload_analysis", repo))["data"]
    assert out["periods_per_week"] == 32 and {f["flag"] for f in out["flags"]} == {"heavy_day", "no_breaks", "heavy_week"}


async def test_workload_needs_something_recorded(repo):
    with pytest.raises(ToolError) as exc:
        await run("teacher.workload_analysis", repo, teacher=TEACHER_2)
    assert exc.value.status_code == 404


async def test_task_prioritization_uses_no_model(repo):
    llm = FakeLLM()
    result = await run("teacher.task_prioritization", repo, llm=llm)
    assert llm.calls == [] and result["output"] == result["data"]
    assert result["output"]["tasks"][0]["rank"] == 1 and result["output"]["overdue"] == 2


async def test_schedule_reminders_use_no_model_and_the_school_clock(repo):
    llm = FakeLLM()
    result = await run("teacher.schedule_reminders", repo, llm=llm, tool_input={"lead_minutes": 10, "days": 1})
    assert llm.calls == []
    first_class = next(r for r in result["output"]["reminders"] if r["kind"] == "class")
    assert first_class["when"] == "2026-10-02T08:45+05:30" and first_class["remind_at"] == "2026-10-02T08:35+05:30"
    # overdue tasks are reminded straight away (08:30), so they sort before the class reminder
    assert result["output"]["reminders"][0]["kind"] == "task"


@pytest.mark.parametrize("bad", [{"lead_minutes": 1}, {"lead_minutes": 500}, {"days": 0}, {"days": 30}])
async def test_reminder_limits(repo, bad):
    with pytest.raises(ToolError) as exc:
        await run("teacher.schedule_reminders", repo, tool_input=bad)
    assert exc.value.status_code == 422


@pytest.mark.parametrize("bad", [{"weeks": 0}, {"weeks": 13}, {"hours_per_week": 0}, {"class_id": ""}])
async def test_improvement_plan_limits(repo, bad):
    with pytest.raises(ToolError) as exc:
        await run("teacher.improvement_plan", repo, tool_input=bad)
    assert exc.value.status_code == 422


async def test_a_class_with_no_marks_for_the_teachers_subject_is_a_404(repo):
    repo.set_teacher_classes(DEMO_SCHOOL, "science-teacher", [__import__("app.records.models", fromlist=["TeacherClass"]).TeacherClass(CLASS_8B, "Class 8B", "Science")])
    with pytest.raises(ToolError) as exc:
        await run("teacher.marks_analysis", repo, teacher="science-teacher")  # 8B has only maths marks
    assert exc.value.status_code == 404 and "No marks are recorded" in exc.value.detail


# --- HTTP -------------------------------------------------------------------------------------------------------------


@pytest.fixture
def http():
    today = datetime.now(ZoneInfo(settings.school_timezone)).date()  # tasks and marks are relative to "today"

    def build(records="fake", role="teacher", teacher=TEACHER, school=DEMO_SCHOOL, llm=None):
        app.dependency_overrides[get_current_user] = lambda: CurrentUser(student_id=teacher, role=role, school_id=school)
        app.dependency_overrides[get_llm] = lambda: llm or FakeLLM()
        repo = demo_records(today) if records == "fake" else None
        app.dependency_overrides[get_records] = lambda: repo

        async def no_db():
            yield None

        app.dependency_overrides[get_db] = no_db
        return TestClient(app)

    yield build
    app.dependency_overrides.clear()


def _post(client, ctx):
    return client.post("/v1/teacher/assist", json={"prompt": "my class", "contextType": ctx})


RECORDS_CONTEXTS = [c for c, r in CONTEXT_ROUTES.items() if r.needs_records and r.kind == "tool"]


@pytest.mark.parametrize("ctx", RECORDS_CONTEXTS)
def test_records_contexts_work_with_records(http, ctx):
    r = _post(http(), ctx)
    body = r.json()
    assert r.status_code == 200, body
    assert body["provider"] == "ai_service" and body["data"] and body["reply"].strip()
    assert body["tool_id"] == CONTEXT_ROUTES[ctx].target


@pytest.mark.parametrize("ctx", RECORDS_CONTEXTS)
def test_records_contexts_answer_503_without_records(http, ctx):
    r = _post(http(records=None), ctx)
    assert r.status_code == 503 and "not connected" in r.json()["detail"]


def test_task_prioritization_reply_text(http):
    body = _post(http(), "task_prioritization").json()
    assert "**Your open tasks, most urgent first** (2 overdue, 1 due today):" in body["reply"]
    assert "1. Mark Class 8A UT3 notebooks (120 min" in body["reply"] and "Overdue by 2 days, high importance" in body["reply"]


def test_a_teacher_without_classes_gets_404_with_a_message(http):
    r = _post(http(teacher="brand-new-teacher"), "class_performance")
    assert r.status_code == 404 and "No classes are assigned" in r.json()["detail"]


def test_the_free_text_cannot_select_other_peoples_classes(http):
    client = http(teacher=TEACHER_2)
    r = client.post("/v1/teacher/assist", json={"prompt": "class-8a marks please", "contextType": "marks_analysis"})
    assert r.status_code == 200 and r.json()["data"]["classes"][0]["class_id"] == CLASS_8C


def test_structured_endpoint_accepts_a_class_id_but_not_someone_elses(http):
    client = http()
    ok = client.post("/v1/tools/run", json={"tool_id": "teacher.marks_analysis", "input": {"class_id": CLASS_8B}})
    assert ok.status_code == 200 and ok.json()["data"]["classes"][0]["class_id"] == CLASS_8B
    bad = client.post("/v1/tools/run", json={"tool_id": "teacher.marks_analysis", "input": {"class_id": CLASS_8C}})
    assert bad.status_code == 404


def test_students_cannot_use_the_teacher_records_endpoint(http):
    assert _post(http(role="student"), "class_performance").status_code == 403
