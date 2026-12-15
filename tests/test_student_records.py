"""S4: student records tools on fake data -- calculations, scoping, tools and HTTP behaviour.
No database, model or network. The fake repository stands in for the ERP's read-only views."""
import json
from datetime import date, datetime, time, timezone

import pytest
from fastapi.testclient import TestClient

from app.analytics import student as an
from app.api.deps import CurrentUser, get_current_user
from app.api.routes.tools import get_llm, get_records
from app.config import settings
from app.db.base import get_db
from app.main import app
from app.records import factory
from app.records.fake import (
    DEMO_SCHOOL, STUDENT_NEW, STUDENT_STEADY, STUDENT_STRUGGLING, InMemoryRecords, demo_records,
)
from app.records.models import Assessment, AttendanceDay, TimetableSlot
from app.services import tool_runner
from app.services.tool_runner import ToolError, run_tool
from app.tools.registry import get_tool
from tests.conftest import FakeLLM

TODAY = date(2026, 10, 2)  # a Friday
NOW = datetime(2026, 10, 2, 3, 0, tzinfo=timezone.utc)  # 08:30 in India (UTC+5:30)


@pytest.fixture
def repo() -> InMemoryRecords:
    return demo_records(TODAY)


@pytest.fixture(autouse=True)
def no_retrieval(monkeypatch):
    async def boom(*a, **k):
        raise AssertionError("unexpected retrieval call")

    monkeypatch.setattr(tool_runner, "retrieve_chunks", boom)


async def run(tool_id, repo, *, user=STUDENT_STRUGGLING, school=DEMO_SCHOOL, llm=None, role="student",
              tool_input=None, **kwargs):
    return await run_tool(
        spec=get_tool(tool_id), db=None, llm=llm or FakeLLM(), school_id=school, user_id=user,
        role=role, tool_input=tool_input or {}, records=repo, now=NOW, **kwargs,
    )


# --- calculations -----------------------------------------------------------------------


def test_trend_slope():
    assert an.trend_slope([10, 20, 30]) == pytest.approx(10.0)
    assert an.trend_slope([30, 20, 10]) == pytest.approx(-10.0)
    assert an.trend_slope([5, 5, 5]) == 0.0
    assert an.trend_slope([7]) == 0.0 and an.trend_slope([]) == 0.0


def _a(subject, pct, day, max_marks=100.0):
    return Assessment(subject, "t", date(2026, 9, day), pct * max_marks / 100, max_marks)


def test_subject_stats_values():
    stats, ignored = an.subject_stats([_a("Maths", 60, 1), _a("Maths", 50, 8), _a("Maths", 40, 15)])
    [m] = stats
    assert ignored == 0
    assert (m["exams"], m["average"], m["latest"], m["best"], m["worst"]) == (3, 50.0, 40.0, 60.0, 40.0)
    assert m["trend_per_exam"] == -10.0 and m["direction"] == "declining"


def test_unusable_records_are_ignored_and_counted():
    rows = [_a("Maths", 60, 1), Assessment("Maths", "t", date(2026, 9, 2), 5, 0),
            Assessment("Maths", "t", date(2026, 9, 3), -4, 50)]
    stats, ignored = an.subject_stats(rows)
    assert ignored == 2 and stats[0]["exams"] == 1


def test_percent_is_capped_at_100():
    assert Assessment("Maths", "t", TODAY, 120, 100).percent == 100.0


def test_direction_needs_three_exams():
    stats, _ = an.subject_stats([_a("Maths", 80, 1), _a("Maths", 20, 8)])
    assert stats[0]["direction"] == "not_enough_data"


@pytest.mark.asyncio
async def test_struggling_student_is_flagged_for_the_right_reason(repo):
    result = an.weak_subject_analysis(await repo.get_assessments(DEMO_SCHOOL, STUDENT_STRUGGLING))
    assert result["has_data"] is True
    [weak] = result["weak_subjects"]
    assert weak["subject"] == "Mathematics"
    assert (weak["latest"], weak["direction"]) == (41.0, "declining")
    assert weak["reasons"] == ["results have been falling over recent exams"]
    assert "English" in result["strong_subjects"]
    assert result["subjects"][0]["subject"] == "Mathematics"  # lowest average first


@pytest.mark.asyncio
async def test_steady_student_has_no_weak_subjects(repo):
    result = an.weak_subject_analysis(await repo.get_assessments(DEMO_SCHOOL, STUDENT_STEADY))
    assert result["weak_subjects"] == []
    assert len(result["strong_subjects"]) == 5


def test_each_weak_rule_fires_independently():
    low_avg = [_a("A", 45, 1), _a("A", 45, 8), _a("A", 46, 15)]  # steady but below 50
    assert an.weak_reasons(an.subject_stats(low_avg)[0][0]) == ["average is below 50%"]
    low_latest = [_a("B", 80, 1), _a("B", 78, 8), _a("B", 38, 15)]
    reasons = an.weak_reasons(an.subject_stats(low_latest)[0][0])
    assert "latest result is below 40%" in reasons
    falling_but_strong = [_a("C", 98, 1), _a("C", 90, 8), _a("C", 82, 15)]  # falling, latest 82
    assert an.weak_reasons(an.subject_stats(falling_but_strong)[0][0]) == []


def test_subject_filter_is_case_insensitive_and_can_be_empty():
    rows = [_a("Maths", 60, 1), _a("Science", 70, 1)]
    assert an.weak_subject_analysis(rows, " maths ")["subjects"][0]["subject"] == "Maths"
    assert an.weak_subject_analysis(rows, "History") == {"has_data": False}
    assert an.weak_subject_analysis([]) == {"has_data": False}


def test_attendance_stats():
    days = [AttendanceDay(date(2026, 10, d), s) for d, s in
            [(1, "present"), (2, "absent"), (5, "late"), (6, "absent")]]
    out = an.attendance_stats(days, date(2026, 10, 6))
    assert out["overall_rate"] == 50.0 and out["absent_days_last_30"] == 2
    assert out["previous_30_days_rate"] is None and out["change_points"] is None
    assert an.attendance_stats([], TODAY) == {"has_data": False}


@pytest.mark.asyncio
async def test_progress_outlook_struggling_student_is_medium_with_reasons(repo):
    marks = await repo.get_assessments(DEMO_SCHOOL, STUDENT_STRUGGLING)
    att = await repo.get_attendance(DEMO_SCHOOL, STUDENT_STRUGGLING)
    out = an.progress_outlook(marks, att, TODAY)
    assert out["band"] == "medium"
    assert {f["factor"] for f in out["factors"]} == {"trend", "attendance", "attendance_trend"}
    assert out["metrics"]["exam_dates"] == 4
    assert out["metrics"]["attendance"]["change_points"] < -10


@pytest.mark.asyncio
async def test_progress_outlook_steady_student_is_low(repo):
    marks = await repo.get_assessments(DEMO_SCHOOL, STUDENT_STEADY)
    att = await repo.get_attendance(DEMO_SCHOOL, STUDENT_STEADY)
    out = an.progress_outlook(marks, att, TODAY)
    assert out["band"] == "low" and out["factors"] == []


def test_progress_outlook_high_when_marks_and_attendance_are_both_bad():
    rows = [Assessment(s, "t", date(2026, 7 + i, 5), v, 100)
            for i, v in enumerate([45, 35, 25, 20]) for s in ("Maths", "Science")]
    att = [AttendanceDay(date(2026, 9, d), "present" if d % 3 == 0 else "absent") for d in range(1, 29)]
    assert an.progress_outlook(rows, att, TODAY)["band"] == "high"


@pytest.mark.asyncio
async def test_progress_outlook_needs_enough_history(repo):
    marks = await repo.get_assessments(DEMO_SCHOOL, STUDENT_NEW)
    out = an.progress_outlook(marks, [], TODAY)
    assert out["band"] == "insufficient_data"
    assert "1 exam date" in out["factors"][0]["detail"]


def test_outlook_never_returns_a_number_as_the_prediction():
    out = an.progress_outlook([_a("M", 60, 1), _a("M", 55, 8), _a("M", 50, 15)], [], TODAY)
    assert set(out) == {"has_data", "band", "factors", "metrics"}
    assert out["band"] in {"low", "medium", "high"}


# --- reminders ---------------------------------------------------------------------------

IST = timezone.utc  # replaced below with the real zone via settings
SLOTS = [
    TimetableSlot(4, time(9, 0), time(9, 45), "Social Science", "R-102", "T"),   # Friday
    TimetableSlot(4, time(11, 0), time(11, 45), "English", "R-101", "T"),
    TimetableSlot(5, time(9, 0), time(9, 45), "Gujarati", "R-101", "T"),         # Saturday
    TimetableSlot(0, time(9, 0), time(9, 45), "Mathematics", "R-101", "T"),      # Monday
]


def _now(h, m=0):
    from zoneinfo import ZoneInfo
    return datetime(2026, 10, 2, h, m, tzinfo=ZoneInfo(settings.school_timezone))


def test_reminders_today_only():
    out = an.upcoming_reminders(SLOTS, _now(8, 30), 15, 1)
    assert [r["subject"] for r in out] == ["Social Science", "English"]
    assert out[0]["start"] == "2026-10-02T09:00+05:30"
    assert out[0]["remind_at"] == "2026-10-02T08:45+05:30"
    assert out[0]["room"] == "R-102"


def test_periods_already_started_are_skipped():
    out = an.upcoming_reminders(SLOTS, _now(9, 30), 15, 1)
    assert [r["subject"] for r in out] == ["English"]


def test_reminder_never_lands_in_the_past():
    out = an.upcoming_reminders(SLOTS, _now(8, 50), 30, 1)
    assert out[0]["remind_at"] == "2026-10-02T08:50+05:30"  # lead would be 08:30, so remind now


def test_reminders_span_days_and_skip_empty_days():
    out = an.upcoming_reminders(SLOTS, _now(8, 30), 15, 4)  # Fri, Sat, Sun, Mon
    assert [r["subject"] for r in out] == ["Social Science", "English", "Gujarati", "Mathematics"]
    assert out[-1]["start"].startswith("2026-10-05")


# --- repository scoping -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fake_repository_never_crosses_schools_or_students(repo):
    assert await repo.get_assessments("other-school", STUDENT_STRUGGLING) == []
    assert await repo.get_attendance("other-school", STUDENT_STRUGGLING) == []
    assert await repo.get_timetable("other-school", STUDENT_STRUGGLING) == []
    assert await repo.get_assessments(DEMO_SCHOOL, "someone-else") == []
    assert await repo.get_assessments(DEMO_SCHOOL, STUDENT_STRUGGLING)


def test_factory_default_is_none_and_fake_is_opt_in(monkeypatch):
    factory.get_records_repository.cache_clear()
    monkeypatch.setattr(settings, "records_backend", "none")
    assert factory.get_records_repository() is None
    factory.get_records_repository.cache_clear()
    monkeypatch.setattr(settings, "records_backend", "fake")
    assert isinstance(factory.get_records_repository(), InMemoryRecords)
    factory.get_records_repository.cache_clear()
    monkeypatch.setattr(settings, "records_backend", "sql")
    with pytest.raises(NotImplementedError):
        factory.get_records_repository()
    factory.get_records_repository.cache_clear()
    monkeypatch.setattr(settings, "records_backend", "bogus")
    with pytest.raises(ValueError):
        factory.get_records_repository()
    factory.get_records_repository.cache_clear()
    # The shipped default must stay "none": no student may ever be shown demo data by accident.
    from app.config import Settings

    assert Settings.model_fields["records_backend"].default == "none"


# --- the tools ---------------------------------------------------------------------------


async def test_weak_subject_tool_sends_computed_data_and_no_identity(repo):
    llm = FakeLLM()
    result = await run("student.weak_subject_analysis", repo, llm=llm)
    call = llm.calls[0]
    user_msg = call["messages"][0]["content"]
    assert "COMPUTED_DATA" in user_msg and "Mathematics" in user_msg
    assert "Do not recalculate" in call["system"]
    # nothing that identifies the student or school reaches the model
    assert STUDENT_STRUGGLING not in user_msg and DEMO_SCHOOL not in user_msg
    assert STUDENT_STRUGGLING not in call["system"]
    # the same numbers come back to the app
    assert result["data"]["weak_subjects"][0]["subject"] == "Mathematics"
    assert json.loads(user_msg.split("COMPUTED_DATA:\n<<<\n")[1].split("\n>>>")[0]) == result["data"]


async def test_each_caller_only_gets_their_own_records(repo):
    struggling = await run("student.weak_subject_analysis", repo, user=STUDENT_STRUGGLING)
    steady = await run("student.weak_subject_analysis", repo, user=STUDENT_STEADY)
    assert struggling["data"]["weak_subjects"] and not steady["data"]["weak_subjects"]


async def test_other_school_sees_nothing(repo):
    with pytest.raises(ToolError) as exc:
        await run("student.weak_subject_analysis", repo, school="other-school")
    assert exc.value.status_code == 404


async def test_student_id_cannot_be_supplied_in_the_request(repo):
    for field in ("student_id", "studentId", "user_id"):
        with pytest.raises(ToolError) as exc:
            await run("student.weak_subject_analysis", repo, tool_input={field: STUDENT_STEADY})
        assert exc.value.status_code == 422


async def test_unknown_subject_filter_is_a_404(repo):
    with pytest.raises(ToolError) as exc:
        await run("student.weak_subject_analysis", repo, tool_input={"subject": "Astronomy"})
    assert exc.value.status_code == 404 and "subject" in exc.value.detail


async def test_no_marks_at_all_is_a_404(repo):
    with pytest.raises(ToolError) as exc:
        await run("student.weak_subject_analysis", repo, user="brand-new-student")
    assert exc.value.status_code == 404


async def test_no_records_source_configured_is_a_503():
    with pytest.raises(ToolError) as exc:
        await run("student.weak_subject_analysis", None)
    assert exc.value.status_code == 503


@pytest.mark.parametrize("role", ["parent", "teacher", "admin", None])
async def test_other_roles_cannot_read_student_records(repo, role):
    with pytest.raises(ToolError) as exc:
        await run("student.progress_prediction", repo, role=role)
    assert exc.value.status_code == 403


async def test_progress_prediction_reports_the_computed_band(repo):
    llm = FakeLLM()
    result = await run("student.progress_prediction", repo, llm=llm)
    assert result["data"]["band"] == "medium"
    assert "never change it" in llm.calls[0]["system"]


async def test_progress_prediction_for_a_new_student_still_answers_gently(repo):
    llm = FakeLLM()
    result = await run("student.progress_prediction", repo, user=STUDENT_NEW, llm=llm)
    assert result["data"]["band"] == "insufficient_data"
    assert len(llm.calls) == 1


async def test_improvement_plan_searches_the_library_for_the_weak_subject(repo, monkeypatch, chunks):
    queries = []

    async def fake(db, query, *a, **k):
        queries.append(query)
        return chunks

    monkeypatch.setattr(tool_runner, "retrieve_chunks", fake)
    llm = FakeLLM()
    result = await run("student.improvement_plan", repo, llm=llm, standard_id="std-10", medium="english",
                       tool_input={"weeks": 3, "hours_per_week": 6})
    assert queries == ["Mathematics"]
    assert result["grounded"] is True and result["sources"]
    user_msg = llm.calls[0]["messages"][0]["content"]
    assert '"plan_weeks": 3' in user_msg and '"hours_per_week": 6' in user_msg
    assert "CLASS_MATERIAL" in user_msg


async def test_improvement_plan_without_class_scope_skips_the_library_instead_of_failing(repo):
    result = await run("student.improvement_plan", repo)  # no standard_id/medium; retrieval would raise
    assert result["grounded"] is False and result["sources"] == []


async def test_improvement_plan_with_no_weak_subject_targets_the_lowest_one(repo, monkeypatch):
    queries = []

    async def fake(db, query, *a, **k):
        queries.append(query)
        return []

    monkeypatch.setattr(tool_runner, "retrieve_chunks", fake)
    await run("student.improvement_plan", repo, user=STUDENT_STEADY, standard_id="s", medium="english")
    assert len(queries) == 1 and queries[0] in {"Mathematics", "Science", "English", "Gujarati", "Social Science"}


@pytest.mark.parametrize("bad", [{"weeks": 0}, {"weeks": 13}, {"hours_per_week": 0}, {"hours_per_week": 99}])
async def test_improvement_plan_input_limits(repo, bad):
    with pytest.raises(ToolError) as exc:
        await run("student.improvement_plan", repo, tool_input=bad)
    assert exc.value.status_code == 422


async def test_schedule_reminders_use_no_model_and_the_school_timezone(repo):
    llm = FakeLLM()
    result = await run("student.schedule_reminders", repo, llm=llm, tool_input={"lead_minutes": 10})
    assert llm.calls == []
    out = result["output"]
    assert out["delivery"] == "not_sent" and out["count"] == len(out["reminders"]) == 1  # the demo timetable has one Friday period
    assert out["reminders"][0]["subject"] == "Social Science"
    assert out["reminders"][0]["remind_at"] == "2026-10-02T08:50+05:30"


@pytest.mark.parametrize("bad", [{"lead_minutes": 1}, {"lead_minutes": 500}, {"days": 0}, {"days": 30}])
async def test_schedule_reminder_input_limits(repo, bad):
    with pytest.raises(ToolError) as exc:
        await run("student.schedule_reminders", repo, tool_input=bad)
    assert exc.value.status_code == 422


async def test_schedule_reminders_need_a_timetable(repo):
    with pytest.raises(ToolError) as exc:
        await run("student.schedule_reminders", repo, user=STUDENT_NEW)
    assert exc.value.status_code == 404 and "timetable" in exc.value.detail


async def test_model_output_that_breaks_the_schema_is_rejected(repo):
    llm = FakeLLM([{"summary": 1}, {"nope": True}])
    with pytest.raises(ToolError) as exc:
        await run("student.weak_subject_analysis", repo, llm=llm)
    assert exc.value.status_code == 502


# --- HTTP ---------------------------------------------------------------------------------


@pytest.fixture
def http(repo):
    def build(records, user=STUDENT_STRUGGLING, role="student", school=DEMO_SCHOOL):
        app.dependency_overrides[get_current_user] = lambda: CurrentUser(
            student_id=user, role=role, school_id=school)
        app.dependency_overrides[get_llm] = lambda: FakeLLM()
        app.dependency_overrides[get_records] = lambda: records

        async def no_db():
            yield None

        app.dependency_overrides[get_db] = no_db
        return TestClient(app)

    yield build
    app.dependency_overrides.clear()


def test_http_503_when_records_are_not_configured(http):
    r = http(None).post("/v1/tools/run", json={"tool_id": "student.weak_subject_analysis", "input": {}})
    assert r.status_code == 503


def test_http_weak_subjects_with_fake_records(http, repo):
    r = http(repo).post("/v1/tools/run", json={"tool_id": "student.weak_subject_analysis", "input": {}})
    assert r.status_code == 200
    body = r.json()
    assert body["data"]["weak_subjects"][0]["subject"] == "Mathematics"
    assert set(body["output"]) == {"summary", "weak_subjects", "strengths", "next_steps"}


def test_http_reminders(http, repo):
    r = http(repo).post("/v1/tools/run", json={"tool_id": "student.schedule_reminders", "input": {"days": 1}})
    assert r.status_code == 200 and r.json()["output"]["delivery"] == "not_sent"


def test_http_404_for_a_student_without_records(http, repo):
    r = http(repo, user="nobody").post(
        "/v1/tools/run", json={"tool_id": "student.progress_prediction", "input": {}})
    assert r.status_code == 404


def test_http_parent_is_refused(http, repo):
    r = http(repo, role="parent").post(
        "/v1/tools/run", json={"tool_id": "student.progress_prediction", "input": {}})
    assert r.status_code == 403
