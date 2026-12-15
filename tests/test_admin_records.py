"""A2: admin records tools on fake data -- calculations (checked by hand against the demo school), the school
boundary, the no-ids-in-the-narrative rule, and the HTTP behaviour. No database, model or network."""
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import jsonschema
import pytest
from fastapi.testclient import TestClient

from app.analytics import admin as aa
from app.api.deps import CurrentUser, get_current_user
from app.api.routes.tools import get_llm, get_records
from app.config import settings
from app.db.base import get_db
from app.main import app
from app.records.fake import demo_records
from app.records.fake_admin import ADMIN, OTHER_ADMIN
from app.records.fake_teacher import CLASS_8A, CLASS_8B, CLASS_8C, DEMO_SCHOOL, OTHER_SCHOOL, sid
from app.records.models import (
    AdmissionRecord, EventParticipation, SchoolInvoice, SchoolRemark, StaffAssignment, StaffAttendanceDay,
)
from app.services import tool_runner
from app.services.tool_runner import ToolError, run_tool
from app.tools.admin_assist import CONTEXT_ROUTES
from app.tools.registry import get_tool
from app.tools.render import render_markdown
from tests.conftest import FakeLLM

TODAY = date(2026, 10, 2)  # a Friday
NOW = datetime(2026, 10, 2, 3, 0, tzinfo=timezone.utc)  # 08:30 in India
RECORDS_CONTEXTS = [c for c, r in CONTEXT_ROUTES.items() if r.needs_records and r.kind == "tool"]
RULES_ONLY = ["admin.teacher_attendance_pattern", "admin.teacher_workload_alerts", "admin.task_prioritization"]


@pytest.fixture
def repo():
    return demo_records(TODAY)


@pytest.fixture(autouse=True)
def no_retrieval(monkeypatch):
    async def boom(*a, **k):
        raise AssertionError("unexpected retrieval call")

    monkeypatch.setattr(tool_runner, "retrieve_chunks", boom)


async def run(tool_id, repo, *, school=DEMO_SCHOOL, user=ADMIN, role="schooladmin", tool_input=None, llm=None, **kw):
    return await run_tool(spec=get_tool(tool_id), db=None, llm=llm or FakeLLM(), school_id=school, user_id=user,
                          role=role, tool_input=tool_input or {}, records=repo, now=NOW, strict_scope=False, **kw)


async def data(tool_id, repo, **kw):
    return (await run(tool_id, repo, **kw))["data"]


# --- the demo data is what the tests below assume ------------------------------------------------------------------


async def test_demo_school_shape(repo):
    assert [c.class_id for c in await repo.get_school_classes(DEMO_SCHOOL)] == [CLASS_8A, CLASS_8B, CLASS_8C]
    assert len(await repo.get_staff_attendance(DEMO_SCHOOL)) == 120  # 3 staff x 40 days
    assert len(await repo.get_staff_assignments(DEMO_SCHOOL)) == 9
    assert len(await repo.get_school_invoices(DEMO_SCHOOL)) == 25
    assert len(await repo.get_school_classes(OTHER_SCHOOL)) == 1


# --- school-wide results -------------------------------------------------------------------------------------------------


async def test_class_performance_covers_every_class_and_ranks_them(repo):
    out = await data("admin.class_performance", repo)
    assert [c["class_id"] for c in out["classes"]] == [CLASS_8A, CLASS_8B, CLASS_8C]
    assert out["school"]["classes"] == 3 and out["school"]["students"] == 25 and out["school"]["pass_mark"] == 35.0
    assert (out["school"]["below_pass"], out["school"]["near_pass_line"]) == (1, 3)  # judged subject by subject
    assert out["classes"][0]["below_pass"] == 1  # 8a-s10's latest maths mark is 29, though Science (95) was marked later
    assert out["lowest_classes"][0] == {"class_name": "Class 8C", "latest_mean": 75.0}
    assert out["highest_classes"][0]["class_name"] == "Class 8B"
    assert out["school"]["latest_mean"] == 78.1  # (77.7 x 12 + 80.5 x 8 + 75.0 x 5) / 25


async def test_a_single_class_can_be_asked_for(repo):
    out = await data("admin.class_performance", repo, tool_input={"class_id": CLASS_8B})
    assert [c["class_id"] for c in out["classes"]] == [CLASS_8B] and out["school"]["students"] == 8


async def test_a_class_that_is_not_in_the_school_is_the_same_404_as_one_that_does_not_exist(repo):
    messages = set()
    for class_id in ("class-nope", "class-9z"):
        with pytest.raises(ToolError) as exc:
            await run("admin.marks_analysis", repo, tool_input={"class_id": class_id})
        assert exc.value.status_code == 404
        messages.add(exc.value.detail)
    assert messages == {"No records found for that class"}


async def test_marks_analysis_school_numbers(repo):
    out = await data("admin.marks_analysis", repo)
    assert {c["class_id"] for c in out["classes"]} == {CLASS_8A, CLASS_8B, CLASS_8C}
    assert out["highest_average"]["class_name"] == "Class 8B" and out["lowest_average"]["class_name"] == "Class 8A"
    assert out["pass_mark"] == 35.0 and out["school_exams"][-1]["marks"] == 36 and "students" not in out["school_exams"][-1]
    by_class = {c["class_id"]: c for c in out["classes"]}
    assert by_class[CLASS_8A]["students_declining_in_a_subject"] == 4 and by_class[CLASS_8B]["pass_risk_count"] == 0


async def test_academic_insights_finds_the_gap_between_classes_in_a_subject(repo):
    out = await data("admin.academic_insights", repo)
    maths = next(s for s in out["subjects"] if s["subject"] == "Mathematics")
    assert maths["weakest_class"]["class_name"] == "Class 8A" and maths["strongest_class"]["class_name"] == "Class 8B"
    assert maths["gap_between_classes"] == 18.7 and maths["students"] == 20 and maths["pass_rate"] == 95.0
    assert out["weakest_subjects"][0] == "Mathematics"  # lowest school mean first


async def test_weak_students_counts_everyone_and_lists_the_worst_first(repo):
    out = await data("admin.weak_student_detection", repo)
    flagged = {f["student_id"]: f for f in out["flagged"]}
    assert {sid("class-8a", 7), sid("class-8a", 8), sid("class-8a", 10)} <= set(flagged)
    assert all(f["class_id"] == CLASS_8A for f in flagged.values())  # 8B and 8C have nobody to flag
    assert out["school"]["students"] == 25
    assert (out["school"]["high"], out["school"]["medium"]) == (2, 3)  # the same as the teacher's own view of 8A
    assert [f["student_id"] for f in out["flagged"][:2]] == [sid("class-8a", 10), sid("class-8a", 8)]  # high first, weakest first
    assert out["flagged_listed"] == len(out["flagged"]) == 5
    assert all(s.startswith("Mathematics") or s.startswith("attendance") for f in out["flagged"] for s in f["signals"][:1])


async def test_the_flagged_list_is_capped_but_the_counts_cover_everyone(repo, monkeypatch):
    monkeypatch.setattr(aa, "LISTED", 2)
    out = await data("admin.weak_student_detection", repo)
    assert len(out["flagged"]) == 2 and out["flagged_listed"] == 2
    assert out["school"]["high"] + out["school"]["medium"] > 2


async def test_progress_prediction_gives_band_counts_not_marks(repo):
    out = await data("admin.student_progress_prediction", repo)
    counts = out["school"]["counts"]
    assert counts == {"high": 2, "medium": 2, "low": 20, "insufficient_data": 1}
    assert [w["student_id"] for w in out["watch_list"]][:2] == [sid("class-8a", 8), sid("class-8a", 10)]


async def test_improvement_focus_ranks_groups_that_need_attention_first(repo):
    out = await data("admin.improvement_plans", repo, tool_input={"weeks": 6})
    assert out["plan_weeks"] == 6
    first = out["focus_areas"][0]
    assert (first["class_name"], first["subject"], first["needs_attention"]) == ("Class 8A", "Mathematics", True)
    assert out["groups_needing_attention"] == 1  # Class 8A maths: a student is below the pass mark
    assert [a["needs_attention"] for a in out["focus_areas"]] == [True, False, False, False]


async def test_improvement_plan_searches_the_library_when_the_class_is_sent(repo, monkeypatch, chunks):
    queries = []

    async def fake(db, query, *a, **k):
        queries.append(query)
        return chunks

    monkeypatch.setattr(tool_runner, "retrieve_chunks", fake)
    result = await run("admin.improvement_plans", repo, standard_id="std-8-gseb", medium="english")
    assert result["grounded"] is True and queries == ["Mathematics"]  # only the groups that need attention


async def test_improvement_plan_without_a_class_skips_the_library(repo):
    assert (await run("admin.improvement_plans", repo))["grounded"] is False


# --- syllabus ----------------------------------------------------------------------------------------------------------


async def test_syllabus_overview_puts_the_class_that_is_behind_first(repo):
    out = await data("admin.syllabus_completion_alerts", repo)
    first = out["classes"][0]
    assert first["class_id"] == CLASS_8A and first["subjects_behind"] == 1
    assert len(first["subjects"][0]["overdue"]) == 3
    assert out["school"] == {"classes": 2, "classes_behind": 1, "subjects_behind": 1}
    assert out["classes"][1]["other_subjects"][0]["pace"] == "ahead"  # 8B: summarised, not listed in full


# --- staff -------------------------------------------------------------------------------------------------------------


async def test_staff_attendance_flags_each_kind_of_pattern(repo):
    out = await data("admin.teacher_attendance_pattern", repo)
    assert out["staff"] == 3 and out["flagged_count"] == 2 and out["school_rate"] == 91.4
    run_, monday = out["flagged"]  # more flags first
    assert run_["staff_id"] == "teacher-demo-3" and run_["longest_absent_run"] == 4 and run_["leave_days"] == 2
    assert {f["flag"] for f in run_["flags"]} == {"low_attendance", "recent_drop", "absent_run"}
    assert monday["staff_id"] == "teacher-demo" and monday["attendance_rate"] == 85.0
    assert {f["flag"] for f in monday["flags"]} == {"low_attendance", "weekday_pattern"}
    assert "6 of 6 absences fall on a Monday" in [f["detail"] for f in monday["flags"]]


async def test_approved_leave_and_late_days_are_not_absences(repo):
    out = await data("admin.teacher_attendance_pattern", repo)
    assert "teacher-demo-2" not in {s["staff_id"] for s in out["flagged"]}  # 2 leave days, 1 late day, no absence
    only_leave = [StaffAttendanceDay("x", TODAY - timedelta(days=i), "leave") for i in range(5)]
    assert aa.staff_attendance_pattern(only_leave, TODAY) == {"has_data": False}


async def test_no_staff_attendance_is_a_404(repo):
    repo.set_school_rows(DEMO_SCHOOL, "staff_attendance", [])
    with pytest.raises(ToolError) as exc:
        await run("admin.teacher_attendance_pattern", repo)
    assert exc.value.status_code == 404 and "staff attendance" in exc.value.detail


async def test_workload_alerts_heavy_light_and_unknown(repo):
    out = await data("admin.teacher_workload_alerts", repo)
    assert out["staff"] == 4 and out["staff_with_known_load"] == 3
    assert (out["mean_periods"], out["median_periods"], out["light_load_count"]) == (16.3, 12, 1)
    heavy, unknown = out["flagged"]
    assert heavy["staff_id"] == "teacher-demo" and heavy["periods_per_week"] == 33 and heavy["classes"] == 3
    assert heavy["flags"] == [{"flag": "heavy_week", "detail": "33 periods a week (the guide limit is 30)"}]
    assert unknown["staff_id"] == "teacher-demo-3" and unknown["periods_per_week"] is None
    assert unknown["flags"][0]["flag"] == "periods_unknown"


async def test_a_partly_known_load_says_at_least():
    rows = [StaffAssignment("t", "c1", "C1", "Maths", 31), StaffAssignment("t", "c2", "C2", "Maths", None)]
    flags = aa.staff_workload(rows)["flagged"][0]["flags"]
    assert flags[0]["detail"].startswith("at least 31 periods a week") and flags[1]["flag"] == "periods_unknown"


async def test_too_many_classes_is_flagged_on_its_own():
    rows = [StaffAssignment("t", f"c{i}", f"C{i}", "Art", 2) for i in range(7)]
    assert [f["flag"] for f in aa.staff_workload(rows)["flagged"][0]["flags"]] == ["many_classes"]


async def test_workload_analysis_adds_the_admins_own_open_tasks(repo):
    out = await data("admin.workload_analysis", repo)
    assert out["admin_tasks"] == {"open": 5, "overdue": 1, "due_today": 1}
    assert out["flagged_count"] == 2


async def test_task_prioritization_ranks_the_admins_own_tasks(repo):
    out = await data("admin.task_prioritization", repo)
    assert [t["title"] for t in out["tasks"][:2]] == ["Approve the exam timetable", "Sign the staff leave requests"]
    assert (out["open_tasks"], out["overdue"], out["due_today"], out["minutes_overdue_and_today"]) == (5, 1, 1, 90)
    assert out["tasks"][0]["rationale"] == "Overdue by 3 days, high importance"
    reply = render_markdown("admin.task_prioritization", out)
    assert reply.startswith("**Your open tasks, most urgent first** (1 overdue, 1 due today):")


async def test_each_admin_sees_only_their_own_tasks(repo):
    other = await data("admin.task_prioritization", repo, school=OTHER_SCHOOL, user=OTHER_ADMIN)
    assert [t["title"] for t in other["tasks"]] == ["Other school task"]
    with pytest.raises(ToolError) as exc:
        await run("admin.task_prioritization", repo, user="admin-without-tasks")
    assert exc.value.status_code == 404


# --- participation and behaviour -----------------------------------------------------------------------------------------


async def test_participation_rates(repo):
    out = await data("admin.participation_analysis", repo)
    assert out["overall_rate"] == 72.0 and out["threshold"] == 50.0
    sports, fair = out["events"]
    assert (sports["event"], sports["rate"], sports["classes_below_threshold"]) == ("Sports Day", 72.0, ["Class 8B"])
    assert fair["classes_below_threshold"] == []  # Class 8A took 6 of 12 = 50%: at the line, not below it
    assert out["lowest_class"] == {"class_name": "Class 8B", "rate": 62.5}
    assert [c["rate"] for c in out["classes"]] == [62.5, 70.8, 90.0]


async def test_events_nobody_was_eligible_for_are_ignored():
    rows = [EventParticipation("E", TODAY, "c", "C", 0, 0)]
    assert aa.participation_overview(rows) == {"has_data": False}


async def test_behaviour_counts_topics_in_the_window_and_never_reads_the_text(repo):
    out = await data("admin.behavior_participation", repo)
    assert out["window_days"] == 90 and out["remarks"] == 16 and out["by_topic"] == {"DISCIPLINE": 10, "GENERAL": 4, "MARKS": 2}
    repeated = out["students_with_repeated_discipline_notes"]
    assert repeated["count"] == 3 and repeated["student_ids"] == [sid("class-8a", n) for n in (7, 8, 10)]
    assert out["classes_by_discipline_notes"][0] == {"class_id": CLASS_8A, "discipline_notes": 9, "all_notes": 13}
    assert out["participation"]["overall_rate"] == 72.0 and "has_data" not in out["participation"]
    assert not hasattr(SchoolRemark, "body") and "body" not in SchoolRemark.__dataclass_fields__


async def test_a_remark_older_than_90_days_is_ignored(repo):
    out = await data("admin.behavior_participation", repo)
    assert sid("class-8a", 9) not in out["students_with_repeated_discipline_notes"]["student_ids"]
    assert out["by_topic"]["DISCIPLINE"] == 10  # the 200-day-old note is not counted


# --- fees, admissions, KPIs ------------------------------------------------------------------------------------------------


async def test_kpis_combine_results_attendance_fees_and_admissions(repo):
    out = await data("admin.performance_insights", repo)
    assert out["missing_sections"] == [] and out["results"]["students"] == 25
    fees = out["fees"]
    assert (fees["billed"], fees["collected"], fees["collection_rate"], fees["collection_rate_low"]) == (250000, 188000, 75.2, True)
    assert (fees["overdue_invoices"], fees["overdue_balance"], fees["students_with_overdue"]) == (5, 50000, 5)
    assert fees["overdue_by_age"] == {"1_to_30_days": 0, "31_to_60_days": 40000, "over_60_days": 10000}
    adm = out["admissions"]
    assert adm["this_year_to_date"]["admitted"] == 12 and adm["last_year_same_period"]["admitted"] == 52
    assert adm["admitted_change_vs_last_year"] == -40 and adm["enquiry_to_admitted_percent"] == 18.8
    assert out["attendance"]["overall_rate"] == 92.3


async def test_a_partly_paid_invoice_that_is_not_yet_due_is_not_overdue():
    inv = [SchoolInvoice("s", "c", TODAY + timedelta(days=10), 10000, 4000, "partial")]
    fees = aa.fees_overview(inv, TODAY)
    assert fees["overdue_invoices"] == 0 and fees["collected"] == 4000 and fees["collection_rate"] == 40.0


async def test_cancelled_and_draft_invoices_are_not_billed():
    inv = [SchoolInvoice("s", "c", TODAY, 5000, 0, "cancelled"), SchoolInvoice("s", "c", TODAY, 5000, 0, "draft")]
    assert aa.fees_overview(inv, TODAY) == {"has_data": False}


async def test_the_report_names_sections_with_no_data(repo):
    repo.set_school_rows(DEMO_SCHOOL, "invoices", [])
    repo.set_school_rows(DEMO_SCHOOL, "admissions", [])
    out = await data("admin.report_generator", repo)
    assert out["missing_sections"] == ["fees", "admissions"] and "fees" not in out


async def test_kpis_with_nothing_recorded_is_a_404(repo):
    for kind in ("invoices", "admissions"):
        repo.set_school_rows("school-empty", kind, [])
    repo.set_school_rows("school-empty", "classes", [aa.SchoolClass("c1", "Class 1")])
    with pytest.raises(ToolError) as exc:
        await run("admin.performance_insights", repo, school="school-empty")
    assert exc.value.status_code == 404


# --- demand forecast -----------------------------------------------------------------------------------------------------


async def test_demand_forecast_is_a_straight_line_with_a_range(repo):
    out = await data("admin.demand_prediction", repo)
    school = out["school"]
    assert [h["admitted"] for h in school["history"]] == [40, 46, 52] and school["forecast_year"] == 2026
    assert (school["expected"], school["low"], school["high"], school["change_per_year"]) == (58, 55, 61, 6.0)
    assert school["confidence"] == "low" and school["years_used"] == 3
    classes = {c["class_name"]: c for c in out["classes"]}
    assert (classes["Class 1"]["expected"], classes["Class 5"]["expected"]) == (42, 16)
    assert out["admitted_so_far_this_year"] == 12 and "not seat or capacity aware" in out["method"]


async def test_two_years_are_not_enough_for_a_forecast():
    rows = [AdmissionRecord(date(2024, 6, 1), "Class 1", "admitted")] * 5 + [AdmissionRecord(date(2025, 6, 1), "Class 1", "admitted")] * 6
    assert aa.demand_forecast(rows, TODAY) == {"has_data": False}


async def test_an_untidy_history_gets_a_wider_range_and_never_goes_below_zero():
    counts = {2020: 50, 2021: 30, 2022: 20, 2023: 8, 2024: 2, 2025: 1}
    rows = [AdmissionRecord(date(y, 6, 1), "Class 1", "admitted") for y, n in counts.items() for _ in range(n)]
    school = aa.demand_forecast(rows, TODAY)["school"]
    assert school["low"] >= 0 and school["low"] <= school["expected"] <= school["high"] and school["years_used"] == 6
    assert school["confidence"] == "medium"


async def test_an_incomplete_current_year_does_not_drag_the_trend_down(repo):
    out = await data("admin.demand_prediction", repo)
    assert all(h["year"] < TODAY.year for h in out["school"]["history"])


async def test_forecast_needs_history_in_a_school_that_has_little(repo):
    with pytest.raises(ToolError) as exc:
        await run("admin.demand_prediction", repo, school=OTHER_SCHOOL, user=OTHER_ADMIN)  # one year only
    assert exc.value.status_code == 404 and "full years of admissions" in exc.value.detail


# --- the school boundary -------------------------------------------------------------------------------------------------


async def test_another_school_sees_only_its_own_rows(repo):
    kw = dict(school=OTHER_SCHOOL, user=OTHER_ADMIN)
    staff = await data("admin.teacher_attendance_pattern", repo, **kw)
    assert [s["staff_id"] for s in staff["flagged"]] == ["other-staff"] and staff["staff"] == 1
    workload = await data("admin.teacher_workload_alerts", repo, **kw)
    assert [s["staff_id"] for s in workload["flagged"]] == ["other-staff"] and workload["flagged"][0]["periods_per_week"] == 50
    fees = (await data("admin.performance_insights", repo, **kw))["fees"]
    assert fees["billed"] == 99999 and fees["students_with_overdue"] == 1
    classes = (await data("admin.class_performance", repo, **kw))["classes"]
    assert [(c["class_id"], c["students"]) for c in classes] == [(CLASS_8A, 3)]  # same class id, its own 3 students


async def test_the_demo_school_never_shows_the_other_schools_rows(repo):
    for tool_id in ("admin.teacher_attendance_pattern", "admin.teacher_workload_alerts", "admin.performance_insights"):
        assert "other-staff" not in str(await data(tool_id, repo)) and "99999" not in str(await data(tool_id, repo))


# --- no model call, ids and prompts ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("tool_id", RULES_ONLY)
async def test_rules_only_tools_do_not_call_a_model(repo, tool_id):
    llm = FakeLLM()
    result = await run(tool_id, repo, llm=llm)
    assert llm.calls == [] and result["output"] == result["data"]
    jsonschema.Draft202012Validator(get_tool(tool_id).output_schema).validate(result["output"])


async def test_staff_alert_reply_has_counts_but_no_staff_ids(repo):
    for tool_id in ("admin.teacher_attendance_pattern", "admin.teacher_workload_alerts"):
        result = await run(tool_id, repo)
        reply = render_markdown(tool_id, result["output"])
        assert reply.startswith("**2 of ") and "teacher-demo" not in reply
    assert render_markdown("admin.teacher_attendance_pattern", {"flagged": []}) == "No staff members are flagged."


@pytest.mark.parametrize("tool_id", [t for t in (s.id for s in __import__("app.tools.registry", fromlist=["list_tools"]).list_tools(portal="admin"))
                                      if get_tool(t).compute and get_tool(t).uses_llm])
async def test_narrated_tools_send_the_data_and_the_id_rule_to_the_model(repo, tool_id):
    llm = FakeLLM()
    await run(tool_id, repo, llm=llm)
    call = llm.calls[0]
    assert "NEVER write an id or a name" in call["system"]
    assert "COMPUTED_DATA" in call["messages"][-1]["content"]


async def test_narrative_that_repeats_a_student_id_is_rejected_and_retried(repo):
    leaky = {"summary": "Student 8a-s10 needs urgent help", "patterns": [], "class_priorities": [], "interventions": [], "follow_up": []}
    clean = {**leaky, "summary": "Three students need urgent help"}
    llm = FakeLLM([leaky, clean])
    result = await run("admin.weak_student_detection", repo, llm=llm)
    assert len(llm.calls) == 2 and result["output"]["summary"] == "Three students need urgent help"


async def test_narrative_that_repeats_a_staff_id_is_also_rejected(repo):
    leaky = {"summary": "teacher-demo-3 carries too much", "risks": [], "suggestions": []}
    llm = FakeLLM([leaky, leaky])
    with pytest.raises(ToolError) as exc:
        await run("admin.workload_analysis", repo, llm=llm)
    assert exc.value.status_code == 502 and len(llm.calls) == 2


async def test_demand_prediction_prompt_says_the_figures_are_final(repo):
    llm = FakeLLM()
    await run("admin.demand_prediction", repo, llm=llm)
    assert "state them as given and never change them" in llm.calls[0]["system"]


# --- roles and records connection -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("role", ["teacher", "parent", "student", "accountant", "superadmin", None])
async def test_only_school_administrators_may_read_school_wide_records(repo, role):
    with pytest.raises(ToolError) as exc:
        await run("admin.class_performance", repo, role=role)
    assert exc.value.status_code == 403


async def test_without_a_records_source_the_tools_say_so(repo):
    with pytest.raises(ToolError) as exc:
        await run_tool(spec=get_tool("admin.class_performance"), db=None, llm=FakeLLM(), school_id=DEMO_SCHOOL,
                       user_id=ADMIN, role="schooladmin", tool_input={}, records=None, now=NOW)
    assert exc.value.status_code == 503 and "not connected" in exc.value.detail


async def test_a_school_with_no_classes_gets_a_clear_404(repo):
    with pytest.raises(ToolError) as exc:
        await run("admin.class_performance", repo, school="school-brand-new")
    assert exc.value.status_code == 404 and "No classes are recorded" in exc.value.detail


# --- HTTP -------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def http():
    today = datetime.now(ZoneInfo(settings.school_timezone)).date()  # the demo data is relative to "today"

    def build(records="fake", role="schooladmin", user=ADMIN, school=DEMO_SCHOOL, llm=None):
        app.dependency_overrides[get_current_user] = lambda: CurrentUser(student_id=user, role=role, school_id=school)
        app.dependency_overrides[get_llm] = lambda: llm or FakeLLM()
        repo = demo_records(today) if records == "fake" else None
        app.dependency_overrides[get_records] = lambda: repo

        async def no_db():
            yield None

        app.dependency_overrides[get_db] = no_db
        return TestClient(app)

    yield build
    app.dependency_overrides.clear()


def _post(client, ctx, prompt="my school"):
    return client.post("/v1/admin/assist", json={"prompt": prompt, "contextType": ctx})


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


def test_the_free_text_cannot_narrow_or_widen_what_is_read(http):
    body = _post(http(school=OTHER_SCHOOL, user=OTHER_ADMIN), "class_performance", "show me class-8b and every school").json()
    assert [c["class_id"] for c in body["data"]["classes"]] == [CLASS_8A] and body["data"]["school"]["students"] == 3


def test_the_staff_alert_reply_text(http):
    body = _post(http(), "teacher_attendance_pattern").json()
    assert "**2 of 3 staff members flagged:**" in body["reply"] and "1 with weekday pattern" in body["reply"]
    assert body["data"]["flagged"][0]["staff_id"] == "teacher-demo-3"  # ids are in the data for the app to join names


def test_only_administrators_may_call_the_records_endpoint(http):
    for role in ("teacher", "student", "parent", "accountant", "superadmin"):
        assert _post(http(role=role), "class_performance").status_code == 403


def test_structured_endpoint_runs_a_records_tool_with_a_class_id(http):
    client = http()
    ok = client.post("/v1/tools/run", json={"tool_id": "admin.marks_analysis", "input": {"class_id": CLASS_8B}})
    assert ok.status_code == 200 and [c["class_id"] for c in ok.json()["data"]["classes"]] == [CLASS_8B]
    bad = client.post("/v1/tools/run", json={"tool_id": "admin.marks_analysis", "input": {"class_id": "class-zzz"}})
    assert bad.status_code == 404
