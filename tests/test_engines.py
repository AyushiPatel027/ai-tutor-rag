"""T3/A3: the engines (plagiarism similarity, room allocation), lesson tracking and the teacher's participation
tool. No database, model or network."""
import json
from datetime import date, datetime, timezone

import jsonschema
import pytest
from fastapi.testclient import TestClient

from app.analytics import admin as aa
from app.analytics import engines as eng
from app.api.deps import CurrentUser, get_current_user
from app.api.routes.tools import get_llm, get_records
from app.db.base import get_db
from app.main import app
from app.records.fake import demo_records
from app.records.fake_admin import ADMIN, OTHER_ADMIN
from app.records.fake_teacher import CLASS_8C, DEMO_SCHOOL, OTHER_SCHOOL, TEACHER, TEACHER_2
from app.records.models import LessonRecord
from app.services import tool_runner
from app.services.tool_runner import ToolError, run_tool
from app.tools.assist_routes import PromptError
from app.tools.engines import build_plagiarism, build_rooms
from app.tools.examples import ADMIN_EXAMPLES, ADMIN_PROMPTS, TEACHER_EXAMPLES, TEACHER_PROMPTS
from app.tools.registry import get_tool
from tests.conftest import FakeLLM

TODAY = date(2026, 10, 2)
NOW = datetime(2026, 10, 2, 3, 0, tzinfo=timezone.utc)
SHARED = "photosynthesis is the process by which green plants use sunlight water and carbon dioxide to make glucose that the plant then uses for growth and energy every single day"


@pytest.fixture
def repo():
    return demo_records(TODAY)


@pytest.fixture(autouse=True)
def no_retrieval(monkeypatch):
    async def boom(*a, **k):
        raise AssertionError("unexpected retrieval call")

    monkeypatch.setattr(tool_runner, "retrieve_chunks", boom)


async def run(tool_id, repo=None, *, school=DEMO_SCHOOL, user=ADMIN, role="schooladmin", tool_input=None, llm=None):
    return await run_tool(spec=get_tool(tool_id), db=None, llm=llm or FakeLLM(), school_id=school, user_id=user, role=role,
                          tool_input=tool_input or {}, records=repo, now=NOW, strict_scope=False)


# --- plagiarism --------------------------------------------------------------------------------------------------------


def test_copied_wording_is_flagged_with_the_shared_passage():
    a = SHARED + " and then they release oxygen into the air"
    b = "my own notes first. " + SHARED + " while the rest of this answer is completely different from the other"
    c = "the french revolution began in 1789 when the estates general met and the bastille fell soon after that day which changed the history of france and of europe"
    out = eng.similarity_report([{"label": "A", "text": a}, {"label": "B", "text": b}, {"label": "C", "text": c}])
    assert out["compared"] == 3 and out["pairs_checked"] == 3 and out["flagged_pairs"] == 1
    pair = out["pairs"][0]
    assert (pair["a"], pair["b"]) == ("A", "B") and pair["similarity"] >= 40
    assert SHARED in pair["shared_passages"][0]


def test_identical_texts_are_high_and_independent_texts_are_not_flagged():
    out = eng.similarity_report([{"label": "A", "text": SHARED + " today"}, {"label": "B", "text": SHARED + " today"}])
    assert out["pairs"][0]["similarity"] == 100.0 and out["pairs"][0]["level"] == "high"
    other = "the cat sat on the mat and looked at the moon while the dog slept by the door all night"
    out = eng.similarity_report([{"label": "A", "text": SHARED}, {"label": "B", "text": other}])
    assert out["flagged_pairs"] == 0 and out["pairs"] == []


def test_case_and_punctuation_do_not_hide_copying():
    out = eng.similarity_report([{"label": "A", "text": SHARED}, {"label": "B", "text": SHARED.upper().replace(" ", ",  ")}])
    assert out["pairs"][0]["similarity"] == 100.0


def test_too_short_submissions_are_named_not_compared():
    out = eng.similarity_report([{"label": "A", "text": SHARED}, {"label": "B", "text": "copied"}, {"label": "C", "text": SHARED}])
    assert out["too_short_to_compare"] == ["B"] and out["compared"] == 2 and out["flagged_pairs"] == 1


def test_gujarati_text_is_compared_too():
    text = "પ્રકાશસંશ્લેષણ એ પ્રક્રિયા છે જેમાં લીલા છોડ સૂર્યપ્રકાશ પાણી અને કાર્બન ડાયોક્સાઇડ વડે ખોરાક બનાવે છે અને ઓક્સિજન છોડે છે"
    out = eng.similarity_report([{"label": "A", "text": text}, {"label": "B", "text": text}])
    assert out["pairs"][0]["similarity"] == 100.0


def test_the_free_text_split_needs_two_pieces():
    got = build_plagiarism("first answer\n---\nsecond answer\n  ----  \nthird")
    assert [s["label"] for s in got["submissions"]] == ["Submission 1", "Submission 2", "Submission 3"]
    with pytest.raises(PromptError, match="at least two submissions"):
        build_plagiarism("only one answer, no separator")


async def test_plagiarism_tool_makes_no_model_call_and_needs_no_records():
    llm = FakeLLM()
    result = await run("teacher.plagiarism_check", None, user=TEACHER, role="teacher", llm=llm,
                       tool_input=TEACHER_EXAMPLES["teacher.plagiarism_check"])
    assert llm.calls == [] and result["output"]["flagged_pairs"] == 1
    jsonschema.Draft202012Validator(get_tool("teacher.plagiarism_check").output_schema).validate(result["output"])


async def test_duplicate_labels_are_rejected():
    subs = [{"label": "A", "text": SHARED}, {"label": "A", "text": SHARED}]
    with pytest.raises(ToolError) as exc:
        await run("teacher.plagiarism_check", None, user=TEACHER, role="teacher", tool_input={"submissions": subs})
    assert exc.value.status_code == 422


@pytest.mark.parametrize("role", ["student", "parent", "schooladmin", None])
async def test_only_teachers_can_run_plagiarism_checks(role):
    with pytest.raises(ToolError) as exc:
        await run("teacher.plagiarism_check", None, role=role, tool_input=TEACHER_EXAMPLES["teacher.plagiarism_check"])
    assert exc.value.status_code == 403


# --- room allocation ---------------------------------------------------------------------------------------------------


def S(label, students, start="09:00", end="09:45", day="Monday"):
    return {"label": label, "students": students, "day": day, "start": start, "end": end}


ROOMS = [{"name": "Hall", "capacity": 120}, {"name": "R-101", "capacity": 40}, {"name": "Lab-1", "capacity": 30}]


def test_each_session_gets_the_smallest_free_room_that_fits():
    out = eng.allocate_rooms(ROOMS, [S("maths", 32), S("practical", 28), S("big", 35)])
    rooms = {a["label"]: a["room"] for a in out["assignments"]}
    # the biggest session chooses first: 35 -> R-101 (smallest that fits), 32 -> Hall (R-101 is taken), 28 -> Lab-1
    assert rooms == {"big": "R-101", "maths": "Hall", "practical": "Lab-1"}
    assert out["unassigned"] == [] and out["rooms_used"] == 3


def test_a_small_session_does_not_take_the_only_big_room():
    out = eng.allocate_rooms(ROOMS, [S("tiny", 10, "09:00", "10:00"), S("assembly", 100, "09:30", "10:30")])
    assert {a["label"]: a["room"] for a in out["assignments"]} == {"assembly": "Hall", "tiny": "Lab-1"}


def test_back_to_back_sessions_share_a_room_and_overlapping_ones_do_not():
    out = eng.allocate_rooms([{"name": "R", "capacity": 40}],
                             [S("a", 30, "09:00", "09:45"), S("b", 30, "09:45", "10:30"), S("c", 30, "09:30", "10:00")])
    assert {a["label"] for a in out["assignments"]} == {"a", "b"}
    assert out["unassigned"] == [{"label": "c", "reason": "every room that fits is already booked at that time"}]


def test_days_do_not_clash():
    out = eng.allocate_rooms([{"name": "R", "capacity": 40}], [S("a", 30, day="Monday"), S("b", 30, day="Tuesday")])
    assert out["assigned"] == 2


def test_a_session_too_big_for_every_room_says_so():
    out = eng.allocate_rooms(ROOMS, [S("everyone", 500)])
    assert out["assigned"] == 0
    assert out["unassigned"][0]["reason"] == "no room holds 500 students (the largest holds 120)"


def test_allocation_is_deterministic():
    sessions = [S(f"s{i}", 20 + i, "09:00", "09:45") for i in range(6)]
    assert eng.allocate_rooms(ROOMS, sessions) == eng.allocate_rooms(ROOMS, list(reversed(sessions)))


def test_the_free_text_must_be_json_with_rooms_and_sessions():
    ok = build_rooms(json.dumps({"rooms": ROOMS, "sessions": [S("a", 10)]}))
    assert ok["rooms"] == ROOMS
    for bad in ("allocate rooms for the PTM", '{"rooms": []}', "[1, 2]"):
        with pytest.raises(PromptError, match="as JSON"):
            build_rooms(bad)


@pytest.mark.parametrize("tool_id,user,role", [("admin.room_allocation", ADMIN, "schooladmin"),
                                              ("teacher.room_allocation", TEACHER, "teacher")])
async def test_room_tool_works_for_both_portals_without_records_or_a_model(tool_id, user, role):
    llm = FakeLLM()
    result = await run(tool_id, None, user=user, role=role, llm=llm, tool_input=ADMIN_EXAMPLES["admin.room_allocation"])
    assert llm.calls == [] and result["output"]["assigned"] == 4 and result["output"]["unassigned"] == []
    jsonschema.Draft202012Validator(get_tool(tool_id).output_schema).validate(result["output"])


async def test_room_tool_rejects_bad_times_and_duplicate_rooms():
    base = {"rooms": [{"name": "R", "capacity": 40}], "sessions": [S("a", 10, "10:00", "09:00")]}
    with pytest.raises(ToolError, match="must end after it starts") as exc:
        await run("admin.room_allocation", None, tool_input=base)
    assert exc.value.status_code == 422
    with pytest.raises(ToolError, match="own name"):
        await run("admin.room_allocation", None,
                  tool_input={"rooms": [{"name": "R", "capacity": 4}] * 2, "sessions": [S("a", 1)]})
    with pytest.raises(ToolError, match="Invalid input"):
        await run("admin.room_allocation", None, tool_input={**base, "sessions": [S("a", 10, "9:00", "10:00")]})


@pytest.mark.parametrize("tool_id,role", [("admin.room_allocation", "teacher"), ("teacher.room_allocation", "schooladmin")])
async def test_each_portal_only_runs_its_own_room_tool(tool_id, role):
    with pytest.raises(ToolError) as exc:
        await run(tool_id, None, role=role, tool_input=ADMIN_EXAMPLES["admin.room_allocation"])
    assert exc.value.status_code == 403


# --- lesson tracking -----------------------------------------------------------------------------------------------------


async def test_lesson_tracking_counts_on_time_late_and_overdue(repo):
    out = (await run("admin.lesson_tracking", repo))["data"]
    first = out["classes"][0]
    assert (first["class_name"], first["subject"], first["needs_attention"]) == ("Class 8A", "Mathematics", True)
    assert (first["lessons_due"], first["delivered"], first["delivered_late"], first["overdue"],
            first["delivery_rate"]) == (10, 6, 2, 4, 60.0)
    assert out["school"]["lessons_due"] == 23 and out["school"]["delivered"] == 18
    assert out["school"]["delivery_rate"] == 78.3


async def test_a_future_lesson_is_not_counted_and_a_recent_one_is_inside_the_grace_period(repo):
    out = (await run("admin.lesson_tracking", repo))["data"]
    english = next(c for c in out["classes"] if c["subject"] == "English")
    assert english["lessons_due"] == 5 and english["delivered"] == 4 and english["overdue"] == 0
    assert not english["needs_attention"]
    assert sum(c["lessons_due"] for c in out["classes"]) == 23  # topic 11 (planned next week) is not counted


async def test_only_the_staff_who_need_follow_up_are_listed_by_id(repo):
    out = (await run("admin.lesson_tracking", repo))["data"]
    follow = out["staff_needing_follow_up"]
    assert follow["count"] == 1 and follow["listed"][0]["staff_id"] == "teacher-demo" and follow["listed"][0]["overdue"] == 4
    assert out["rules"] == {"grace_days": 3, "low_delivery_rate": 70.0, "overdue_flag": 3}


def test_a_lesson_just_past_the_grace_period_is_overdue_and_one_inside_it_is_not():
    rows = [LessonRecord("t", "c", "C", "Maths", "x", date(2026, 9, 29), None),  # 3 days ago: inside the grace period
            LessonRecord("t", "c", "C", "Maths", "y", date(2026, 9, 28), None)]  # 4 days ago: overdue
    assert aa.lesson_tracking(rows, TODAY)["school"]["overdue"] == 1
    future = [LessonRecord("t", "c", "C", "M", "z", date(2026, 12, 1), None)]
    assert aa.lesson_tracking(future, TODAY) == {"has_data": False}


async def test_lesson_tracking_is_per_school_and_ids_stay_out_of_the_narrative(repo):
    other = (await run("admin.lesson_tracking", repo, school=OTHER_SCHOOL, user=OTHER_ADMIN))["data"]
    assert other["school"]["lessons_due"] == 1
    assert other["staff_needing_follow_up"]["listed"][0]["staff_id"] == "other-staff"
    leaky = {"summary": "teacher-demo is behind", "attention_areas": [], "follow_up": [], "suggestions": []}
    with pytest.raises(ToolError) as exc:
        await run("admin.lesson_tracking", repo, llm=FakeLLM([leaky, leaky]))
    assert exc.value.status_code == 502


# --- teacher participation -----------------------------------------------------------------------------------------------


async def test_a_teacher_sees_participation_for_their_own_classes_only(repo):
    out = (await run("teacher.participation_analysis", repo, user=TEACHER, role="teacher"))["data"]
    assert {c["class_name"] for c in out["classes"]} == {"Class 8A", "Class 8B"}  # 8C is the other teacher's
    assert out["overall_rate"] == round(100 * (11 + 3 + 6 + 7) / (12 + 8 + 12 + 8), 1)  # 27 of 40
    other = (await run("teacher.participation_analysis", repo, user=TEACHER_2, role="teacher"))["data"]
    assert [c["class_name"] for c in other["classes"]] == ["Class 8C"] and other["overall_rate"] == 90.0


async def test_a_teacher_cannot_pick_another_class_by_id(repo):
    with pytest.raises(ToolError) as exc:
        await run("teacher.participation_analysis", repo, user=TEACHER, role="teacher", tool_input={"class_id": CLASS_8C})
    assert exc.value.status_code == 404


async def test_a_teacher_with_no_participation_records_gets_a_404(repo):
    repo.set_school_rows(DEMO_SCHOOL, "participation", [])
    with pytest.raises(ToolError) as exc:
        await run("teacher.participation_analysis", repo, user=TEACHER, role="teacher")
    assert exc.value.status_code == 404 and "No event participation" in exc.value.detail


# --- HTTP --------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def http():
    def build(role="schooladmin", user=ADMIN, records=None):
        app.dependency_overrides[get_current_user] = lambda: CurrentUser(student_id=user, role=role, school_id=DEMO_SCHOOL)
        app.dependency_overrides[get_llm] = lambda: FakeLLM()
        app.dependency_overrides[get_records] = lambda: records

        async def no_db():
            yield None

        app.dependency_overrides[get_db] = no_db
        return TestClient(app)

    yield build
    app.dependency_overrides.clear()


def test_engines_answer_through_the_app_endpoints_even_with_no_records_source(http):
    body = {"prompt": ADMIN_PROMPTS["room_allocation"], "contextType": "room_allocation"}
    rooms = http().post("/v1/admin/assist", json=body)
    assert rooms.status_code == 200 and rooms.json()["tool_id"] == "admin.room_allocation"
    assert rooms.json()["output"]["assigned"] == 4
    teacher = http(role="teacher", user=TEACHER)
    plag = teacher.post("/v1/teacher/assist", json={"prompt": TEACHER_PROMPTS["plagiarism_detection"],
                                                    "contextType": "plagiarism_detection"})
    assert plag.status_code == 200 and plag.json()["output"]["flagged_pairs"] == 1
    room = teacher.post("/v1/teacher/assist", json={"prompt": TEACHER_PROMPTS["room_allocation_optimization"],
                                                    "contextType": "room_allocation_optimization"})
    assert room.status_code == 200 and room.json()["output"]["assigned"] == 4


def test_a_prompt_that_is_not_usable_input_gets_a_helpful_422(http):
    r = http().post("/v1/admin/assist", json={"prompt": "allocate rooms please", "contextType": "room_allocation"})
    assert r.status_code == 422 and "as JSON" in r.json()["detail"]
    t = http(role="teacher", user=TEACHER).post("/v1/teacher/assist",
                                                json={"prompt": "one answer", "contextType": "plagiarism_detection"})
    assert t.status_code == 422 and "separated by a line containing only ---" in t.json()["detail"]


def test_lesson_tracking_needs_records(http):
    r = http().post("/v1/admin/assist", json={"prompt": "x", "contextType": "lesson_tracking"})
    assert r.status_code == 503 and "not connected" in r.json()["detail"]
