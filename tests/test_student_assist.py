"""The endpoint the ERP's Student screens call: contextType routing, free-text handling, reply text.
No database, model or network."""
from datetime import date

import jsonschema
import pytest
from fastapi.testclient import TestClient

from app.api.deps import CurrentUser, get_current_user
from app.api.routes import student_assist as route_module
from app.api.routes.tools import get_llm, get_records
from app.db.base import get_db
from app.main import app
from app.records.fake import DEMO_SCHOOL, STUDENT_STRUGGLING, demo_records
from app.services import tool_runner
from app.tools.registry import get_tool, list_tools
from app.tools.render import render_markdown
from app.tools.student_assist import ALIASES, CONTEXT_ROUTES, PromptError, route_for
from tests.conftest import FakeLLM

# Copied from backend-school/backend/src/modules/student/student.ai.handlers.js
# (STUDENT_AI_CONTEXT_TYPES) as of 2026-10-01. If the ERP adds a type, add it here and to the table.
ERP_CONTEXT_TYPES = [
    "general", "lesson_generator", "quiz", "question_generator", "answer_explanation",
    "learning_resource_recommendations", "book_recommendations", "content_summarizer", "career_guide",
    "improvement_plans", "weak_subject_analysis", "student_progress_prediction", "study_planner",
    "schedule_reminders", "productivity_suggestions", "doubt_solver", "exam_preparation",
    "revision_assistant",
]


# --- the mapping ---------------------------------------------------------------------------


def test_every_erp_context_type_is_routed():
    for ctx in ERP_CONTEXT_TYPES:
        key, route = route_for(ctx)
        assert key == ctx and route is CONTEXT_ROUTES[ctx]


def test_unknown_missing_and_alias_context_types():
    assert route_for(None)[0] == "general"
    assert route_for("")[0] == "general"
    assert route_for("something_new")[0] == "general"
    assert route_for("  QUIZ ")[0] == "quiz"
    assert route_for("quiz_generator")[0] == "quiz" and ALIASES["quiz_generator"] == "quiz"


def test_every_target_exists_and_every_student_tool_is_reachable():
    reachable = set()
    for key, route in CONTEXT_ROUTES.items():
        if route.kind == "tool":
            assert get_tool(route.target) is not None, key
            reachable.add(route.target)
        else:
            assert route.target in {"doubt", "teaching_assistant", "exam_prep"}
    assert reachable == {t.id for t in list_tools(portal="student")}


@pytest.mark.parametrize("ctx", [c for c, r in CONTEXT_ROUTES.items() if r.kind == "tool"])
def test_free_text_always_becomes_valid_tool_input(ctx):
    route = CONTEXT_ROUTES[ctx]
    spec = get_tool(route.target)
    for prompt in ("Explain photosynthesis simply for Grade 8 with 3 practice questions.",
                   "ગુજરાતી પ્રશ્ન " * 5, "x" * 12000):
        tool_input = route_module._fit(route.build(prompt), spec.input_schema)
        jsonschema.Draft202012Validator(spec.input_schema).validate(tool_input)


def test_the_summarizer_needs_enough_text():
    with pytest.raises(PromptError, match="at least 20"):
        CONTEXT_ROUTES["content_summarizer"].build("too short")


def test_records_and_class_flags():
    assert {k for k, r in CONTEXT_ROUTES.items() if r.needs_records} == {
        "weak_subject_analysis", "improvement_plans", "student_progress_prediction", "schedule_reminders"}
    assert CONTEXT_ROUTES["doubt_solver"].needs_class and not CONTEXT_ROUTES["general"].needs_class


# --- rendering ------------------------------------------------------------------------------


def test_quiz_is_rendered_with_lettered_options_and_the_answer():
    text = render_markdown("student.quiz_generator", {"questions": [
        {"question": "Which is a metal?", "options": ["Iron", "Oxygen", "Neon", "Carbon"],
         "answer_index": 0, "explanation": "Iron conducts heat."}]})
    assert "**Q1. Which is a metal?**" in text and "a) Iron" in text and "d) Carbon" in text
    assert "*Answer: a) Iron*" in text and "Iron conducts heat." in text


def test_quiz_with_a_bad_answer_index_does_not_crash():
    text = render_markdown("student.quiz_generator", {"questions": [
        {"question": "Q", "options": ["x", "y"], "answer_index": 9, "explanation": ""}]})
    assert "Answer" not in text and "a) x" in text


def test_question_marks_singular_and_plural():
    text = render_markdown("student.question_generator", {"questions": [
        {"question": "Define metal", "marks": 1, "hint": "think conductivity"},
        {"question": "Explain rusting", "marks": 4, "hint": ""}]})
    assert "1. Define metal (1 mark)" in text and "2. Explain rusting (4 marks)" in text
    assert "*Hint: think conductivity*" in text


def test_reminders_text_and_empty():
    data = {"lead_minutes": 15, "reminders": [{"subject": "Maths", "start": "2026-10-02T09:00+05:30",
            "end": "2026-10-02T09:45+05:30", "remind_at": "2026-10-02T08:45+05:30", "room": "R-1", "teacher": ""}]}
    text = render_markdown("student.schedule_reminders", data)
    assert "15 minutes before" in text and "2026-10-02 09:00 Maths, R-1 (remind at 08:45)" in text
    assert render_markdown("student.schedule_reminders", {"reminders": []}) == "No upcoming classes in this period."


def test_study_plan_text_includes_assumptions():
    text = render_markdown("student.study_planner", {
        "plan": [{"day": 1, "sessions": [{"subject": "Maths", "topic": "Algebra", "minutes": 45}]}],
        "assumptions": ["Assumed 2 hours a day"], "tips": ["Sleep well"]})
    assert "**Day 1**" in text and "- Maths: Algebra (45 min)" in text
    assert "**Assumptions:**" in text and "Assumed 2 hours a day" in text and "Sleep well" in text


def test_helper_reply_is_just_the_answer():
    assert render_markdown("student.helper", {"answer": "  Take breaks.  "}) == "Take breaks."


def test_generic_rendering_follows_schema_order_and_skips_empty_values():
    schema = {"properties": {"summary": {}, "steps": {}, "tip": {}}}
    out = {"tip": "Practice", "steps": ["a", "b"], "summary": "Short", "extra": ""}
    text = render_markdown("student.lesson_generator", out, schema)
    assert text.index("Short") < text.index("- a") < text.index("Practice") and "Extra" not in text
    assert render_markdown("student.lesson_generator", {"summary": "", "steps": []}) == ""


def test_generic_rendering_of_nested_objects():
    text = render_markdown("student.lesson_generator", {"sections": [{"heading": "H", "body": "B"}]})
    assert "**Sections:**" in text and "**Heading:** H" in text and "**Body:** B" in text


# --- HTTP -----------------------------------------------------------------------------------


NOW_DAY = date(2026, 10, 2)


class RecordingLLM(FakeLLM):
    pass


@pytest.fixture
def http(monkeypatch):
    state = {"llm": RecordingLLM(), "chat_calls": [], "retrieval": []}

    async def fake_retrieve(db, query, school_id, standard_id, subject_id, medium, *a, **k):
        state["retrieval"].append((query, standard_id, medium))
        return [{"chunk_id": "c1", "document_title": "Science — Metals", "content": "Metals conduct heat.", "distance": 0.1}]

    async def fake_ask(**kwargs):
        state["chat_calls"].append(kwargs)
        return {"session_id": "sess-1", "answer": "Because metals conduct heat.", "grounded": True,
                "language": kwargs["language"] or "en", "mode": kwargs["mode"],
                "citations": [{"chunk_id": "c1", "content": "x", "document_title": "T"}]}

    monkeypatch.setattr(tool_runner, "retrieve_chunks", fake_retrieve)
    monkeypatch.setattr(route_module, "ask_question", fake_ask)

    def build(role="student", school=DEMO_SCHOOL, user=STUDENT_STRUGGLING, records="fake", llm=None):
        state["llm"] = llm or RecordingLLM()
        app.dependency_overrides[get_current_user] = lambda: CurrentUser(student_id=user, role=role, school_id=school)
        app.dependency_overrides[get_llm] = lambda: state["llm"]
        repo = demo_records(NOW_DAY) if records == "fake" else None
        app.dependency_overrides[get_records] = lambda: repo

        async def no_db():
            yield None

        app.dependency_overrides[get_db] = no_db
        return TestClient(app)

    yield build, state
    app.dependency_overrides.clear()


def _post(client, body):
    return client.post("/v1/student/assist", json=body)


def test_requires_auth():
    assert TestClient(app).post("/v1/student/assist", json={"prompt": "hi"}).status_code in (401, 403)


def test_general_returns_the_reply_text_in_the_erp_shape(http):
    build, state = http
    r = _post(build(), {"prompt": "How do I focus?", "contextType": "general"})
    assert r.status_code == 200
    body = r.json()
    assert body["reply"] == body["answer"] == "text"  # FakeLLM's sample for the helper's answer field
    assert body["provider"] == "ai_service" and body["contextType"] == "general"
    assert body["tool_id"] == "student.helper" and body["grounded"] is False and body["citations"] == []


def test_missing_context_type_and_unknown_one_fall_back_to_general(http):
    build, _ = http
    client = build()
    assert _post(client, {"prompt": "hi"}).json()["contextType"] == "general"
    assert _post(client, {"prompt": "hi", "contextType": "brand_new"}).json()["contextType"] == "general"


def test_question_is_accepted_instead_of_prompt(http):
    build, _ = http
    assert _post(build(), {"question": "What is a metal?"}).status_code == 200


@pytest.mark.parametrize("body", [{}, {"prompt": ""}, {"prompt": "   "}, {"contextType": "quiz"}])
def test_text_is_required(http, body):
    build, _ = http
    assert _post(build(), body).status_code == 422


def test_quiz_with_class_scope_is_grounded_and_rendered(http):
    build, state = http
    r = _post(build(), {"prompt": "Quiz me on metals", "contextType": "quiz",
                        "standard_id": "std-10-gseb", "medium": "english"})
    body = r.json()
    assert r.status_code == 200 and body["grounded"] is True and body["tool_id"] == "student.quiz_generator"
    assert body["citations"] == [{"chunk_id": "c1", "document_title": "Science — Metals"}]
    assert "**Q1. text**" in body["reply"] and "a) text" in body["reply"]
    assert state["retrieval"] == [("Quiz me on metals", "std-10-gseb", "english")]
    assert body["output"]["questions"]


def test_camel_case_scope_fields_are_accepted(http):
    build, state = http
    _post(build(), {"prompt": "metals", "contextType": "lesson_generator", "standardId": "std-9-gseb", "medium": "english"})
    assert state["retrieval"][0][1] == "std-9-gseb"


def test_without_a_class_the_answer_is_general_not_an_error(http):
    build, state = http
    r = _post(build(), {"prompt": "Quiz me on metals", "contextType": "quiz"})
    assert r.status_code == 200 and r.json()["grounded"] is False and state["retrieval"] == []


def test_language_defaults_to_the_mediums_language(http):
    build, state = http
    r = _post(build(), {"prompt": "hi", "contextType": "general", "medium": "gujarati"})
    assert r.json()["language"] == "gu"
    assert "Gujarati" in state["llm"].calls[0]["system"]
    r = _post(build(), {"prompt": "hi", "contextType": "general", "medium": "gujarati", "language": "en"})
    assert r.json()["language"] == "en"


@pytest.mark.parametrize("ctx,mode", [("doubt_solver", "doubt"), ("exam_preparation", "exam_prep"),
                                      ("teaching_assistant", "teaching_assistant")])
def test_curriculum_chat_contexts_use_the_tutor(http, ctx, mode):
    build, state = http
    r = _post(build(), {"prompt": "Why do metals conduct heat?", "contextType": ctx, "standard_id": "std-10-gseb",
                        "subject_id": "science", "medium": "english", "session_id": "11111111-1111-1111-1111-111111111111"})
    body = r.json()
    assert r.status_code == 200 and body["reply"] == "Because metals conduct heat." and body["session_id"] == "sess-1"
    assert body["mode"] == mode and body["grounded"] is True and body["citations"][0]["chunk_id"] == "c1"
    call = state["chat_calls"][0]
    assert call["mode"] == mode and call["school_id"] == DEMO_SCHOOL and call["student_id"] == STUDENT_STRUGGLING
    assert call["standard_id"] == "std-10-gseb" and str(call["session_id"]).startswith("11111111")


def test_curriculum_chat_without_a_class_falls_back_to_the_helper(http):
    build, state = http
    r = _post(build(), {"prompt": "Why do metals conduct heat?", "contextType": "doubt_solver"})
    assert r.status_code == 200 and r.json()["tool_id"] == "student.helper" and state["chat_calls"] == []


def test_short_text_to_summarize_gets_a_friendly_422(http):
    build, _ = http
    r = _post(build(), {"prompt": "hi", "contextType": "content_summarizer"})
    assert r.status_code == 422 and "at least 20" in r.json()["detail"]


def test_very_long_free_text_is_trimmed_not_rejected(http):
    build, state = http
    r = _post(build(), {"prompt": "x" * 12000, "contextType": "productivity_suggestions"})
    assert r.status_code == 200
    assert len(state["llm"].calls[0]["messages"][0]["content"]) < 2500


def test_records_context_types_return_503_when_records_are_not_connected(http):
    build, _ = http
    client = build(records=None)
    for ctx in ("weak_subject_analysis", "improvement_plans", "student_progress_prediction", "schedule_reminders"):
        r = _post(client, {"prompt": "my marks", "contextType": ctx})
        assert r.status_code == 503 and "not connected" in r.json()["detail"], ctx


def test_records_context_types_work_with_records(http):
    build, _ = http
    client = build()
    r = _post(client, {"prompt": "how am I doing", "contextType": "weak_subject_analysis"})
    body = r.json()
    assert r.status_code == 200 and body["data"]["weak_subjects"][0]["subject"] == "Mathematics"
    assert "Weak subjects" in body["reply"] or "Summary" in body["reply"]
    r = _post(client, {"prompt": "x", "contextType": "student_progress_prediction"})
    assert r.json()["data"]["band"] == "medium"


def test_reminders_reply_is_plain_text_and_makes_no_model_call(http):
    build, state = http
    r = _post(build(), {"prompt": "tomorrow", "contextType": "schedule_reminders"})
    assert r.status_code == 200 and state["llm"].calls == []
    assert "before each class" in r.json()["reply"] or "No upcoming classes" in r.json()["reply"]


def test_a_student_without_records_gets_404(http):
    build, _ = http
    r = _post(build(user="nobody"), {"prompt": "x", "contextType": "weak_subject_analysis"})
    assert r.status_code == 404


def test_only_students_may_call_it(http):
    build, _ = http
    for role in ("parent", "teacher", "admin", None):
        assert _post(build(role=role), {"prompt": "hi"}).status_code == 403


def test_erp_style_upper_case_role_is_accepted(http):
    build, _ = http
    assert _post(build(role="STUDENT"), {"prompt": "hi"}).status_code == 200


def test_missing_school_is_a_400(http):
    build, _ = http
    assert _post(build(school=None), {"prompt": "hi"}).status_code == 400


def test_the_client_cannot_choose_the_student_or_school(http):
    build, state = http
    _post(build(), {"prompt": "why", "contextType": "doubt_solver", "standard_id": "s", "medium": "english",
                    "student_id": "someone-else", "school_id": "other-school"})
    assert state["chat_calls"][0]["student_id"] == STUDENT_STRUGGLING
    assert state["chat_calls"][0]["school_id"] == DEMO_SCHOOL


def test_context_types_listing(http):
    build, _ = http
    r = build().get("/v1/student/context-types")
    assert r.status_code == 200
    rows = {row["contextType"]: row for row in r.json()}
    assert set(ERP_CONTEXT_TYPES) <= set(rows) and "teaching_assistant" in rows
    assert rows["doubt_solver"]["kind"] == "chat" and rows["weak_subject_analysis"]["needs_records"] is True
    assert build(role="parent").get("/v1/student/context-types").status_code == 403
