"""Teacher portal: the tools, their output safety nets, the context-type routing and the endpoint the
ERP's Teacher AI screens call. No database, model or network."""
import jsonschema
import pytest
from fastapi.testclient import TestClient

from app.api.deps import CurrentUser, get_current_user
from app.api.routes.tools import get_llm
from app.db.base import get_db
from app.main import app
from app.providers.llm.base import StructuredOutputError
from app.services import tool_runner
from app.services.tool_runner import ToolError, run_tool
from app.tools.assist_routes import PromptError
from app.tools.examples import TEACHER_EXAMPLES, TEACHER_PROMPTS
from app.tools.registry import get_tool, list_tools
from app.tools.render import render_markdown
from app.tools.teacher_assist import ALIASES, CONTEXT_ROUTES, route_for
from tests.conftest import FakeLLM, sample_from_schema

# Copied from backend-school/backend/src/modules/staff/staff.handlers.js (postStaffAiAssist's
# systemByContext keys) as of 2026-10-01. If the ERP adds one, add it here and to the table.
ERP_CONTEXT_TYPES = [
    "lesson", "lesson_plan_generator", "lesson_generator", "quiz", "quiz_generator", "question_generator",
    "answer_explanation", "homework", "communication", "communication_suggestions", "message_generator",
    "general", "task_prioritization", "schedule_reminders", "performance_insights", "workload_analysis",
    "class_performance", "teaching_suggestions", "syllabus_completion_alerts", "homework_checker",
    "plagiarism_detection", "assignment_improvement", "question_paper_generator", "exam_difficulty_analyzer",
    "marks_analysis", "weak_student_detection", "auto_grading", "student_progress_prediction",
    "personalized_improvement_plans", "improvement_plans", "message_summarization", "meeting_notes",
    "meeting_summarization", "content_summarizer", "learning_resource_recommendations",
    "event_planning_suggestions", "participation_analysis", "book_recommendation", "demand_prediction",
    "room_allocation_optimization", "teaching_performance_analysis", "academic_insights",
    "teaching_assistant_chatbot", "career_guide",
]

TEACHER_TOOLS = list_tools(portal="teacher")
# Tools that work from typed text. The records tools (tests/test_teacher_records.py) need a data source.
TEXT_TOOLS = [t for t in TEACHER_TOOLS if t.compute is None]
ENGINE_CONTEXTS = ["plagiarism_detection", "room_allocation_optimization"]
COMMON = dict(db=None, school_id="school-a", user_id="teacher-1", role="teacher")


@pytest.fixture(autouse=True)
def no_retrieval(monkeypatch):
    async def boom(*a, **k):
        raise AssertionError("unexpected retrieval call")

    monkeypatch.setattr(tool_runner, "retrieve_chunks", boom)


def _retrieval(monkeypatch, chunks=()):
    calls = []

    async def fake(db, query, school_id, standard_id, subject_id, medium, *a, **k):
        calls.append({"query": query, **k})
        return list(chunks)

    monkeypatch.setattr(tool_runner, "retrieve_chunks", fake)
    return calls


# --- the tools -------------------------------------------------------------------------------------


def test_the_expected_teacher_tools_exist():
    assert {t.id for t in TEACHER_TOOLS} == {
        "teacher.lesson_plan", "teacher.lesson_generator", "teacher.teaching_suggestions",
        "teacher.quiz_generator", "teacher.question_generator", "teacher.answer_explanation",
        "teacher.question_paper_generator", "teacher.exam_difficulty_analyzer", "teacher.homework_checker",
        "teacher.assignment_improvement", "teacher.auto_grading", "teacher.message_generator",
        "teacher.communication_suggestions", "teacher.meeting_summarization", "teacher.content_summarizer",
        "teacher.event_planning", "teacher.resource_recommendations", "teacher.book_recommendations",
        "teacher.career_guide", "teacher.helper",
        # records tools (T2)
        "teacher.class_performance", "teacher.marks_analysis", "teacher.weak_student_detection",
        "teacher.student_progress_prediction", "teacher.improvement_plan",
        "teacher.syllabus_completion_alerts", "teacher.workload_analysis",
        "teacher.task_prioritization", "teacher.schedule_reminders", "teacher.participation_analysis",
        # engines (T3)
        "teacher.plagiarism_check", "teacher.room_allocation",
    }


ALLOWED = {"type", "properties", "required", "items", "enum", "additionalProperties"}


def _strict(schema, path="$"):
    assert not set(schema) - ALLOWED, f"{path}: {set(schema) - ALLOWED}"
    if schema["type"] == "object":
        assert schema["additionalProperties"] is False and schema["required"] == list(schema["properties"]), path
        for k, v in schema["properties"].items():
            _strict(v, f"{path}.{k}")
    if schema["type"] == "array":
        _strict(schema["items"], f"{path}[]")


@pytest.mark.parametrize("spec", TEACHER_TOOLS, ids=lambda s: s.id)
def test_teacher_tool_definitions(spec):
    jsonschema.Draft202012Validator.check_schema(spec.input_schema)
    _strict(spec.output_schema)
    assert spec.roles == frozenset({"teacher"}) and (spec.system_prompt.strip() or not spec.uses_llm)
    if spec.compute is None:
        assert spec.input_schema["required"] == ["request"]
    assert spec.id in TEACHER_EXAMPLES
    jsonschema.Draft202012Validator(spec.input_schema).validate(TEACHER_EXAMPLES[spec.id])
    if spec.grounded:
        assert spec.query_fields == ("request",) or spec.queries_from_data


def test_which_tools_search_which_documents():
    assert get_tool("teacher.lesson_plan").doc_types == ("textbook", "lesson_plan", "lesson_plan_resource")
    assert get_tool("teacher.question_paper_generator").doc_types == (
        "textbook", "previous_board_exam_papers", "marking_scheme_rubric")
    grounded = {t.id for t in TEACHER_TOOLS if t.grounded}
    assert grounded == {"teacher.lesson_plan", "teacher.lesson_generator", "teacher.quiz_generator",
                        "teacher.question_generator", "teacher.answer_explanation",
                        "teacher.question_paper_generator", "teacher.resource_recommendations",
                        "teacher.improvement_plan"}


def _valid_output(spec):
    out = sample_from_schema(spec.output_schema)
    if spec.id == "teacher.quiz_generator":
        out["questions"][0]["options"] = ["a", "b", "c"]
    return out


@pytest.mark.parametrize("spec", TEXT_TOOLS, ids=lambda s: s.id)
async def test_every_teacher_tool_runs(spec, monkeypatch, chunks):
    _retrieval(monkeypatch, chunks)
    out = _valid_output(spec)
    llm = FakeLLM([out])
    result = await run_tool(spec=spec, llm=llm, tool_input=TEACHER_EXAMPLES[spec.id],
                            standard_id="std-10-gseb", medium="english", **COMMON)
    assert result["tool_id"] == spec.id and result["grounded"] is spec.grounded
    jsonschema.Draft202012Validator(spec.output_schema).validate(result["output"])


async def test_only_teachers_can_run_teacher_tools():
    for role in ("student", "parent", "admin", "hr", None):
        with pytest.raises(ToolError) as exc:
            await run_tool(spec=get_tool("teacher.helper"), llm=FakeLLM(), tool_input={"request": "hi"},
                           **{**COMMON, "role": role})
        assert exc.value.status_code == 403
    await run_tool(spec=get_tool("teacher.helper"), llm=FakeLLM(), tool_input={"request": "hi"},
                   **{**COMMON, "role": "TEACHER"})


async def test_a_teacher_cannot_run_student_tools():
    with pytest.raises(ToolError) as exc:
        await run_tool(spec=get_tool("student.helper"), llm=FakeLLM(), tool_input={"message": "hi"}, **COMMON)
    assert exc.value.status_code == 403


async def test_lesson_plan_searches_textbooks_lesson_plans_and_a_capped_query(monkeypatch, chunks):
    calls = _retrieval(monkeypatch, chunks)
    await run_tool(spec=get_tool("teacher.lesson_plan"), llm=FakeLLM(), tool_input={"request": "x" * 8000},
                   standard_id="std-10-gseb", medium="english", **COMMON)
    assert calls[0]["doc_types"] == ("textbook", "lesson_plan", "lesson_plan_resource")
    assert len(calls[0]["query"]) == tool_runner.MAX_QUERY_CHARS


async def test_grounded_teacher_tool_needs_a_class_when_called_directly():
    with pytest.raises(ToolError) as exc:
        await run_tool(spec=get_tool("teacher.lesson_plan"), llm=FakeLLM(), tool_input={"request": "plan"}, **COMMON)
    assert exc.value.status_code == 422


async def test_lenient_scope_gives_an_ungrounded_answer():
    result = await run_tool(spec=get_tool("teacher.lesson_plan"), llm=FakeLLM(), tool_input={"request": "plan"},
                            strict_scope=False, **COMMON)
    assert result["grounded"] is False


async def test_the_prompt_tells_the_model_to_state_assumptions():
    llm = FakeLLM()
    await run_tool(spec=get_tool("teacher.question_paper_generator"), llm=llm, tool_input={"request": "paper"},
                   strict_scope=False, **COMMON)
    assert "list each assumption in `assumptions`" in llm.calls[0]["system"]
    assert "Do not invent syllabus topics" in llm.calls[0]["system"]


# --- output safety nets ---------------------------------------------------------------------------------


def _quiz(options, marks=(1, 2), total=99):
    qs = [{"type": "mcq", "question": f"q{i}", "options": options, "answer": "a", "marks": m,
           "difficulty": "easy", "bloom": "remember"} for i, m in enumerate(marks)]
    return {"title": "T", "questions": qs, "total_marks": total, "rubric_notes": [], "assumptions": []}


async def test_quiz_total_is_recomputed_from_the_questions():
    result = await run_tool(spec=get_tool("teacher.quiz_generator"), llm=FakeLLM([_quiz(["a", "b"], (1, 2, 4))]),
                            tool_input={"request": "quiz"}, strict_scope=False, **COMMON)
    assert result["output"]["total_marks"] == 7  # the model said 99


async def test_an_mcq_without_options_is_retried():
    llm = FakeLLM([_quiz(["only one"]), _quiz(["a", "b", "c"])])
    result = await run_tool(spec=get_tool("teacher.quiz_generator"), llm=llm, tool_input={"request": "quiz"},
                            strict_scope=False, **COMMON)
    assert len(llm.calls) == 2 and len(result["output"]["questions"][0]["options"]) == 3


async def test_a_quiz_that_stays_broken_fails_instead_of_reaching_teachers():
    llm = FakeLLM([_quiz([]), _quiz(["x"])])
    with pytest.raises(ToolError) as exc:
        await run_tool(spec=get_tool("teacher.quiz_generator"), llm=llm, tool_input={"request": "quiz"},
                       strict_scope=False, **COMMON)
    assert exc.value.status_code == 502


def _paper(section_marks, q_marks, total):
    return {
        "title": "P", "total_marks": total, "duration_minutes": 45, "instructions": [],
        "sections": [{"name": "A", "instructions": "", "marks": section_marks,
                      "questions": [{"number": i + 1, "question": "q", "marks": m, "bloom": "apply"}
                                    for i, m in enumerate(q_marks)]}],
        "answer_key": [], "blueprint_notes": [], "assumptions": [],
    }


async def test_paper_totals_are_recomputed_and_the_correction_is_noted():
    result = await run_tool(spec=get_tool("teacher.question_paper_generator"),
                            llm=FakeLLM([_paper(99, (5, 5, 10), 50)]), tool_input={"request": "paper"},
                            strict_scope=False, **COMMON)
    out = result["output"]
    assert out["sections"][0]["marks"] == 20 and out["total_marks"] == 20
    assert any("recalculated" in n and "20" in n and "50" in n for n in out["blueprint_notes"])


async def test_a_consistent_paper_gets_no_correction_note():
    result = await run_tool(spec=get_tool("teacher.question_paper_generator"),
                            llm=FakeLLM([_paper(10, (5, 5), 10)]), tool_input={"request": "paper"},
                            strict_scope=False, **COMMON)
    assert result["output"]["blueprint_notes"] == []


def _grading(criteria, review=False, total=(0, 0)):
    return {"criteria": [{"criterion": c, "max_marks": mx, "awarded_marks": aw, "rationale": "r"}
                         for c, mx, aw in criteria],
            "total_awarded": total[0], "total_max": total[1], "partial_credit_notes": [],
            "feedback_for_student": "ok", "confidence": "medium", "needs_teacher_review": review, "notes": []}


async def test_grading_is_clamped_summed_and_always_needs_review():
    out = (await run_tool(spec=get_tool("teacher.auto_grading"),
                          llm=FakeLLM([_grading([("definition", 2, 5), ("example", 1, 1)], review=False, total=(50, 50))]),
                          tool_input={"request": "rubric and answer " * 3}, **COMMON))["output"]
    assert [c["awarded_marks"] for c in out["criteria"]] == [2, 1]  # 5 clamped to the maximum of 2
    assert (out["total_awarded"], out["total_max"]) == (3, 3)
    assert out["needs_teacher_review"] is True  # even though the model said false
    assert any("reduced to the maximum" in n for n in out["notes"])


async def test_negative_marks_are_rejected_and_retried():
    llm = FakeLLM([_grading([("x", 2, -1)]), _grading([("x", 2, 1)])])
    out = (await run_tool(spec=get_tool("teacher.auto_grading"), llm=llm,
                          tool_input={"request": "rubric and answer " * 3}, **COMMON))["output"]
    assert len(llm.calls) == 2 and out["total_awarded"] == 1


async def test_grading_without_a_rubric_returns_no_marks_but_still_asks_for_review():
    out = (await run_tool(spec=get_tool("teacher.auto_grading"),
                          llm=FakeLLM([{**_grading([]), "notes": ["No rubric was supplied"]}]),
                          tool_input={"request": "just the student's answer " * 2}, **COMMON))["output"]
    assert out["criteria"] == [] and out["total_max"] == 0 and out["needs_teacher_review"] is True


async def test_a_model_that_returns_garbage_fails_cleanly():
    llm = FakeLLM([StructuredOutputError("bad"), {"nope": 1}])
    with pytest.raises(ToolError) as exc:
        await run_tool(spec=get_tool("teacher.helper"), llm=llm, tool_input={"request": "hi"}, **COMMON)
    assert exc.value.status_code == 502


# --- routing ----------------------------------------------------------------------------------------------


def test_every_erp_context_type_is_routed():
    assert set(CONTEXT_ROUTES) == set(ERP_CONTEXT_TYPES)
    assert set(TEACHER_PROMPTS) == set(CONTEXT_ROUTES)


def test_unknown_and_missing_context_types_fall_back_to_general():
    for ctx in (None, "", "something_new"):
        assert route_for(ctx)[0] == "general"
    assert route_for(" QUIZ ")[0] == "quiz"
    assert route_for("book_recommendations")[0] == "book_recommendation" and ALIASES


def test_every_built_route_points_at_a_real_teacher_tool_and_every_tool_is_reachable():
    reachable = set()
    for key, route in CONTEXT_ROUTES.items():
        if route.kind == "tool":
            assert get_tool(route.target) is not None and route.target.startswith("teacher."), key
            reachable.add(route.target)
        else:
            assert route.kind == "pending" and route.build is None, key
    assert reachable == {t.id for t in TEACHER_TOOLS}


def test_the_pending_set_is_what_has_no_data_source_or_engine_yet():
    pending = {k for k, r in CONTEXT_ROUTES.items() if r.kind == "pending"}
    assert pending == {"teaching_performance_analysis", "demand_prediction"}
    assert not pending & {"quiz", "lesson", "auto_grading", "general", "marks_analysis", "class_performance"}


def test_records_context_types_are_routed_to_records_tools():
    records_routes = {k: r.target for k, r in CONTEXT_ROUTES.items() if r.needs_records and r.kind == "tool"}
    assert records_routes == {
        "class_performance": "teacher.class_performance", "performance_insights": "teacher.class_performance",
        "academic_insights": "teacher.class_performance", "marks_analysis": "teacher.marks_analysis",
        "weak_student_detection": "teacher.weak_student_detection",
        "student_progress_prediction": "teacher.student_progress_prediction",
        "personalized_improvement_plans": "teacher.improvement_plan", "improvement_plans": "teacher.improvement_plan",
        "syllabus_completion_alerts": "teacher.syllabus_completion_alerts",
        "workload_analysis": "teacher.workload_analysis", "task_prioritization": "teacher.task_prioritization",
        "schedule_reminders": "teacher.schedule_reminders", "participation_analysis": "teacher.participation_analysis"}


@pytest.mark.parametrize("ctx,what", [("exam_difficulty_analyzer", "question paper"), ("homework_checker", "assignment"),
                                      ("auto_grading", "rubric"), ("meeting_summarization", "meeting notes"),
                                      ("content_summarizer", "text to summarize"), ("assignment_improvement", "assignment")])
def test_pasted_material_must_be_long_enough(ctx, what):
    with pytest.raises(PromptError, match=what):
        CONTEXT_ROUTES[ctx].build("too short")


@pytest.mark.parametrize("ctx", [c for c, r in CONTEXT_ROUTES.items() if r.kind == "tool"])
def test_a_sample_prompt_becomes_valid_input(ctx):
    route = CONTEXT_ROUTES[ctx]
    spec = get_tool(route.target)
    from app.api.assist_models import fit

    long_text = () if ctx in ENGINE_CONTEXTS else ("x" * 12000,)  # engines need structured text, not filler
    for prompt in (TEACHER_PROMPTS[ctx], *long_text):
        jsonschema.Draft202012Validator(spec.input_schema).validate(fit(route.build(prompt), spec.input_schema))


# --- rendering ---------------------------------------------------------------------------------------------


def test_quiz_text_has_lettered_options_marks_and_total():
    text = render_markdown("teacher.quiz_generator", {**_quiz(["Iron", "Neon"], (2,)), "total_marks": 2,
                                                      "rubric_notes": ["Half marks for working"]})
    assert "**Q1.** q0 *(2 marks, easy, remember)*" in text and "a) Iron" in text and "b) Neon" in text
    assert "*Answer: a*" in text and "**Total marks:** 2" in text and "Half marks for working" in text


def test_paper_text():
    text = render_markdown("teacher.question_paper_generator", {
        **_paper(10, (5, 5), 10), "instructions": ["Attempt all"], "answer_key": [{"number": 1, "answer": "Iron"}]})
    assert "Total marks: 10   Duration: 45 minutes" in text and "- Attempt all" in text
    assert "**A** (10 marks)" in text and "1. q [5 marks, apply]" in text and "1. Iron" in text


def test_grading_text_flags_review_and_shows_totals():
    text = render_markdown("teacher.auto_grading", {**_grading([("def", 2, 1)], total=(1, 2)), "notes": ["check handwriting"]})
    assert "for the teacher to review" in text and "def: 1/2" in text and "**Total: 1/2**" in text
    assert "check handwriting" in text


def test_message_options_text():
    text = render_markdown("teacher.message_generator", {"options": [
        {"channel": "sms", "subject": "", "body": "Exam on Friday."},
        {"channel": "email", "subject": "Unit test", "body": "Dear parents..."}], "tone_notes": ["Keep it brief"]})
    assert "**SMS**\nExam on Friday." in text and "**Email** — Subject: Unit test\nDear parents..." in text
    assert "Keep it brief" in text


def test_lesson_plan_text():
    text = render_markdown("teacher.lesson_plan", {
        "title": "Reactions", "duration_minutes": 40, "objectives": ["Balance equations"], "materials": ["Chalk"],
        "hook": "Burn a candle", "activities": [{"name": "Demo", "minutes": 10, "description": "Show rusting"}],
        "differentiation": {"support": ["Pair work"], "extension": ["Predict products"]},
        "assessment": ["Exit ticket"], "homework": "Balance five equations", "assumptions": ["Grade 10"]})
    assert "**Reactions** (40 minutes)" in text and "- Demo (10 min): Show rusting" in text
    assert "**Support:**" in text and "**Homework:** Balance five equations" in text and "- Grade 10" in text


# --- HTTP ----------------------------------------------------------------------------------------------------


@pytest.fixture
def http(monkeypatch):
    state = {"llm": FakeLLM(), "retrieval": []}

    async def fake_retrieve(db, query, school_id, standard_id, subject_id, medium, *a, **k):
        state["retrieval"].append((query, standard_id, medium, k.get("doc_types")))
        return [{"chunk_id": "c1", "document_title": "Science — Metals", "content": "Metals conduct heat.", "distance": 0.1}]

    monkeypatch.setattr(tool_runner, "retrieve_chunks", fake_retrieve)

    def build(role="teacher", school="school-a", llm=None):
        state["llm"] = llm or FakeLLM()
        app.dependency_overrides[get_current_user] = lambda: CurrentUser(student_id="teacher-1", role=role, school_id=school)
        app.dependency_overrides[get_llm] = lambda: state["llm"]

        async def no_db():
            yield None

        app.dependency_overrides[get_db] = no_db
        return TestClient(app)

    yield build, state
    app.dependency_overrides.clear()


def _post(client, body):
    return client.post("/v1/teacher/assist", json=body)


def test_requires_auth():
    assert TestClient(app).post("/v1/teacher/assist", json={"prompt": "hi"}).status_code in (401, 403)


def test_general_returns_the_reply_in_the_erp_shape(http):
    build, _ = http
    r = _post(build(), {"prompt": "How do I handle a talkative student?", "contextType": "general"})
    body = r.json()
    assert r.status_code == 200 and body["reply"] == body["answer"] == "text"
    assert body["provider"] == "ai_service" and body["tool_id"] == "teacher.helper"
    assert body["grounded"] is False and body["needs_teacher_review"] is False


def test_quiz_with_a_class_is_grounded_and_rendered(http):
    build, state = http
    llm = FakeLLM([_quiz(["Iron", "Neon"], (1, 2))])
    r = _post(build(llm=llm), {"prompt": "5 question quiz on metals", "contextType": "quiz",
                               "standard_id": "std-10-gseb", "medium": "english", "subject_id": "science"})
    body = r.json()
    assert r.status_code == 200 and body["grounded"] is True and body["output"]["total_marks"] == 3
    assert "**Q1.**" in body["reply"] and body["citations"] == [{"chunk_id": "c1", "document_title": "Science — Metals"}]
    assert state["retrieval"][0][3] == ("textbook",)


def test_lesson_plan_also_searches_published_lesson_plans(http):
    build, state = http
    _post(build(), {"prompt": "Grade 10 reactions", "contextType": "lesson", "standard_id": "std-10-gseb", "medium": "english"})
    assert state["retrieval"][0][3] == ("textbook", "lesson_plan", "lesson_plan_resource")


def test_without_a_class_the_answer_is_general_not_an_error(http):
    build, state = http
    r = _post(build(), {"prompt": "Grade 10 reactions", "contextType": "lesson"})
    assert r.status_code == 200 and r.json()["grounded"] is False and state["retrieval"] == []


def test_auto_grading_is_flagged_for_review(http):
    build, _ = http
    llm = FakeLLM([_grading([("definition", 2, 2)], review=False)])
    r = _post(build(llm=llm), {"prompt": "Rubric: definition 2 marks. Student: a metal conducts heat.", "contextType": "auto_grading"})
    body = r.json()
    assert r.status_code == 200 and body["needs_teacher_review"] is True and "for the teacher to review" in body["reply"]


@pytest.mark.parametrize("ctx", [c for c, r in CONTEXT_ROUTES.items() if r.kind == "pending"])
def test_unbuilt_tools_answer_503_so_the_erp_can_fall_back(http, ctx):
    build, state = http
    r = _post(build(), {"prompt": TEACHER_PROMPTS[ctx], "contextType": ctx})
    assert r.status_code == 503 and ctx in r.json()["detail"] and state["llm"].calls == []


def test_short_pasted_material_gets_a_friendly_422(http):
    build, _ = http
    r = _post(build(), {"prompt": "hi", "contextType": "exam_difficulty_analyzer"})
    assert r.status_code == 422 and "question paper" in r.json()["detail"]


def test_unknown_context_is_general(http):
    build, _ = http
    assert _post(build(), {"prompt": "hello there", "contextType": "brand_new"}).json()["contextType"] == "general"


def test_only_teachers_may_call_it_and_teachers_cannot_use_the_student_endpoint(http):
    build, _ = http
    for role in ("student", "parent", "admin", "hr", None):
        assert _post(build(role=role), {"prompt": "hi"}).status_code == 403
    assert _post(build(role="TEACHER"), {"prompt": "hi"}).status_code == 200
    assert build(role="teacher").post("/v1/student/assist", json={"prompt": "hi"}).status_code == 403


def test_missing_school_is_a_400(http):
    build, _ = http
    assert _post(build(school=None), {"prompt": "hi"}).status_code == 400


def test_language_follows_the_medium(http):
    build, state = http
    r = _post(build(), {"prompt": "write a notice", "contextType": "message_generator", "medium": "gujarati"})
    assert r.json()["language"] == "gu" and "Gujarati" in state["llm"].calls[0]["system"]


def test_context_type_listing_says_what_is_built(http):
    build, _ = http
    rows = {r["contextType"]: r for r in build().get("/v1/teacher/context-types").json()}
    assert set(rows) == set(ERP_CONTEXT_TYPES)
    assert sum(r["available"] for r in rows.values()) == 42 and rows["teaching_performance_analysis"]["available"] is False
    assert rows["marks_analysis"]["available"] is True and rows["marks_analysis"]["needs_records"] is True
    assert rows["lesson"]["uses_class_library"] is True
    assert build(role="student").get("/v1/teacher/context-types").status_code == 403


def test_structured_tool_listing_is_role_scoped(http):
    build, _ = http
    teacher_ids = {t["id"] for t in build().get("/v1/tools").json()}
    student_ids = {t["id"] for t in build(role="student").get("/v1/tools").json()}
    assert teacher_ids == {t.id for t in TEACHER_TOOLS} and not teacher_ids & student_ids
