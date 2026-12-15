"""Admin portal (A1): the tools that work from typed text, the context-type routing and the endpoint the ERP's
Admin AI screens call, plus the ingest-role fix found while reading the ERP's roles. No database, model or
network."""
import jsonschema
import pytest
from fastapi.testclient import TestClient

from app.api.deps import ADMIN_ROLES, CurrentUser, get_current_user
from app.api.routes.tools import get_llm
from app.db.base import get_db
from app.main import app
from app.services import tool_runner
from app.services.tool_runner import ToolError, run_tool
from app.tools.admin_assist import CONTEXT_ROUTES, route_for
from app.tools.assist_routes import PromptError
from app.tools.examples import ADMIN_EXAMPLES, ADMIN_PROMPTS
from app.tools.registry import get_tool, list_tools
from app.tools.render import render_markdown
from tests.conftest import FakeLLM, sample_from_schema

# Copied from backend-school/backend/src/modules/school/school.admin.ai.handlers.js (ADMIN_AI_CONTEXT_TYPES) as of
# 2026-10-01. If the ERP adds one, add it here and to the table.
ERP_CONTEXT_TYPES = [
    "general", "task_prioritization", "workload_analysis", "performance_insights", "academic_insights",
    "participation_analysis", "demand_prediction", "room_allocation", "event_planning",
    "communication_suggestions", "message_generator", "message_summarization", "teaching_performance",
    "syllabus_completion_alerts", "class_performance", "lesson_tracking", "teacher_workload_alerts",
    "teacher_attendance_pattern", "marks_analysis", "weak_student_detection", "student_progress_prediction",
    "improvement_plans", "exam_difficulty_analyzer", "behavior_participation", "meeting_notes",
    "content_summarizer", "automated_reminders", "parent_communication", "admission_inquiry", "report_generator",
]

ADMIN_TOOLS = list_tools(portal="admin")
COMMON = dict(db=None, school_id="school-a", user_id="admin-1", role="schooladmin")
BUILT = [c for c, r in CONTEXT_ROUTES.items() if r.kind == "tool"]
ENGINES = ["room_allocation"]  # work on rooms and sessions the administrator sends as JSON
TYPED = [c for c in BUILT if not CONTEXT_ROUTES[c].needs_records and c not in ENGINES]  # work from what the administrator types
RECORDS = [c for c in BUILT if CONTEXT_ROUTES[c].needs_records]  # read the school's records (test_admin_records.py)
PENDING = [c for c, r in CONTEXT_ROUTES.items() if r.kind == "pending"]
TYPED_TOOLS = [t for t in ADMIN_TOOLS if t.compute is None]  # the engine and records tools have a compute step


@pytest.fixture(autouse=True)
def no_retrieval(monkeypatch):
    async def boom(*a, **k):
        raise AssertionError("unexpected retrieval call")

    monkeypatch.setattr(tool_runner, "retrieve_chunks", boom)


# --- roles: the ERP's real role names ---------------------------------------------------------------------------


@pytest.mark.parametrize("role,expected", [
    ("SCHOOLADMIN", True), ("schooladmin", True), ("SUPERADMIN", True), ("admin", True), ("TEACHER", True),
    ("ACCOUNTANT", False), ("HR", False), ("PARENT", False), ("STUDENT", False), (None, False), ("", False),
])
def test_ingest_admin_roles_match_the_erps_role_names(role, expected):
    assert CurrentUser(student_id="u", role=role).is_admin is expected
    assert {"admin", "schooladmin", "superadmin", "teacher"} == ADMIN_ROLES


# --- the tools -------------------------------------------------------------------------------------------------------


def test_the_expected_admin_tools_exist():
    assert {t.id for t in TYPED_TOOLS} == {
        "admin.helper", "admin.communication_suggestions", "admin.message_generator", "admin.message_summarization",
        "admin.meeting_notes", "admin.content_summarizer", "admin.parent_communication", "admin.event_planning",
        "admin.admission_inquiry", "admin.reminder_sequences", "admin.exam_difficulty_analyzer"}
    assert len(ADMIN_TOOLS) == 29 and len(RECORDS) == 17


ALLOWED = {"type", "properties", "required", "items", "enum", "additionalProperties"}


def _strict(schema, path="$"):
    assert not set(schema) - ALLOWED, f"{path}: {set(schema) - ALLOWED}"
    if schema["type"] == "object":
        assert schema["additionalProperties"] is False and schema["required"] == list(schema["properties"]), path
        for k, v in schema["properties"].items():
            _strict(v, f"{path}.{k}")
    if schema["type"] == "array":
        _strict(schema["items"], f"{path}[]")


@pytest.mark.parametrize("spec", ADMIN_TOOLS, ids=lambda s: s.id)
def test_admin_tool_definitions(spec):
    jsonschema.Draft202012Validator.check_schema(spec.input_schema)
    _strict(spec.output_schema)
    assert spec.portal == "admin" and spec.roles == frozenset({"admin", "schooladmin"})
    assert spec.id in ADMIN_EXAMPLES
    jsonschema.Draft202012Validator(spec.input_schema).validate(ADMIN_EXAMPLES[spec.id])
    if spec.compute is None:
        assert spec.system_prompt.strip() and spec.input_schema["required"] == ["request"]
    elif spec.needs_records:
        assert spec.input_schema["required"] == []  # records tools take no free text
    else:
        assert spec.id == "admin.room_allocation" and spec.input_schema["required"] == ["rooms", "sessions"]


def test_no_examples_for_tools_that_do_not_exist():
    assert set(ADMIN_EXAMPLES) == {t.id for t in ADMIN_TOOLS} and set(ADMIN_PROMPTS) == set(CONTEXT_ROUTES)


@pytest.mark.parametrize("spec", TYPED_TOOLS, ids=lambda s: s.id)
async def test_every_typed_admin_tool_runs(spec):
    out = sample_from_schema(spec.output_schema)
    result = await run_tool(spec=spec, llm=FakeLLM([out]), tool_input=ADMIN_EXAMPLES[spec.id], **COMMON)
    assert result["tool_id"] == spec.id and result["grounded"] is False and result["output"] == out


def test_the_exam_analyzer_is_the_teacher_tool_under_the_admin_portal():
    teacher, admin = get_tool("teacher.exam_difficulty_analyzer"), get_tool("admin.exam_difficulty_analyzer")
    assert admin.output_schema == teacher.output_schema and admin.system_prompt == teacher.system_prompt
    assert teacher.roles == frozenset({"teacher"}) and admin.roles == frozenset({"admin", "schooladmin"})
    assert teacher.portal == "teacher" and admin.portal == "admin"


@pytest.mark.parametrize("role", ["schooladmin", "SCHOOLADMIN", "admin", "Admin"])
async def test_school_administrators_can_run_admin_tools(role):
    await run_tool(spec=get_tool("admin.helper"), llm=FakeLLM(), tool_input={"request": "hi"}, **{**COMMON, "role": role})


@pytest.mark.parametrize("role", ["teacher", "parent", "student", "accountant", "superadmin", "hr", None])
async def test_other_roles_cannot_run_admin_tools(role):
    with pytest.raises(ToolError) as exc:
        await run_tool(spec=get_tool("admin.helper"), llm=FakeLLM(), tool_input={"request": "hi"}, **{**COMMON, "role": role})
    assert exc.value.status_code == 403


async def test_an_admin_cannot_run_the_other_portals_tools():
    for tool in ("teacher.helper", "parent.helper"):
        with pytest.raises(ToolError) as exc:
            await run_tool(spec=get_tool(tool), llm=FakeLLM(), tool_input={"request": "hi"}, **COMMON)
        assert exc.value.status_code == 403
    with pytest.raises(ToolError):
        await run_tool(spec=get_tool("student.helper"), llm=FakeLLM(), tool_input={"message": "hi"}, **COMMON)


async def test_prompts_do_not_let_the_model_invent_school_facts():
    llm = FakeLLM()
    await run_tool(spec=get_tool("admin.message_generator"), llm=llm, tool_input={"request": "notice"}, **COMMON)
    system = llm.calls[0]["system"]
    assert "never invent school policies, fees, dates or statistics" in system
    assert "leave a clear [placeholder]" in system and "Do not give medical or legal advice" in system


async def test_admission_replies_separate_typical_steps_from_school_specifics():
    system = get_tool("admin.admission_inquiry").system_prompt
    assert "ONLY if the administrator gave them" in system and "`to_confirm`" in system


async def test_reminder_sequences_are_drafts_only():
    assert "Nothing is sent" in get_tool("admin.reminder_sequences").system_prompt


@pytest.mark.parametrize("tool", ["admin.message_summarization", "admin.meeting_notes", "admin.content_summarizer",
                                  "admin.exam_difficulty_analyzer"])
async def test_pasted_material_needs_enough_text(tool):
    with pytest.raises(ToolError) as exc:
        await run_tool(spec=get_tool(tool), llm=FakeLLM(), tool_input={"request": "short"}, **COMMON)
    assert exc.value.status_code == 422


# --- routing ----------------------------------------------------------------------------------------------------------


def test_every_erp_context_type_is_routed_and_the_split():
    assert set(CONTEXT_ROUTES) == set(ERP_CONTEXT_TYPES)
    assert (len(TYPED), len(ENGINES), len(RECORDS), len(PENDING)) == (11, 1, 17, 1)
    assert PENDING == ["teaching_performance"]  # left out on purpose: it compares people


def test_every_built_context_reaches_exactly_one_admin_tool_and_every_tool_is_reachable():
    assert {CONTEXT_ROUTES[c].target for c in BUILT} == {t.id for t in ADMIN_TOOLS}
    assert len({CONTEXT_ROUTES[c].target for c in BUILT}) == len(ADMIN_TOOLS)
    for c in BUILT:
        assert get_tool(CONTEXT_ROUTES[c].target).portal == "admin", c


def test_pending_contexts_say_what_they_are_waiting_for():
    for c in PENDING:
        route = CONTEXT_ROUTES[c]
        assert route.build is None and route.needs_records and len(route.target) > 10, c
    assert "compares people" in CONTEXT_ROUTES["teaching_performance"].target


def test_unknown_and_missing_context_types_fall_back_to_general():
    for ctx in (None, "", "brand_new"):
        assert route_for(ctx)[0] == "general"
    assert route_for(" EVENT_PLANNING ")[0] == "event_planning"


@pytest.mark.parametrize("ctx", TYPED)
def test_a_sample_prompt_becomes_valid_input(ctx):
    from app.api.assist_models import fit

    route = CONTEXT_ROUTES[ctx]
    spec = get_tool(route.target)
    for prompt in (ADMIN_PROMPTS[ctx] + " " * 0 + "x" * 30 if ctx in ("message_summarization", "meeting_notes",
                   "content_summarizer", "exam_difficulty_analyzer") else ADMIN_PROMPTS[ctx], "x" * 12000):
        jsonschema.Draft202012Validator(spec.input_schema).validate(fit(route.build(prompt), spec.input_schema))


@pytest.mark.parametrize("ctx,what", [("message_summarization", "messages or document"), ("meeting_notes", "meeting notes"),
                                      ("content_summarizer", "text to summarize"), ("exam_difficulty_analyzer", "question paper")])
def test_pasted_material_must_be_long_enough_in_the_app_too(ctx, what):
    with pytest.raises(PromptError, match=what):
        CONTEXT_ROUTES[ctx].build("too short")


# --- rendering --------------------------------------------------------------------------------------------------------


def test_helper_reply_is_just_the_answer_and_messages_are_per_channel():
    assert render_markdown("admin.helper", {"answer": "  Check fire safety.  "}) == "Check fire safety."
    text = render_markdown("admin.message_generator", {"options": [
        {"channel": "sms", "subject": "", "body": "School closed 12 Nov."},
        {"channel": "email", "subject": "Holiday", "body": "Dear parents..."}], "tone_notes": []})
    assert "**SMS**\nSchool closed 12 Nov." in text and "**Email** — Subject: Holiday\nDear parents..." in text


# --- HTTP -------------------------------------------------------------------------------------------------------------


@pytest.fixture
def http():
    state = {"llm": FakeLLM()}

    def build(role="schooladmin", school="school-a", llm=None):
        state["llm"] = llm or FakeLLM()
        app.dependency_overrides[get_current_user] = lambda: CurrentUser(student_id="admin-1", role=role, school_id=school)
        app.dependency_overrides[get_llm] = lambda: state["llm"]

        async def no_db():
            yield None

        app.dependency_overrides[get_db] = no_db
        return TestClient(app)

    yield build, state
    app.dependency_overrides.clear()


def _post(client, ctx, prompt=None):
    return client.post("/v1/admin/assist", json={"prompt": prompt or ADMIN_PROMPTS[ctx], "contextType": ctx})


def test_requires_auth():
    assert TestClient(app).post("/v1/admin/assist", json={"prompt": "hi"}).status_code in (401, 403)


@pytest.mark.parametrize("ctx", TYPED)
def test_every_typed_context_answers_in_the_erp_shape(http, ctx):
    build, _ = http
    prompt = ADMIN_PROMPTS[ctx] if len(ADMIN_PROMPTS[ctx]) >= 20 else ADMIN_PROMPTS[ctx] + " " + "x" * 20
    r = _post(build(), ctx, prompt)
    body = r.json()
    assert r.status_code == 200, body
    assert body["provider"] == "ai_service" and body["contextType"] == ctx and body["reply"].strip()
    assert body["tool_id"] == CONTEXT_ROUTES[ctx].target and body["grounded"] is False and "data" not in body


def test_general_returns_the_answer_text(http):
    build, _ = http
    body = _post(build(), "general").json()
    assert body["reply"] == body["answer"] == "text"


@pytest.mark.parametrize("ctx", PENDING)
def test_unbuilt_tools_answer_503_so_the_erp_can_fall_back(http, ctx):
    build, state = http
    r = _post(build(), ctx)
    assert r.status_code == 503 and ctx in r.json()["detail"] and state["llm"].calls == []


def test_short_pasted_material_gets_a_friendly_422(http):
    build, _ = http
    r = _post(build(), "meeting_notes", "hi")
    assert r.status_code == 422 and "meeting notes" in r.json()["detail"]


def test_unknown_context_is_general_and_text_is_required(http):
    build, _ = http
    assert _post(build(), "brand_new", "hello there").json()["contextType"] == "general"
    assert build().post("/v1/admin/assist", json={"contextType": "general"}).status_code == 422


@pytest.mark.parametrize("role", ["teacher", "parent", "student", "accountant", "superadmin", "hr", None])
def test_only_school_administrators_may_call_it(http, role):
    build, _ = http
    assert _post(build(role=role), "general").status_code == 403


@pytest.mark.parametrize("role", ["schooladmin", "SCHOOLADMIN", "admin"])
def test_school_administrators_may_call_it(http, role):
    build, _ = http
    assert _post(build(role=role), "general").status_code == 200


def test_admins_cannot_use_the_other_portals_endpoints_and_they_cannot_use_this_one(http):
    build, _ = http
    admin = build(role="schooladmin")
    for portal in ("student", "teacher", "parent"):
        assert admin.post(f"/v1/{portal}/assist", json={"prompt": "hi"}).status_code == 403, portal
    for portal, role in (("student", "student"), ("teacher", "teacher"), ("parent", "parent")):
        assert _post(build(role=role), "general").status_code == 403, portal


def test_missing_school_is_a_400(http):
    build, _ = http
    assert _post(build(school=None), "general").status_code == 400


def test_language_follows_the_medium(http):
    build, state = http
    r = build().post("/v1/admin/assist", json={"prompt": "write a notice", "contextType": "message_generator", "medium": "gujarati"})
    assert r.json()["language"] == "gu" and "Gujarati" in state["llm"].calls[0]["system"]


def test_context_type_listing_says_what_is_built(http):
    build, _ = http
    rows = {r["contextType"]: r for r in build().get("/v1/admin/context-types").json()}
    assert set(rows) == set(ERP_CONTEXT_TYPES) and sum(r["available"] for r in rows.values()) == 29
    assert rows["teaching_performance"]["available"] is False and rows["room_allocation"]["available"] is True and rows["event_planning"]["available"] is True
    assert rows["report_generator"]["available"] and rows["report_generator"]["needs_records"] is True
    assert build(role="teacher").get("/v1/admin/context-types").status_code == 403


def test_structured_endpoint_lists_and_runs_admin_tools(http):
    build, _ = http
    client = build()
    assert {t["id"] for t in client.get("/v1/tools").json()} == {t.id for t in ADMIN_TOOLS}
    ok = client.post("/v1/tools/run", json={"tool_id": "admin.event_planning", "input": {"request": "sports day"}})
    assert ok.status_code == 200
    assert build(role="teacher").post("/v1/tools/run", json={"tool_id": "admin.event_planning", "input": {"request": "x"}}).status_code == 403
