"""The delivery pack (docs/) must stay in sync with the code."""
import importlib.util
import json
import sys
from pathlib import Path

import jsonschema
import pytest

from app.tools.examples import (
    ADMIN_EXAMPLES, ADMIN_PROMPTS, ASSIST_PROMPTS, PARENT_EXAMPLES, PARENT_PROMPTS, SAMPLE_SCOPE, TEACHER_EXAMPLES, TEACHER_PROMPTS, TOOL_EXAMPLES,
)
from app.tools.registry import list_tools
from app.tools.student_assist import CONTEXT_ROUTES
from app.tools.admin_assist import CONTEXT_ROUTES as ADMIN_ROUTES
from app.tools.parent_assist import CONTEXT_ROUTES as PARENT_ROUTES
from app.tools.teacher_assist import CONTEXT_ROUTES as TEACHER_ROUTES

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def _script(name):
    spec = importlib.util.spec_from_file_location(f"script_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("spec", list_tools(portal="student"), ids=lambda s: s.id)
def test_every_tool_has_a_valid_example(spec):
    assert spec.id in TOOL_EXAMPLES, "add an example to app/tools/examples.py"
    jsonschema.Draft202012Validator(spec.input_schema).validate(TOOL_EXAMPLES[spec.id])


def test_no_examples_for_tools_that_do_not_exist():
    assert set(TOOL_EXAMPLES) == {s.id for s in list_tools(portal="student")}


@pytest.mark.parametrize("spec", list_tools(portal="teacher"), ids=lambda s: s.id)
def test_every_teacher_tool_has_a_valid_example(spec):
    assert spec.id in TEACHER_EXAMPLES, "add an example to app/tools/examples.py"
    jsonschema.Draft202012Validator(spec.input_schema).validate(TEACHER_EXAMPLES[spec.id])


def test_no_teacher_examples_for_tools_that_do_not_exist():
    assert set(TEACHER_EXAMPLES) == {s.id for s in list_tools(portal="teacher")}
    assert set(TEACHER_PROMPTS) == set(TEACHER_ROUTES)


@pytest.mark.parametrize("spec", list_tools(portal="parent"), ids=lambda s: s.id)
def test_every_parent_tool_has_a_valid_example(spec):
    assert spec.id in PARENT_EXAMPLES, "add an example to app/tools/examples.py"
    jsonschema.Draft202012Validator(spec.input_schema).validate(PARENT_EXAMPLES[spec.id])


def test_no_parent_examples_for_tools_that_do_not_exist():
    assert set(PARENT_EXAMPLES) == {s.id for s in list_tools(portal="parent")}
    assert set(PARENT_PROMPTS) == set(PARENT_ROUTES)


@pytest.mark.parametrize("spec", list_tools(portal="admin"), ids=lambda s: s.id)
def test_every_admin_tool_has_a_valid_example(spec):
    assert spec.id in ADMIN_EXAMPLES, "add an example to app/tools/examples.py"
    jsonschema.Draft202012Validator(spec.input_schema).validate(ADMIN_EXAMPLES[spec.id])


def test_no_admin_examples_for_tools_that_do_not_exist():
    assert set(ADMIN_EXAMPLES) == {s.id for s in list_tools(portal="admin")}
    assert set(ADMIN_PROMPTS) == set(ADMIN_ROUTES)


def test_every_context_type_has_a_sample_prompt():
    assert set(ASSIST_PROMPTS) == set(CONTEXT_ROUTES)
    assert all(len(p) >= 20 for p in ASSIST_PROMPTS.values())  # the summarizer needs 20+ characters
    assert set(SAMPLE_SCOPE) == {"standard_id", "subject_id", "medium"}


def test_openapi_export_is_up_to_date():
    export = _script("export_openapi")
    current = (DOCS / "openapi.json").read_text(encoding="utf-8")
    assert current == export.render(), "run `python scripts/export_openapi.py`"


def test_postman_collection_is_up_to_date():
    build = _script("build_postman")
    current = (DOCS / "AI_TUTOR.postman_collection.json").read_text(encoding="utf-8")
    assert current == build.render(), "run `python scripts/build_postman.py`"


def test_openapi_describes_the_app_facing_endpoints():
    spec = json.loads((DOCS / "openapi.json").read_text(encoding="utf-8"))
    for path in ("/v1/student/assist", "/v1/student/context-types", "/v1/teacher/assist",
                 "/v1/teacher/context-types", "/v1/parent/assist", "/v1/parent/context-types",
                 "/v1/admin/assist", "/v1/admin/context-types",
                 "/v1/tools", "/v1/tools/run", "/chat", "/health"):
        assert path in spec["paths"], path
    props = spec["components"]["schemas"]["AssistRequest"]["properties"]
    assert {"prompt", "contextType", "standard_id", "medium", "language", "session_id"} <= set(props)


def test_every_postman_request_hits_a_documented_path_with_valid_json():
    openapi = json.loads((DOCS / "openapi.json").read_text(encoding="utf-8"))["paths"]
    collection = json.loads((DOCS / "AI_TUTOR.postman_collection.json").read_text(encoding="utf-8"))
    requests = [i for folder in collection["item"] for i in folder["item"]]
    expected = (1 + len(CONTEXT_ROUTES) + 1 + len(list_tools(portal="student")) + 3
                + len(TEACHER_ROUTES) + 1 + len(list_tools(portal="teacher"))
                + len(PARENT_ROUTES) + 1 + len(list_tools(portal="parent"))
                + len(ADMIN_ROUTES) + 1 + len(list_tools(portal="admin")))
    assert len(requests) == expected
    for item in requests:
        req = item["request"]
        path = "/" + "/".join(req["url"]["path"])
        assert path in openapi and req["method"].lower() in openapi[path], item["name"]
        if "body" in req:
            json.loads(req["body"]["raw"])


def test_postman_bodies_are_valid_requests():
    collection = json.loads((DOCS / "AI_TUTOR.postman_collection.json").read_text(encoding="utf-8"))
    from app.api.routes.student_assist import AssistRequest

    assist = next(f for f in collection["item"] if f["name"].startswith("Student assist"))
    for item in assist["item"]:
        AssistRequest(**json.loads(item["request"]["body"]["raw"]))  # must pass validation
    tools = next(f for f in collection["item"] if f["name"].startswith("Student tools"))
    for item in tools["item"][1:]:
        body = json.loads(item["request"]["body"]["raw"])
        spec = next(s for s in list_tools(portal="student") if s.id == body["tool_id"])
        jsonschema.Draft202012Validator(spec.input_schema).validate(body["input"])
    teacher = next(f for f in collection["item"] if f["name"].startswith("Teacher assist"))
    for item in teacher["item"]:
        AssistRequest(**json.loads(item["request"]["body"]["raw"]))
    parent = next(f for f in collection["item"] if f["name"].startswith("Parent assist"))
    for item in parent["item"]:
        AssistRequest(**json.loads(item["request"]["body"]["raw"]))
    parent_tools = next(f for f in collection["item"] if f["name"].startswith("Parent tools"))
    for item in parent_tools["item"][1:]:
        body = json.loads(item["request"]["body"]["raw"])
        spec = next(s for s in list_tools(portal="parent") if s.id == body["tool_id"])
        jsonschema.Draft202012Validator(spec.input_schema).validate(body["input"])
    admin = next(f for f in collection["item"] if f["name"].startswith("Admin assist"))
    for item in admin["item"]:
        AssistRequest(**json.loads(item["request"]["body"]["raw"]))
    admin_tools = next(f for f in collection["item"] if f["name"].startswith("Admin tools"))
    for item in admin_tools["item"][1:]:
        body = json.loads(item["request"]["body"]["raw"])
        spec = next(s for s in list_tools(portal="admin") if s.id == body["tool_id"])
        jsonschema.Draft202012Validator(spec.input_schema).validate(body["input"])
    teacher_tools = next(f for f in collection["item"] if f["name"].startswith("Teacher tools"))
    for item in teacher_tools["item"][1:]:
        body = json.loads(item["request"]["body"]["raw"])
        spec = next(s for s in list_tools(portal="teacher") if s.id == body["tool_id"])
        jsonschema.Draft202012Validator(spec.input_schema).validate(body["input"])
