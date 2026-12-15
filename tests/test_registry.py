import jsonschema
import pytest

from app.tools.registry import get_tool, list_tools

ALLOWED_KEYWORDS = {"type", "properties", "required", "items", "enum", "additionalProperties"}


def _check_strict(schema: dict, path: str = "$") -> None:
    unknown = set(schema) - ALLOWED_KEYWORDS
    assert not unknown, f"{path}: keywords not allowed in strict output schemas: {unknown}"
    if schema["type"] == "object":
        assert schema["additionalProperties"] is False, f"{path}: additionalProperties must be false"
        assert schema["required"] == list(schema["properties"]), f"{path}: all properties required"
        for key, sub in schema["properties"].items():
            _check_strict(sub, f"{path}.{key}")
    if schema["type"] == "array":
        _check_strict(schema["items"], f"{path}[]")


STUDENT_TOOLS = list_tools(portal="student")


def test_student_tools_registered():
    ids = {t.id for t in STUDENT_TOOLS}
    assert ids == {
        "student.lesson_generator",
        "student.quiz_generator",
        "student.question_generator",
        "student.answer_explanation",
        "student.revision_assistant",
        "student.content_summarizer",
        "student.study_planner",
        "student.resource_recommendations",
        "student.book_recommendations",
        "student.productivity_suggestions",
        "student.career_guide",
        "student.helper",
        "student.weak_subject_analysis",
        "student.improvement_plan",
        "student.progress_prediction",
        "student.schedule_reminders",
    }


@pytest.mark.parametrize("spec", STUDENT_TOOLS, ids=lambda s: s.id)
def test_schemas_are_valid_and_strict(spec):
    jsonschema.Draft202012Validator.check_schema(spec.input_schema)
    jsonschema.Draft202012Validator.check_schema(spec.output_schema)
    _check_strict(spec.output_schema)
    assert spec.roles == frozenset({"student"})
    assert spec.system_prompt.strip() or not spec.uses_llm
    if spec.grounded:
        assert spec.query_fields or spec.queries_from_data, "grounded tools need a way to build a search query"
        for field in spec.query_fields:
            assert field in spec.input_schema["properties"]
    if not spec.uses_llm:
        assert spec.compute is not None, "a tool without a model must compute its output"
    if spec.queries_from_data:
        assert spec.compute is not None


def test_unknown_tool_is_none():
    assert get_tool("student.nope") is None


def test_role_filter():
    assert list_tools(role="student")
    assert list_tools(role="STUDENT")  # case-insensitive
    assert not list_tools(role="parent", portal="student")
