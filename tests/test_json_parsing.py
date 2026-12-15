import pytest

from app.providers.llm.base import StructuredOutputError, parse_json_object


def test_plain_object():
    assert parse_json_object('{"a": 1}') == {"a": 1}


def test_fenced_object():
    assert parse_json_object('```json\n{"a": "ગુજરાતી"}\n```') == {"a": "ગુજરાતી"}


def test_prose_around_object():
    assert parse_json_object('Sure! Here it is: {"a": [1, 2]} Hope that helps.') == {"a": [1, 2]}


@pytest.mark.parametrize("bad", ["", "no json here", '{"a": ', "[1, 2, 3]"])
def test_rejects_non_objects(bad):
    with pytest.raises(StructuredOutputError):
        parse_json_object(bad)
