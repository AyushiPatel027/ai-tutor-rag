"""Tiny helpers for writing JSON Schemas that satisfy OpenAI strict structured-output mode:
every property required, additionalProperties false, and only basic keywords. Keep it that
way -- strict mode rejects minLength/maximum/etc., and range checks belong in the input
schema (which is validated by us, not sent to the model)."""
from typing import Any


def text() -> dict[str, Any]:
    return {"type": "string"}


def integer() -> dict[str, Any]:
    return {"type": "integer"}


def boolean() -> dict[str, Any]:
    return {"type": "boolean"}


def number() -> dict[str, Any]:
    return {"type": "number"}


def nullable_number() -> dict[str, Any]:
    """For rules-only tools, whose output is never sent to a model: a number that may be absent."""
    return {"type": ["number", "null"]}


def array(items: dict[str, Any]) -> dict[str, Any]:
    return {"type": "array", "items": items}


def one_of(*values: str) -> dict[str, Any]:
    return {"type": "string", "enum": list(values)}


def obj(**properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
