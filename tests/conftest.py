"""Shared test helpers. Nothing here calls a real LLM, embedding model or database."""
from typing import Any

import pytest

from app.providers.llm.base import LLMProvider, StructuredOutputError, StructuredResult


def sample_from_schema(schema: dict[str, Any]) -> Any:
    """Smallest value that satisfies one of our strict output schemas."""
    kind = schema["type"]
    if kind == "object":
        return {k: sample_from_schema(v) for k, v in schema["properties"].items()}
    if kind == "array":
        return [sample_from_schema(schema["items"])]
    if kind == "string":
        return schema["enum"][0] if "enum" in schema else "text"
    if kind == "integer":
        return 1
    if kind == "boolean":
        return True
    raise AssertionError(f"Unsupported schema type in tool output: {kind}")


class FakeLLM(LLMProvider):
    """Scripted provider: each item is a dict (valid reply) or an exception to raise."""

    def __init__(self, script: list[Any] | None = None) -> None:
        self.script = list(script or [])
        self.calls: list[dict[str, Any]] = []

    async def generate(self, system_prompt, messages):
        raise AssertionError("tools must use generate_structured")

    async def generate_structured(self, system_prompt, messages, json_schema, name="output"):
        self.calls.append(
            {"system": system_prompt, "messages": messages, "schema": json_schema, "name": name}
        )
        item = self.script.pop(0) if self.script else sample_from_schema(json_schema)
        if isinstance(item, Exception):
            raise item
        return StructuredResult(data=item, usage={"input_tokens": 10, "output_tokens": 5})


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def chunks() -> list[dict]:
    return [
        {"chunk_id": "c1", "document_title": "Science Ch 3", "content": "Metals conduct heat.", "distance": 0.1},
        {"chunk_id": "c2", "document_title": "Science Ch 3", "content": "Non-metals are poor conductors.", "distance": 0.2},
    ]


__all__ = ["FakeLLM", "sample_from_schema", "StructuredOutputError"]
