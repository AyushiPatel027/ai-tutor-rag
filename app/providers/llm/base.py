import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


class StructuredOutputError(Exception):
    """The model's reply could not be parsed as a JSON object."""


@dataclass
class StructuredResult:
    data: dict[str, Any]
    # {"input_tokens": int, "output_tokens": int} when the provider reports it, else None.
    usage: dict[str, int] | None = None


def parse_json_object(text: str) -> dict[str, Any]:
    """Extracts one JSON object from a model reply, tolerating ``` fences and stray prose."""
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip(), flags=re.IGNORECASE)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise StructuredOutputError("No JSON object found in model reply")
    try:
        data = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise StructuredOutputError(f"Invalid JSON in model reply: {exc}") from exc
    if not isinstance(data, dict):
        raise StructuredOutputError("Model reply JSON is not an object")
    return data


class LLMProvider(ABC):
    @abstractmethod
    async def generate(self, system_prompt: str, messages: list[dict[str, str]]) -> str:
        """Generate a reply given a system prompt and a list of {role, content} messages."""

    # Tool-calling (agentic) support is optional per-provider. OpenAI's function-calling API
    # is the only one implemented for now (see openai_provider.py) -- Ollama/Anthropic report
    # supports_tools = False and the agent service (app/services/agent_service.py) falls back
    # to a plain single-shot RAG answer for them instead of raising. Unifying tool-calling
    # across all three providers' different wire formats was judged not worth the time given
    # the delivery deadline; see HANDOVER_RAG_AGENT.md "Review items".
    supports_tools: bool = False

    async def generate_structured(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any],
        name: str = "output",
    ) -> StructuredResult:
        """Returns a JSON object matching `json_schema`. This default works for any provider by
        asking for JSON-only output and parsing it; providers with native structured outputs
        (OpenAI) override it. Callers must still validate the result against the schema."""
        instruction = (
            f"{system_prompt}\n\nReply with ONLY one JSON object that matches this JSON Schema. "
            "No prose and no markdown fences.\n" + json.dumps(json_schema)
        )
        text = await self.generate(instruction, messages)
        return StructuredResult(data=parse_json_object(text))

    async def generate_with_tools(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        raise NotImplementedError(f"{type(self).__name__} does not support tool calling")
