from typing import Any

from openai import AsyncOpenAI

from app.config import settings
from app.providers.llm.base import LLMProvider, StructuredResult, parse_json_object
from app.services.usage import record_chat


class OpenAIProvider(LLMProvider):
    supports_tools = True

    def __init__(self) -> None:
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model

    async def generate(self, system_prompt: str, messages: list[dict[str, str]]) -> str:
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system_prompt}, *messages],
        )
        record_chat(self.model, response.usage)
        return response.choices[0].message.content or ""

    async def generate_structured(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any],
        name: str = "output",
    ) -> StructuredResult:
        # Native structured outputs (strict mode). The schemas in app/tools/ are written to
        # satisfy strict mode: every property required, additionalProperties false, and only
        # type/properties/required/items/enum keywords. Not yet exercised against a live key.
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system_prompt}, *messages],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": name, "schema": json_schema, "strict": True},
            },
        )
        record_chat(self.model, response.usage)
        usage = None
        if response.usage is not None:
            usage = {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
            }
        return StructuredResult(
            data=parse_json_object(response.choices[0].message.content or ""), usage=usage
        )

    async def generate_with_tools(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system_prompt}, *messages],
            tools=tools,
            tool_choice="auto",
        )
        record_chat(self.model, response.usage)
        message = response.choices[0].message
        return {
            "content": message.content,
            "tool_calls": [
                {"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
                for tc in (message.tool_calls or [])
            ],
        }
