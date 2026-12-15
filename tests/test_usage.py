"""Token and cost logging: what is recorded, for which feature, and that it never leaks outside a request scope."""
from types import SimpleNamespace

import pytest

from app.config import settings
from app.services import usage
from app.services.tool_runner import run_tool
from app.tools.registry import get_tool
from tests.conftest import FakeLLM


@pytest.fixture
def rows(monkeypatch):
    """Captures what would be written to ai_tutor.usage_log (no database)."""
    captured = []

    async def fake_persist(row):
        captured.append(row)

    monkeypatch.setattr(usage, "_persist", fake_persist)
    return captured


async def _drain():
    import asyncio

    while usage._pending:
        await asyncio.gather(*list(usage._pending))


def _chat(prompt, completion, cached=0):
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion,
                           prompt_tokens_details=SimpleNamespace(cached_tokens=cached))


async def test_chat_call_inside_a_scope_is_recorded_with_its_cost(rows):
    with usage.usage_scope(feature="student.quiz_generator", portal="student", school_id="s1"):
        usage.record_chat("gpt-4o-mini", _chat(1000, 500, cached=200))
    await _drain()
    [row] = rows
    assert (row["kind"], row["model"], row["feature"], row["portal"], row["school_id"]) == (
        "llm", "gpt-4o-mini", "student.quiz_generator", "student", "s1")
    assert (row["input_tokens"], row["cached_tokens"], row["output_tokens"]) == (1000, 200, 500)
    # 800 fresh * 0.15 + 200 cached * 0.075 + 500 out * 0.60, per million
    assert row["est_usd"] == pytest.approx((800 * 0.15 + 200 * 0.075 + 500 * 0.60) / 1e6)


async def test_nothing_is_recorded_outside_a_scope_or_when_switched_off(rows, monkeypatch):
    usage.record_chat("gpt-4o-mini", _chat(10, 10))  # e.g. the library loader or a script
    with usage.usage_scope(feature="x"):
        monkeypatch.setattr(settings, "usage_logging", False)
        usage.record_chat("gpt-4o-mini", _chat(10, 10))
    await _drain()
    assert rows == []


async def test_unknown_model_is_logged_without_a_made_up_price(rows):
    with usage.usage_scope(feature="x"):
        usage.record_chat("some-future-model", _chat(100, 100))
    await _drain()
    assert rows[0]["est_usd"] is None and rows[0]["input_tokens"] == 100


async def test_embedding_stt_and_tts_costs(rows):
    with usage.usage_scope(feature="chat:doubt"):
        usage.record_embedding("text-embedding-3-small", SimpleNamespace(total_tokens=1_000_000))
        usage.record_stt("whisper-1", 60.0)
        usage.record_tts("tts-1", 1000)
    await _drain()
    by_kind = {r["kind"]: r for r in rows}
    assert by_kind["embedding"]["est_usd"] == pytest.approx(0.02)
    assert by_kind["stt"]["est_usd"] == pytest.approx(0.006) and by_kind["stt"]["audio_seconds"] == 60.0
    assert by_kind["tts"]["est_usd"] == pytest.approx(0.015) and by_kind["tts"]["characters"] == 1000


def test_scopes_nest_and_always_reset():
    assert usage.current_scope() is None
    with usage.usage_scope(feature="outer", portal="student"):
        with usage.usage_scope(feature="inner", school_id="s1"):
            assert usage.current_scope() == {"feature": "inner", "portal": "student", "school_id": "s1"}
        assert usage.current_scope()["feature"] == "outer"
    assert usage.current_scope() is None


async def test_decorator_tags_from_the_arguments_and_keeps_the_signature():
    seen = {}

    @usage.with_usage_scope(lambda a: {"feature": f"chat:{a.get('mode', 'doubt')}", "school_id": a["school_id"]})
    async def ask(db, school_id, mode="doubt"):
        seen.update(usage.current_scope())
        return "answer"

    assert await ask(None, "s9", mode="exam_prep") == "answer"
    assert seen == {"feature": "chat:exam_prep", "school_id": "s9"}
    assert usage.current_scope() is None and ask.__name__ == "ask"
    await ask(None, "s9")
    assert seen["feature"] == "chat:doubt"  # default used when the caller did not pass a mode


async def test_a_failing_tag_function_never_breaks_the_call():
    @usage.with_usage_scope(lambda a: 1 / 0)
    async def work():
        return "still works"

    assert await work() == "still works"


async def test_openai_providers_report_their_usage(rows, monkeypatch):
    from app.providers.embeddings.openai_provider import OpenAIEmbeddingsProvider
    from app.providers.llm.openai_provider import OpenAIProvider

    monkeypatch.setattr(settings, "openai_api_key", "sk-test")
    message = SimpleNamespace(content="hi", tool_calls=[])
    completion = SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=_chat(300, 40))

    async def create(**kwargs):
        return completion

    llm = OpenAIProvider()
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    async def embed_create(**kwargs):
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.0])], usage=SimpleNamespace(total_tokens=7))

    emb = OpenAIEmbeddingsProvider()
    emb.client = SimpleNamespace(embeddings=SimpleNamespace(create=embed_create))

    with usage.usage_scope(feature="chat:doubt"):
        assert await llm.generate("system", [{"role": "user", "content": "q"}]) == "hi"
        await llm.generate_with_tools("system", [{"role": "user", "content": "q"}], tools=[])
        await emb.embed(["a question"])
    await _drain()
    assert sorted(r["kind"] for r in rows) == ["embedding", "llm", "llm"]
    assert [r["input_tokens"] for r in rows if r["kind"] == "llm"] == [300, 300]


async def test_run_tool_tags_usage_with_the_tool_and_portal(rows, monkeypatch):
    """The real wiring: a call made while a tool runs is attributed to that tool's id and portal."""
    spec = get_tool("student.helper")

    class UsageReportingLLM(FakeLLM):
        async def generate_structured(self, *args, **kwargs):
            usage.record_chat("gpt-4o-mini", _chat(500, 100))
            return await super().generate_structured(*args, **kwargs)

    await run_tool(spec=spec, db=None, llm=UsageReportingLLM(), school_id="school-a", user_id="stu-1",
                   role="student", tool_input={"message": "How do I focus better?"})
    await _drain()
    assert rows and all(r["feature"] == "student.helper" and r["portal"] == "student" and r["school_id"] == "school-a"
                        for r in rows)
