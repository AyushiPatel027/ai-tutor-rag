"""What each OpenAI call costs, recorded per feature.

A request is wrapped in `usage_scope(feature=..., portal=..., school_id=...)` (see `with_usage_scope`, applied to
`run_tool` and `ask_question`). The OpenAI providers then call `record_chat` / `record_embedding` / `record_stt` /
`record_tts` after each call. Inside a scope that writes one log line and one row in `ai_tutor.usage_log` (in the
background: it never slows or breaks an answer). Outside a scope (the library loader, scripts) nothing is recorded;
the loader keeps its own ledger.

Read it back with `scripts/usage_report.py`. Prices below are OpenAI's list prices as known when this was written,
in USD; they are estimates for planning, check the OpenAI dashboard for the real bill. A model missing from the
table is logged with est_usd = None rather than guessed.
"""
import asyncio
import functools
import inspect
import logging
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from app.config import settings

log = logging.getLogger("ai_tutor.usage")

# USD per million tokens: (input, cached input, output)
CHAT_PRICES: dict[str, tuple[float, float, float]] = {
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "gpt-4o": (2.50, 1.25, 10.00),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4.1": (2.00, 0.50, 8.00),
}
EMBEDDING_PRICES: dict[str, float] = {  # USD per million tokens
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
    "text-embedding-ada-002": 0.10,
}
WHISPER_USD_PER_MINUTE = 0.006
TTS_USD_PER_MILLION_CHARS: dict[str, float] = {"tts-1": 15.0, "tts-1-hd": 30.0}

_scope: ContextVar[dict[str, Any] | None] = ContextVar("usage_scope", default=None)
_pending: set[asyncio.Task] = set()  # keeps background writes alive until they finish


@contextmanager
def usage_scope(**tags: Any):
    """Tag every OpenAI call made inside the block (feature, portal, school_id...). Nested scopes add to the outer one."""
    token = _scope.set({**(_scope.get() or {}), **{k: v for k, v in tags.items() if v is not None}})
    try:
        yield
    finally:
        _scope.reset(token)


def current_scope() -> dict[str, Any] | None:
    return _scope.get()


def with_usage_scope(tags: Callable[[dict[str, Any]], dict[str, Any]]):
    """Decorator: run an async function inside usage_scope(**tags(bound_arguments)). Keeps the name and signature."""

    def decorator(fn):
        signature = inspect.signature(fn)

        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            bound = signature.bind_partial(*args, **kwargs)
            try:
                scope_tags = tags(dict(bound.arguments))
            except Exception:  # noqa: BLE001 - tagging must never break the call
                scope_tags = {}
            with usage_scope(**scope_tags):
                return await fn(*args, **kwargs)

        return wrapper

    return decorator


def chat_cost(model: str, input_tokens: int, cached_tokens: int, output_tokens: int) -> float | None:
    price = CHAT_PRICES.get(model)
    if price is None:
        return None
    p_in, p_cached, p_out = price
    fresh = max(input_tokens - cached_tokens, 0)
    return (fresh * p_in + cached_tokens * p_cached + output_tokens * p_out) / 1_000_000


def _record(kind: str, model: str, *, input_tokens: int = 0, output_tokens: int = 0, cached_tokens: int = 0,
            audio_seconds: float | None = None, characters: int | None = None, est_usd: float | None = None) -> None:
    scope = _scope.get()
    if scope is None or not settings.usage_logging:
        return
    row = {
        "kind": kind, "model": model[:64], "feature": str(scope.get("feature") or "unknown")[:96],
        "portal": (str(scope["portal"])[:16] if scope.get("portal") else None),
        "school_id": (str(scope["school_id"])[:64] if scope.get("school_id") else None),
        "input_tokens": int(input_tokens), "output_tokens": int(output_tokens), "cached_tokens": int(cached_tokens),
        "audio_seconds": audio_seconds, "characters": characters,
        "est_usd": (round(est_usd, 6) if est_usd is not None else None),
    }
    log.info("openai_usage kind=%s model=%s feature=%s in=%d cached=%d out=%d usd=%s", kind, model, row["feature"],
             row["input_tokens"], row["cached_tokens"], row["output_tokens"], row["est_usd"])
    try:
        task = asyncio.get_running_loop().create_task(_persist(row))
    except RuntimeError:  # no running loop (sync caller): the log line is enough
        return
    _pending.add(task)
    task.add_done_callback(_pending.discard)


async def _persist(row: dict[str, Any]) -> None:
    try:
        from app.db.base import AsyncSessionLocal
        from app.db.models import UsageLog

        async with AsyncSessionLocal() as session:
            session.add(UsageLog(**row))
            await session.commit()
    except Exception as exc:  # noqa: BLE001 - a failed usage write must never affect an answer
        log.warning("could not store usage row: %s: %s", type(exc).__name__, exc)


def _tokens(usage: Any, name: str) -> int:
    return int(getattr(usage, name, 0) or 0) if usage is not None else 0


def record_chat(model: str, usage: Any) -> None:
    """`usage` is the `usage` object of an OpenAI chat completion (or None)."""
    if usage is None:
        return
    prompt, completion = _tokens(usage, "prompt_tokens"), _tokens(usage, "completion_tokens")
    cached = _tokens(getattr(usage, "prompt_tokens_details", None), "cached_tokens")
    _record("llm", model, input_tokens=prompt, output_tokens=completion, cached_tokens=cached,
            est_usd=chat_cost(model, prompt, cached, completion))


def record_embedding(model: str, usage: Any) -> None:
    if usage is None:
        return
    tokens = _tokens(usage, "total_tokens") or _tokens(usage, "prompt_tokens")
    price = EMBEDDING_PRICES.get(model)
    _record("embedding", model, input_tokens=tokens, est_usd=(tokens * price / 1_000_000 if price is not None else None))


def record_stt(model: str, seconds: float | None) -> None:
    _record("stt", model, audio_seconds=seconds, est_usd=(seconds / 60 * WHISPER_USD_PER_MINUTE if seconds else None))


def record_tts(model: str, characters: int) -> None:
    price = TTS_USD_PER_MILLION_CHARS.get(model)
    _record("tts", model, characters=characters, est_usd=(characters * price / 1_000_000 if price is not None else None))
