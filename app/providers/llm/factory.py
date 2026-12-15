from functools import lru_cache

from app.config import settings
from app.providers.llm.base import LLMProvider


@lru_cache
def get_llm_provider() -> LLMProvider:
    provider = settings.llm_provider.lower()
    if provider == "ollama":
        from app.providers.llm.ollama_provider import OllamaProvider

        return OllamaProvider()
    if provider == "openai":
        from app.providers.llm.openai_provider import OpenAIProvider

        return OpenAIProvider()
    if provider == "anthropic":
        from app.providers.llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider()
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider}")
