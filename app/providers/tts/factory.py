from functools import lru_cache

from app.config import settings
from app.providers.tts.base import TTSProvider


@lru_cache
def get_tts_provider() -> TTSProvider:
    provider = settings.tts_provider.lower()
    if provider == "edge_tts":
        from app.providers.tts.edge_tts_provider import EdgeTTSProvider

        return EdgeTTSProvider()
    if provider == "openai":
        from app.providers.tts.openai_provider import OpenAITTSProvider

        return OpenAITTSProvider()
    raise ValueError(f"Unknown TTS_PROVIDER: {settings.tts_provider}")
