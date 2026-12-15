from functools import lru_cache

from app.config import settings
from app.providers.stt.base import STTProvider


@lru_cache
def get_stt_provider() -> STTProvider:
    provider = settings.stt_provider.lower()
    if provider == "faster_whisper":
        from app.providers.stt.faster_whisper_provider import FasterWhisperProvider

        return FasterWhisperProvider()
    if provider == "openai":
        from app.providers.stt.openai_provider import OpenAIWhisperProvider

        return OpenAIWhisperProvider()
    raise ValueError(f"Unknown STT_PROVIDER: {settings.stt_provider}")
