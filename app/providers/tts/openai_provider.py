from openai import AsyncOpenAI

from app.config import settings
from app.providers.tts.base import TTSProvider
from app.services.usage import record_tts


class OpenAITTSProvider(TTSProvider):
    def __init__(self) -> None:
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)

    async def synthesize(self, text: str, output_path: str, medium: str = "english") -> str:
        # OpenAI's tts-1 voices are multilingual (not per-language voices like edge-tts), so
        # medium doesn't change voice selection here -- kept as a parameter only to satisfy
        # the shared TTSProvider interface.
        async with self.client.audio.speech.with_streaming_response.create(
            model=settings.openai_tts_model,
            voice=settings.openai_tts_voice,
            input=text,
        ) as response:
            await response.stream_to_file(output_path)
        record_tts(settings.openai_tts_model, len(text))
        return output_path
