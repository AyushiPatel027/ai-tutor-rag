import asyncio

from faster_whisper import WhisperModel

from app.config import settings
from app.providers.stt.base import STTProvider


class FasterWhisperProvider(STTProvider):
    def __init__(self) -> None:
        self.model = WhisperModel(settings.faster_whisper_model, compute_type="int8")

    async def transcribe(self, audio_path: str, language_hint: str | None = None) -> str:
        loop = asyncio.get_running_loop()

        def _run() -> str:
            segments, _ = self.model.transcribe(audio_path, language=language_hint)
            return " ".join(segment.text.strip() for segment in segments)

        return await loop.run_in_executor(None, _run)
