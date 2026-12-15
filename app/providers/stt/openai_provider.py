from openai import AsyncOpenAI, BadRequestError

from app.config import settings
from app.providers.stt.base import STTProvider
from app.services.usage import record_stt

# OpenAI's transcription endpoint rejects some language codes (400 "Language 'gu' is not supported") although the
# Whisper model can still transcribe them when it detects the language itself. For these, no `language` is sent and a
# short prompt in the right script steers the model towards that language and its script.
_NO_LANGUAGE_PARAMETER = {"gu"}
_SCRIPT_PROMPTS = {"gu": "આ એક ગુજરાતી ભાષામાં વિદ્યાર્થીનો પ્રશ્ન છે."}


class OpenAIWhisperProvider(STTProvider):
    def __init__(self) -> None:
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)

    async def transcribe(self, audio_path: str, language_hint: str | None = None) -> str:
        return (await self.transcribe_with_language(audio_path, language_hint))[0]

    async def transcribe_with_language(self, audio_path: str, language_hint: str | None = None) -> tuple[str, str | None]:
        async def call(**extra):
            with open(audio_path, "rb") as audio_file:
                # verbose_json also returns the audio length, which is what Whisper is billed by.
                return await self.client.audio.transcriptions.create(
                    model="whisper-1", file=audio_file, response_format="verbose_json", **extra
                )

        extra: dict = {}
        if language_hint and language_hint not in _NO_LANGUAGE_PARAMETER:
            extra["language"] = language_hint
        if language_hint in _SCRIPT_PROMPTS:
            extra["prompt"] = _SCRIPT_PROMPTS[language_hint]
        try:
            response = await call(**extra)
        except BadRequestError as exc:
            if "language" not in extra or "language" not in str(exc).lower():
                raise
            extra.pop("language")  # a code the endpoint does not accept: let the model detect the language
            response = await call(**extra)
        record_stt("whisper-1", getattr(response, "duration", None))
        language = getattr(response, "language", None)
        return response.text, (str(language).lower() if language else None)
