from abc import ABC, abstractmethod


class STTProvider(ABC):
    @abstractmethod
    async def transcribe(self, audio_path: str, language_hint: str | None = None) -> str:
        """Transcribe the audio file at audio_path to text.

        language_hint is an ISO 639-1 code (e.g. "gu", "en") derived from the student's
        medium -- both underlying providers use it to bias/constrain recognition rather than
        auto-detecting, which noticeably helps accuracy on Gujarati speech. Optional: passing
        None falls back to provider auto-detection.
        """

    async def transcribe_with_language(self, audio_path: str, language_hint: str | None = None) -> tuple[str, str | None]:
        """Like transcribe, also returning the language the recogniser says it heard (lower-case English name such as
        "gujarati"), or None when the provider cannot tell. Providers that can tell override this."""
        return await self.transcribe(audio_path, language_hint), None
