"""Speech to text for a school where students may speak English, Hindi or Gujarati whatever the medium.

Whisper handles English well, but writes Gujarati speech out as Hindi (Devanagari) when it is left to detect the
language. So the recording is first transcribed with no language assumed; only when that comes out in Devanagari is it
transcribed again with a nudge towards Gujarati script. The nudged pass reports the language it actually recognised:
"gujarati" means it was Gujarati speech (use that transcript); "hindi" means it was Hindi speech that merely got
written in Gujarati letters (keep the first transcript). English and Gujarati-script results need only one pass.
"""
import logging

from app.providers.stt.base import STTProvider
from app.services.language import script_language

log = logging.getLogger("ai_tutor.voice")


async def transcribe_question(stt: STTProvider, audio_path: str, language: str | None = None) -> str:
    """language: what the student said they are speaking ("en", "hi" or "gu"); when given, recognition is told so
    and no guessing or second pass is needed. Otherwise the language is detected as described above."""
    if language in ("en", "hi", "gu"):
        return ((await stt.transcribe(audio_path, language_hint=language)) or "").strip()
    first = ((await stt.transcribe(audio_path, language_hint=None)) or "").strip()
    if script_language(first) != "hi":
        return first
    try:
        second, heard = await stt.transcribe_with_language(audio_path, language_hint="gu")
    except Exception as exc:  # noqa: BLE001 - the second opinion is optional; the first transcript still works
        log.warning("Gujarati check failed: %s: %s", type(exc).__name__, exc)
        return first
    second = (second or "").strip()
    if heard == "gujarati" and script_language(second) == "gu":
        return second
    return first
