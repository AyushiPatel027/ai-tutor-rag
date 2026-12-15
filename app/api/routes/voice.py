import base64
import logging
import tempfile
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import CurrentUser, get_current_user
from app.config import settings
from app.db.base import get_db
from app.providers.stt.factory import get_stt_provider
from app.providers.tts.factory import get_tts_provider
from app.schemas.voice import VoiceChatResponse
from app.services.chat_service import ask_question
from app.services.speech_language import transcribe_question
from app.services.speech_text import prepare_for_speech
from app.services.usage import usage_scope

log = logging.getLogger("ai_tutor.voice")
router = APIRouter()

# The medium decides which textbooks are searched, not which language the student speaks: every medium supports
# English, Hindi and Gujarati questions, so the language is detected from the recording (services/speech_language.py).
# The reply is spoken in the language of the answer, with a matching voice.
_SPOKEN_VOICE = {"en": "english", "gu": "gujarati", "hi": "hindi"}
_MIN_AUDIO_BYTES = 1000  # anything smaller is silence or a failed recording, not a question


@router.post("/voice", response_model=VoiceChatResponse)
async def voice_chat(
    standard_id: str = Form(...),
    subject_id: str | None = Form(None),
    medium: str = Form(...),
    session_id: uuid.UUID | None = Form(None),
    language: str | None = Form(None),
    audio: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
) -> VoiceChatResponse:
    if language is not None and language not in _SPOKEN_VOICE:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail="language must be en, gu or hi")
    if not user.school_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Token missing school context"
        )

    # Read at most one byte over the limit: a huge upload is refused without being held in memory.
    data = await audio.read(settings.voice_max_audio_bytes + 1)
    if len(data) > settings.voice_max_audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Recording is too large (limit {settings.voice_max_audio_bytes // (1024 * 1024)} MB).",
        )
    if len(data) < _MIN_AUDIO_BYTES:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="The recording is empty. Please try again.")

    # One scope for the whole exchange, so speech-to-text and text-to-speech are costed with the question.
    with usage_scope(feature="voice", portal="student", school_id=user.school_id):
        suffix = Path(audio.filename or "audio.wav").suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as in_file:
            in_file.write(data)
            in_path = in_file.name
        try:
            stt = get_stt_provider()
            transcript = await transcribe_question(stt, in_path, language)
        except Exception as exc:  # noqa: BLE001 - the provider is an external service
            log.warning("speech-to-text failed: %s: %s", type(exc).__name__, exc)
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, detail="Speech recognition is not available right now. Please type your question.") from exc
        finally:
            Path(in_path).unlink(missing_ok=True)

        if len(transcript) < 2:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="I could not hear a question in that recording. Please try again, closer to the microphone.",
            )

        result = await ask_question(
            db=db,
            school_id=user.school_id,
            student_id=user.student_id,
            standard_id=standard_id,
            subject_id=subject_id,
            medium=medium,
            question=transcript[:2000],  # the chat endpoint's own limit
            session_id=session_id,
            language=language,
        )

        # Speak a cleaned, length-capped version; the written answer stays complete. If speech fails the student
        # still gets the text answer (an empty audio_base64), rather than losing the whole reply.
        audio_b64 = ""
        spoken = prepare_for_speech(result["answer"], settings.voice_max_spoken_chars)
        if spoken:
            out_path = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False).name
            try:
                await get_tts_provider().synthesize(spoken, out_path, medium=_SPOKEN_VOICE.get(result.get("language"), medium))
                audio_b64 = base64.b64encode(Path(out_path).read_bytes()).decode("ascii")
            except Exception as exc:  # noqa: BLE001
                log.warning("text-to-speech failed: %s: %s", type(exc).__name__, exc)
            finally:
                Path(out_path).unlink(missing_ok=True)

    return VoiceChatResponse(
        session_id=result["session_id"],
        transcript=transcript,
        answer=result["answer"],
        citations=result["citations"],
        audio_base64=audio_b64,
    )
