from app.schemas.chat import Citation
from pydantic import BaseModel


class VoiceChatResponse(BaseModel):
    session_id: str
    transcript: str
    answer: str
    citations: list[Citation]
    audio_base64: str
