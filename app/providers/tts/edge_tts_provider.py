import edge_tts

from app.config import settings
from app.providers.tts.base import TTSProvider

# Free Microsoft Edge neural voices, keyed by medium -- settings.edge_tts_voice remains the
# default/fallback for any medium not listed here (currently just "english").
MEDIUM_VOICES = {"gujarati": "gu-IN-DhwaniNeural"}


class EdgeTTSProvider(TTSProvider):
    async def synthesize(self, text: str, output_path: str, medium: str = "english") -> str:
        voice = MEDIUM_VOICES.get(medium, settings.edge_tts_voice)
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(output_path)
        return output_path
