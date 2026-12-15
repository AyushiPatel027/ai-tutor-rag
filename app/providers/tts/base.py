from abc import ABC, abstractmethod


class TTSProvider(ABC):
    @abstractmethod
    async def synthesize(self, text: str, output_path: str, medium: str = "english") -> str:
        """Synthesize speech audio for text, writing it to output_path. Returns output_path.

        medium selects a language-appropriate voice (see edge_tts_provider.py) -- answers are
        in Gujarati script for Gujarati-medium students (see app/services/language.py), so the
        voice must actually be a Gujarati one or it mispronounces/garbles the audio.
        """
