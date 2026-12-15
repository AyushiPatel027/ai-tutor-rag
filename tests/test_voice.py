"""Voice questions: what is spoken, and how the endpoint behaves when things go wrong. No audio, model or database."""
import base64

import pytest
from fastapi.testclient import TestClient

from app.api.deps import CurrentUser, get_current_user
from app.api.routes import voice as voice_route
from app.config import settings
from app.db.base import get_db
from app.main import app
from app.services.speech_text import prepare_for_speech

AUDIO = b"RIFF" + b"\x00" * 4000  # a plausible-sized recording


# ---- what is read aloud -------------------------------------------------------------------------------------------


def test_markdown_is_removed_so_the_voice_does_not_read_symbols():
    md = "## Balanced equations\n\n**Rule:** atoms are *conserved*.\n\n- Count atoms\n- Add coefficients\n\n`H2 + O2` becomes water."
    spoken = prepare_for_speech(md)
    assert not any(ch in spoken for ch in "#*`-|")
    assert "Balanced equations." in spoken and "atoms are conserved" in spoken and "Count atoms." in spoken


def test_links_keep_their_words_and_tables_lose_their_bars():
    spoken = prepare_for_speech("See [the chapter](https://x.example/a) now.\n| a | b |\n|---|---|\n| 1 | 2 |")
    assert "the chapter" in spoken and "https" not in spoken and "|" not in spoken and "---" not in spoken


def test_long_answers_are_cut_at_a_full_sentence():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    spoken = prepare_for_speech(text, max_chars=300)
    assert len(spoken) <= 300 and spoken.endswith("here.") and spoken.count("Sentence") >= 5


def test_hindi_sentence_end_and_gujarati_text_survive():
    spoken = prepare_for_speech("**यह पहला वाक्य है।** यह दूसरा है। સંતુલિત સમીકરણ શું છે?", max_chars=40)
    assert spoken.endswith("।") and "**" not in spoken
    assert "સંતુલિત" in prepare_for_speech("સંતુલિત સમીકરણ શું છે?")


def test_empty_and_snake_case_inputs_are_safe():
    assert prepare_for_speech("") == "" and prepare_for_speech("  \n ") == ""
    assert "snake_case_name" in prepare_for_speech("The variable snake_case_name is set.")


# ---- the endpoint ---------------------------------------------------------------------------------------------------


class _STT:
    def __init__(self, text="What is a balanced chemical equation?", fail=False):
        self.text, self.fail, self.hint = text, fail, None

    async def transcribe(self, path, language_hint=None):
        self.hint = language_hint
        if self.fail:
            raise RuntimeError("provider down")
        return self.text


class _TTS:
    def __init__(self, fail=False):
        self.fail, self.spoken = fail, None

    async def synthesize(self, text, output_path, medium="english"):
        self.spoken = text
        if self.fail:
            raise RuntimeError("tts down")
        with open(output_path, "wb") as fh:
            fh.write(b"MP3DATA")
        return output_path


@pytest.fixture
def voice(monkeypatch):
    state = {"asked": [], "stt": _STT(), "tts": _TTS()}

    async def fake_ask(**kwargs):
        state["asked"].append(kwargs)
        return {"session_id": "sess-1", "answer": "## Answer\n**Balanced** means equal atoms.", "grounded": True,
                "citations": [{"chunk_id": "c1", "content": "x", "document_title": "Science — Chemical reactions"}]}

    monkeypatch.setattr(voice_route, "ask_question", fake_ask)
    monkeypatch.setattr(voice_route, "get_stt_provider", lambda: state["stt"])
    monkeypatch.setattr(voice_route, "get_tts_provider", lambda: state["tts"])

    async def no_db():
        yield None

    app.dependency_overrides[get_current_user] = lambda: CurrentUser(student_id="stu-1", role="student", school_id="school-a")
    app.dependency_overrides[get_db] = no_db
    yield TestClient(app), state
    app.dependency_overrides.clear()


def _post(client, audio=AUDIO, **fields):
    data = {"standard_id": "std-10-cbse", "subject_id": "science", "medium": "english", **fields}
    return client.post("/voice", data=data, files={"audio": ("question.wav", audio, "audio/wav")})


def test_a_voice_question_is_transcribed_answered_and_spoken(voice):
    client, state = voice
    r = _post(client)
    assert r.status_code == 200
    body = r.json()
    assert body["transcript"] == "What is a balanced chemical equation?" and body["session_id"] == "sess-1"
    assert body["answer"].startswith("## Answer")  # the written answer keeps its Markdown
    assert base64.b64decode(body["audio_base64"]) == b"MP3DATA"
    assert "#" not in state["tts"].spoken and "*" not in state["tts"].spoken  # the spoken one does not
    assert state["asked"][0]["question"] == "What is a balanced chemical equation?" and state["asked"][0]["medium"] == "english"


def test_the_reply_is_spoken_in_the_answer_language(voice, monkeypatch):
    client, state = voice
    seen = {}
    orig = state["tts"].synthesize

    async def spy(text, output_path, medium="english"):
        seen["medium"] = medium
        return await orig(text, output_path, medium)

    state["tts"].synthesize = spy
    monkeypatch.setattr(voice_route, "ask_question", lambda **kw: _answer(language="gu"))
    _post(client, medium="english")
    assert seen["medium"] == "gujarati"


async def _answer(**extra):
    return {"session_id": "sess-1", "answer": "ok answer here", "grounded": True, "citations": [], **extra}


def test_an_unknown_language_is_refused(voice):
    client, state = voice
    assert _post(client, language="fr").status_code == 422 and state["asked"] == []


def test_nothing_audible_gives_a_friendly_422_and_no_model_call(voice):
    client, state = voice
    state["stt"].text = "  "
    r = _post(client)
    assert r.status_code == 422 and "could not hear" in r.json()["detail"].lower() and state["asked"] == []


def test_an_empty_or_tiny_recording_is_refused(voice):
    client, state = voice
    assert _post(client, audio=b"x" * 10).status_code == 422 and state["asked"] == []


def test_an_oversized_recording_is_refused(voice, monkeypatch):
    client, state = voice
    monkeypatch.setattr(settings, "voice_max_audio_bytes", 5000)
    r = _post(client, audio=b"x" * 6000)
    assert r.status_code == 413 and state["asked"] == []


def test_speech_recognition_outage_is_a_502_with_advice_to_type(voice):
    client, state = voice
    state["stt"].fail = True
    r = _post(client)
    assert r.status_code == 502 and "type" in r.json()["detail"].lower()


def test_if_speech_output_fails_the_student_still_gets_the_text_answer(voice):
    client, state = voice
    state["tts"].fail = True
    r = _post(client)
    assert r.status_code == 200 and r.json()["audio_base64"] == "" and r.json()["answer"]


def test_the_exchange_is_costed_under_one_voice_feature(voice, monkeypatch):
    from app.services import usage

    client, state = voice
    seen = {}

    class ScopedSTT(_STT):
        async def transcribe(self, path, language_hint=None):
            seen["stt"] = usage.current_scope()
            return await super().transcribe(path, language_hint)

    state["stt"] = ScopedSTT()
    _post(client)
    assert seen["stt"]["feature"] == "voice" and seen["stt"]["school_id"] == "school-a"


# ---- OpenAI speech recognition and the language hint ----------------------------------------------------------------


class _FakeTranscriptions:
    def __init__(self, reject_language=False):
        self.calls, self.reject_language = [], reject_language

    async def create(self, **kwargs):
        from types import SimpleNamespace

        self.calls.append({k: v for k, v in kwargs.items() if k != "file"})
        if self.reject_language and "language" in kwargs:
            from openai import BadRequestError
            import httpx

            response = httpx.Response(400, request=httpx.Request("POST", "https://x.example"))
            raise BadRequestError("Language 'xx' is not supported.", response=response, body={"error": {"param": "language"}})
        return SimpleNamespace(text="heard", duration=3.0)


def _whisper(monkeypatch, fake):
    from types import SimpleNamespace

    from app.providers.stt.openai_provider import OpenAIWhisperProvider

    monkeypatch.setattr(settings, "openai_api_key", "sk-test")
    provider = OpenAIWhisperProvider()
    provider.client = SimpleNamespace(audio=SimpleNamespace(transcriptions=fake))
    return provider


async def test_gujarati_sends_no_language_code_but_a_gujarati_prompt(monkeypatch, tmp_path):
    fake = _FakeTranscriptions()
    path = tmp_path / "a.wav"
    path.write_bytes(AUDIO)
    assert await _whisper(monkeypatch, fake).transcribe(str(path), language_hint="gu") == "heard"
    assert "language" not in fake.calls[0] and "ગુજરાતી" in fake.calls[0]["prompt"]


async def test_supported_languages_still_send_their_code(monkeypatch, tmp_path):
    fake = _FakeTranscriptions()
    path = tmp_path / "a.wav"
    path.write_bytes(AUDIO)
    await _whisper(monkeypatch, fake).transcribe(str(path), language_hint="hi")
    assert fake.calls[0]["language"] == "hi" and "prompt" not in fake.calls[0]


async def test_a_language_the_api_rejects_is_retried_without_it(monkeypatch, tmp_path):
    fake = _FakeTranscriptions(reject_language=True)
    path = tmp_path / "a.wav"
    path.write_bytes(AUDIO)
    assert await _whisper(monkeypatch, fake).transcribe(str(path), language_hint="xx") == "heard"
    assert len(fake.calls) == 2 and "language" in fake.calls[0] and "language" not in fake.calls[1]


# ---- which language was spoken ------------------------------------------------------------------------------------


class _TwoPassSTT:
    def __init__(self, free, nudged, heard="gujarati"):
        self.free, self.nudged, self.heard, self.hints = free, nudged, heard, []

    async def transcribe(self, path, language_hint=None):
        self.hints.append(language_hint)
        return self.nudged if language_hint == "gu" else self.free

    async def transcribe_with_language(self, path, language_hint=None):
        return await self.transcribe(path, language_hint), self.heard


async def _heard(stt):
    from app.services.speech_language import transcribe_question

    return await transcribe_question(stt, "x.wav")


async def test_english_and_gujarati_script_need_only_one_pass():
    for text in ("What is an acid?", "સંતુલિત સમીકરણ એટલે શું?"):
        stt = _TwoPassSTT(text, "ignored")
        assert await _heard(stt) == text and stt.hints == [None]


async def test_gujarati_heard_as_hindi_is_recovered():
    stt = _TwoPassSTT("संतुलित समीकरण इतलेशु", "સંતુલિત સમીકરણ એટલે શું", heard="gujarati")
    assert await _heard(stt) == "સંતુલિત સમીકરણ એટલે શું" and stt.hints == [None, "gu"]


async def test_real_hindi_stays_hindi():
    stt = _TwoPassSTT("ओम का नियम क्या है", "ઓમ કા નીયમ ક્યા હઈ", heard="hindi")
    assert await _heard(stt) == "ओम का नियम क्या है"


async def test_if_the_second_pass_fails_the_first_transcript_is_used():
    class Broken(_TwoPassSTT):
        async def transcribe_with_language(self, path, language_hint=None):
            raise RuntimeError("down")

    assert await _heard(Broken("ओम का नियम क्या है", "x")) == "ओम का नियम क्या है"


async def test_a_chosen_language_is_used_directly_with_no_second_pass():
    from app.services.speech_language import transcribe_question

    for code in ("en", "hi", "gu"):
        stt = _TwoPassSTT("ओम का नियम", "other")
        await transcribe_question(stt, "x.wav", code)
        assert stt.hints == [code]  # one call, told the language


def test_the_chosen_language_reaches_recognition_and_the_answer(voice):
    client, state = voice
    _post(client, language="gu")
    assert state["stt"].hint == "gu" and state["asked"][0]["language"] == "gu"
