"""Detects Romanized/code-mixed input and normalizes it to the medium's native script.

Handles the "WhatsApp-style typing" case: a Gujarati-medium student typing their question
in Latin letters (or English words mixed in) still needs to (a) retrieve against Gujarati-
script textbook content, and (b) get answered in Gujarati script (per product decision --
see HANDOVER_RAG_AGENT.md). Neither works off the raw Latin-script input directly, so this
runs before retrieval/caching and produces the string actually used as the retrieval query
and the cache key.
"""
import re

from app.providers.llm.base import LLMProvider

# Answer/output languages the service supports, with the wording used in model instructions.
LANGUAGE_NAMES = {
    "en": "English",
    "gu": "Gujarati (written in Gujarati script)",
    "hi": "Hindi (written in Devanagari script)",
}
_MEDIUM_DEFAULT_LANGUAGE = {"gujarati": "gu", "hindi": "hi"}


def resolve_language(medium: str, language: str | None, question: str | None = None) -> str:
    """The language an answer should be written in: the caller's explicit choice, otherwise the
    language the student wrote or spoke in (Gujarati or Devanagari script), otherwise the medium's
    own language (a Gujarati-medium student typing Roman letters still gets Gujarati).

    The medium only decides which textbooks are searched; every medium supports all three languages.
    """
    if language is not None:
        if language not in LANGUAGE_NAMES:
            raise ValueError(f"Unsupported language '{language}'")
        return language
    return script_language(question or "") or _MEDIUM_DEFAULT_LANGUAGE.get(medium.lower(), "en")


def script_language(text: str) -> str | None:
    """'gu' or 'hi' when most of the letters are in that script, else None (Latin letters or no letters)."""
    letters = _LETTER_RE.findall(text)
    if not letters:
        return None
    if len(_GUJARATI_RE.findall(text)) >= len(letters) / 2:
        return "gu"
    if len(_DEVANAGARI_RE.findall(text)) >= len(letters) / 2:
        return "hi"
    return None

# Gujarati Unicode block: U+0A80-U+0AFF.
_GUJARATI_RE = re.compile(r"[઀-૿]")
_DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
_LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)


def is_native_script(text: str, medium: str) -> bool:
    """True if `text` already looks like it's written in the medium's own script."""
    if medium != "gujarati":
        # English medium: no transliteration step needed regardless of what's typed.
        return True
    letters = _LETTER_RE.findall(text)
    if not letters:
        return True  # no alphabetic content (pure numbers/symbols) -- nothing to normalize
    # Majority Gujarati (or Hindi) script text is treated as already-native even if a few English words
    # (e.g. subject/technical terms) are mixed in; Hindi is left alone, not rewritten into Gujarati.
    return script_language(text) is not None


_TARGET_NAMES = {"en": "English", "gu": "Gujarati script", "hi": "Hindi (Devanagari script)"}


def retrieval_language(question: str, medium: str) -> str | None:
    """The language the question must be rewritten into to search this medium's textbooks, or None if it can stay.

    Gujarati medium: anything that is not already Gujarati (Roman-letter Gujarati, English, Hindi) becomes Gujarati.
    English and Hindi medium: only a question in another Indian script is translated (English/Hindi are left alone).
    """
    own = _MEDIUM_DEFAULT_LANGUAGE.get(medium.lower(), "en")
    written = script_language(question)
    if own == "gu":
        if not _LETTER_RE.findall(question) or written == "gu":
            return None  # nothing to translate, or already Gujarati
        return "gu"
    if written in ("gu", "hi") and written != own:
        return own
    return None


async def normalize_question(question: str, medium: str, llm: LLMProvider) -> str:
    """Returns the question rewritten for searching the medium's textbooks if needed, else unchanged.

    The medium only picks the textbooks; students may ask in any of English, Hindi and Gujarati. A question in a
    different language from the books is translated once (a short LLM call) for retrieval and the cache key; the
    answer is still written in the language the student asked in. Same-language input costs nothing extra.
    """
    target = retrieval_language(question, medium)
    if target is None:
        return question.strip()

    prompt = (
        f"Rewrite the following student question in {_TARGET_NAMES[target]}. "
        "It may be in another language, typed in English/Roman letters (WhatsApp-style) or mix English words "
        "in. Preserve the exact meaning and intent -- do not answer it, only transliterate/"
        "translate it. Keep any proper nouns or subject-specific technical terms recognizable. "
        "Reply with ONLY the rewritten question, nothing else.\n\n"
        f"Student question: {question}"
    )
    rewritten = await llm.generate(
        f"You translate short student questions into {_TARGET_NAMES[target]}.",
        [{"role": "user", "content": prompt}],
    )
    return rewritten.strip() or question.strip()
