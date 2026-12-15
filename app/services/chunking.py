import re

from app.config import settings


def chunk_text(text: str, chunk_size: int | None = None, overlap: int | None = None) -> list[str]:
    chunk_size = chunk_size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        chunks.append(text[start:end].strip())
        if end == length:
            break
        start = end - overlap
    return [chunk for chunk in chunks if chunk]


# --- boundary-aware chunking (used by the curriculum library loader) -------------------------------
# Sentence ends in English, Gujarati and Hindi text ("." "?" "!" and the Devanagari danda).
_SENTENCE_END = re.compile(r"(?<=[.!?।॥])\s+")
_PARAGRAPH = re.compile(r"\n\s*\n")


def _split_at_words(unit: str, size: int) -> list[str]:
    """A single over-long sentence is split at spaces, never inside a word."""
    out, current = [], ""
    for word in unit.split():
        if current and len(current) + 1 + len(word) > size:
            out.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        out.append(current)
    return out


def chunk_text_smart(text: str, chunk_size: int | None = None, overlap: int | None = None) -> list[str]:
    """Like chunk_text, but chunks start and end at sentence boundaries (or, for a very long
    sentence, at word boundaries) instead of cutting through the middle of words. Consecutive chunks
    share up to `overlap` characters made of whole sentences. PDF line wraps inside a paragraph are
    turned into spaces; blank lines still separate paragraphs."""
    size = chunk_size or settings.chunk_size
    overlap = settings.chunk_overlap if overlap is None else overlap
    text = text.replace("\x00", "").strip()
    if not text:
        return []

    units: list[str] = []
    for paragraph in _PARAGRAPH.split(text):
        paragraph = re.sub(r"\s*\n\s*", " ", paragraph).strip()
        for sentence in _SENTENCE_END.split(paragraph):
            sentence = sentence.strip()
            if not sentence:
                continue
            units.extend([sentence] if len(sentence) <= size else _split_at_words(sentence, size))

    chunks: list[str] = []
    current: list[str] = []
    for unit in units:
        if current and len(" ".join(current + [unit])) > size:
            chunks.append(" ".join(current))
            tail: list[str] = []
            for previous in reversed(current):
                if len(" ".join([previous] + tail)) > overlap:
                    break
                tail.insert(0, previous)
            current = tail if tail and len(" ".join(tail + [unit])) <= size else []
        current.append(unit)
    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if c]
