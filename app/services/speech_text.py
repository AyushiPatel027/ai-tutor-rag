"""Turns a Markdown answer into text that sounds right when read aloud.

The written answer keeps its formatting; only what is sent to text-to-speech is cleaned, otherwise the voice reads out
asterisks, hashes and table bars, and a long answer costs more and takes minutes to listen to.
"""
import re

_SENTENCE_END = ".!?।॥"  # includes the Devanagari danda (Hindi)
_TRAILING_OK = _SENTENCE_END + ":;,"


def prepare_for_speech(text: str, max_chars: int = 1500) -> str:
    t = text or ""
    t = re.sub(r"```.*?```", " ", t, flags=re.S)  # code blocks are not worth reading out
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)  # images
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)  # links: keep the words
    t = re.sub(r"^\s{0,3}#{1,6}\s*", "", t, flags=re.M)  # headings
    t = re.sub(r"^\s*(?:[-*+•]|\d+[.)])\s+", "", t, flags=re.M)  # bullets and numbering
    t = re.sub(r"(?<!\w)(\*\*|__)(.+?)\1(?!\w)", r"\2", t)  # bold
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", t)  # italics
    t = t.replace("|", " ")  # table bars
    t = re.sub(r"^\s*(?:[-=_*]{3,}\s*)+$", " ", t, flags=re.M)  # horizontal rules and table separator rows

    lines = []
    for line in (ln.strip() for ln in t.splitlines()):
        if not line:
            continue
        lines.append(line if line[-1] in _TRAILING_OK else line + ".")  # a pause between list items and headings
    spoken = re.sub(r"\s+", " ", " ".join(lines)).strip()

    if len(spoken) <= max_chars:
        return spoken
    cut = spoken[:max_chars]
    last_end = max(cut.rfind(ch) for ch in _SENTENCE_END)
    if last_end >= max_chars * 0.5:  # end on a full sentence when one is reasonably close
        return cut[: last_end + 1]
    return cut[: cut.rfind(" ")] if " " in cut else cut
