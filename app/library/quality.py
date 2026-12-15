"""Is a page's extracted text usable? Decides, per page, between the PDF's own text layer and OCR.

Two failure modes matter for Gujarati/Hindi books:
  * no text layer at all (scans)                       -> too few characters
  * a text layer that is wrong: older Indian-language PDFs embed legacy fonts, so the
    "text" comes out as Latin letters/symbols or private-use characters instead of Gujarati
    or Devanagari                                      -> wrong script / bad encoding
Both are sent to OCR. A page is only trusted when it passes.
"""
import re

MIN_CHARS = 20
# Share of letters that must be in the expected script, judged only once there are enough
# letters to judge (a maths page with a few Latin variables should not be rejected).
MIN_SCRIPT_SHARE = 0.25
MIN_LETTERS_TO_JUDGE = 30
MAX_BAD_CHAR_SHARE = 0.03

# U+FFFD (replacement character) and the Unicode private-use block.
_BAD_CHARS = re.compile("[�-]")

_RANGES = {"gujarati": (0x0A80, 0x0AFF), "devanagari": (0x0900, 0x097F)}


def expected_script(subject: str, medium: str) -> str:
    """The script a book's text is written in. Subject wins over medium: an English-subject
    book in a Gujarati-medium school is Latin, and a Gujarati-subject book in an English-medium
    school is Gujarati (see _OCR_LANG_BY_SUBJECT in services/extraction.py)."""
    subject = subject.lower()
    if subject == "english":
        return "latin"
    if subject == "gujarati":
        return "gujarati"
    if subject in ("hindi", "sanskrit"):
        return "devanagari"
    return {"gujarati": "gujarati", "hindi": "devanagari"}.get(medium.lower(), "latin")


def script_letters(text: str) -> dict[str, int]:
    counts = {"gujarati": 0, "devanagari": 0, "latin": 0, "other": 0}
    for ch in text:
        if not ch.isalpha():
            continue
        o = ord(ch)
        if ch.isascii():
            counts["latin"] += 1
        elif _RANGES["gujarati"][0] <= o <= _RANGES["gujarati"][1]:
            counts["gujarati"] += 1
        elif _RANGES["devanagari"][0] <= o <= _RANGES["devanagari"][1]:
            counts["devanagari"] += 1
        else:
            counts["other"] += 1
    return counts


def assess_page(text: str, expected: str) -> tuple[bool, str]:
    """(usable, reason). reason is 'ok', 'no_text', 'wrong_script' or 'bad_encoding'."""
    stripped = text.strip()
    if len(stripped) < MIN_CHARS:
        return False, "no_text"
    if len(_BAD_CHARS.findall(stripped)) / len(stripped) > MAX_BAD_CHAR_SHARE:
        return False, "bad_encoding"
    if expected != "latin":
        counts = script_letters(stripped)
        letters = sum(counts.values())
        if letters >= MIN_LETTERS_TO_JUDGE and counts[expected] / letters < MIN_SCRIPT_SHARE:
            return False, "wrong_script"
    return True, "ok"
