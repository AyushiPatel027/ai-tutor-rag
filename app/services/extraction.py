import io
import os
import shutil

import fitz  # PyMuPDF
import pytesseract
from docx import Document as DocxDocument
from PIL import Image
from pypdf import PdfReader

# Trained data bundled in this repo (see HANDOVER_RAG_AGENT.md) -- ported from the
# Gujarati-RAG reference project rather than relying on a system-wide tessdata install, so
# this works the same on any machine without extra setup beyond the tesseract binary itself.
_TESSDATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "tessdata")

# The tesseract binary itself still has to be separately installed (it's a system package,
# not pip-installable -- pytesseract is just a thin wrapper around the CLI). Common Windows
# install location checked explicitly since it's frequently not on PATH; falls back to
# whatever `shutil.which` finds, and finally to plain "tesseract" (works if it IS on PATH).
_WINDOWS_DEFAULT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(_WINDOWS_DEFAULT):
    pytesseract.pytesseract.tesseract_cmd = _WINDOWS_DEFAULT
elif shutil.which("tesseract"):
    pytesseract.pytesseract.tesseract_cmd = shutil.which("tesseract")
_OCR_ZOOM = 2.2
_MIN_TEXT_LAYER_CHARS_PER_PAGE = 20  # below this, assume the page is a scan, not real text

# Keyed by subject_id slug, NOT medium -- a Gujarati/Hindi *language-subject* textbook is
# written in that script regardless of the school's overall medium of instruction (e.g.
# GSEB "English medium" schools still teach a Gujarati-script "Gujarati" second-language
# textbook; scoping OCR language by medium alone silently mis-OCR'd these as English and
# produced garbled mojibake -- caught via scripts/smoke_test_no_llm.py before the full pilot
# ingestion ran on real subject content, only 2-3 files affected).
# "sanskrit"/"urdu" are approximated onto the closest bundled script (Devanagari for
# Sanskrit) since no dedicated trained data for them is bundled yet -- see
# HANDOVER_RAG_AGENT.md review items; OCR quality for those two subjects is unverified.
_OCR_LANG_BY_SUBJECT = {
    "gujarati": "guj+eng",
    "hindi": "hin+eng",
    "sanskrit": "hin+eng",
}


def _determine_ocr_lang(subject_id: str, medium: str) -> str:
    lang = _OCR_LANG_BY_SUBJECT.get((subject_id or "").lower())
    if lang:
        return lang
    if medium == "gujarati":
        return "guj+eng"
    if medium == "hindi":
        return "hin+eng"  # Hindi-medium books are Devanagari throughout (not just Hindi-subject ones)
    return "eng"


def _ocr_pdf(content: bytes, subject_id: str, medium: str) -> str:
    lang = _determine_ocr_lang(subject_id, medium)
    tess_config = f"--tessdata-dir {_TESSDATA_DIR}"
    doc = fitz.open(stream=content, filetype="pdf")
    pages_text = []
    for page in doc:
        pix = page.get_pixmap(matrix=fitz.Matrix(_OCR_ZOOM, _OCR_ZOOM))
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        pages_text.append(pytesseract.image_to_string(image, lang=lang, config=tess_config))
    doc.close()
    return "\n".join(pages_text)


def extract_text(filename: str, content: bytes, medium: str = "english", subject_id: str = "") -> str:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        # Most of our real-world source PDFs (scanned GCERT/GSEB textbooks) have no text
        # layer at all -- pypdf returns near-empty per page. OCR is the fallback, not the
        # primary path, since it's ~100x slower; only pay that cost when actually needed.
        if len(text.strip()) < _MIN_TEXT_LAYER_CHARS_PER_PAGE * max(len(reader.pages), 1):
            text = _ocr_pdf(content, subject_id, medium)
        return text
    if lower.endswith(".docx"):
        document = DocxDocument(io.BytesIO(content))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)
    return content.decode("utf-8", errors="ignore")
