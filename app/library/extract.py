"""Page-by-page text extraction for library PDFs.

Each page uses the PDF's own text layer when it passes the quality check (library/quality.py),
and OCR otherwise -- so a mostly-digital book with a few scanned pages only pays for OCR on
those pages, and a Gujarati book with a broken legacy-font text layer is not trusted blindly.

Results are saved as one JSON "artifact" per source file (named by the file's sha256), which is
what makes the long OCR run resumable: a rerun skips every file that already has an artifact.
"""
import json
import os
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

from app.library.quality import MIN_CHARS, assess_page, expected_script

OCR_ZOOM = 2.2  # same render scale the rest of the service uses for OCR
ARTIFACT_VERSION = 1

# (PIL image, tesseract language string) -> text
OcrFn = Callable[[Any, str], str]


@dataclass
class PageText:
    number: int  # 1-based
    text: str
    method: str  # "text_layer" | "ocr" | "empty"
    reason: str  # why the text layer was not used ("ok" when it was)


@dataclass
class ExtractedDoc:
    sha256: str
    ocr_lang: str
    expected_script: str
    pages: list[PageText] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.pages if p.text.strip())

    def stats(self) -> dict[str, Any]:
        methods = Counter(p.method for p in self.pages)
        return {
            "pages": len(self.pages),
            "text_layer_pages": methods["text_layer"],
            "ocr_pages": methods["ocr"],
            "empty_pages": methods["empty"],
            "chars": sum(len(p.text.strip()) for p in self.pages),
            "ocr_reasons": dict(Counter(p.reason for p in self.pages if p.method != "text_layer")),
        }


def ocr_lang_for(subject: str, medium: str) -> str:
    from app.services.extraction import _determine_ocr_lang

    return _determine_ocr_lang(subject, medium)


def tesseract_ocr(image: Any, lang: str) -> str:
    import pytesseract

    from app.services.extraction import _TESSDATA_DIR

    return pytesseract.image_to_string(image, lang=lang, config=f"--tessdata-dir {_TESSDATA_DIR}")


def _render(page: "fitz.Page") -> Any:
    from PIL import Image

    pix = page.get_pixmap(matrix=fitz.Matrix(OCR_ZOOM, OCR_ZOOM))
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def _clean(text: str) -> str:
    # PostgreSQL text columns cannot hold NUL characters; some PDF text layers contain them.
    return text.replace("\x00", "").rstrip()


def extract_pdf(
    path: Path, subject: str, medium: str, *, sha256: str = "", ocr: OcrFn | None = None
) -> ExtractedDoc:
    expected = expected_script(subject, medium)
    lang = ocr_lang_for(subject, medium)
    ocr = ocr or tesseract_ocr
    doc = ExtractedDoc(sha256=sha256, ocr_lang=lang, expected_script=expected)
    with fitz.open(path) as pdf:
        for number, page in enumerate(pdf, start=1):
            text = _clean(page.get_text("text") or "")
            usable, reason = assess_page(text, expected)
            if usable:
                doc.pages.append(PageText(number, text, "text_layer", "ok"))
                continue
            ocr_text = _clean(ocr(_render(page), lang))
            method = "ocr" if len(ocr_text.strip()) >= MIN_CHARS else "empty"
            doc.pages.append(PageText(number, ocr_text if method == "ocr" else "", method, reason))
    return doc


def extract_from_sidecar(
    sidecar: Path, subject: str, medium: str, *, sha256: str = ""
) -> ExtractedDoc:
    """Builds the same ExtractedDoc from text the dataset already OCR'd (WebSrapper `ocr_text/`:
    UTF-8, pages separated by form feed). No rendering and no Tesseract, so a scanned book costs
    seconds instead of minutes. Pages that were already digital text were copied in by the dataset."""
    expected = expected_script(subject, medium)
    doc = ExtractedDoc(sha256=sha256, ocr_lang=ocr_lang_for(subject, medium), expected_script=expected)
    raw = sidecar.read_text(encoding="utf-8", errors="replace")
    for number, page_text in enumerate(raw.split(""), start=1):
        text = _clean(page_text)
        method = "ocr_sidecar" if len(text.strip()) >= MIN_CHARS else "empty"
        doc.pages.append(PageText(number, text if method == "ocr_sidecar" else "", method, "dataset_ocr"))
    return doc


# --- artifacts: one JSON file per source PDF, named by its sha256 ---------------------------


def artifact_path(workdir: Path, sha256: str) -> Path:
    return workdir / "text" / f"{sha256}.json"


def save_artifact(workdir: Path, doc: ExtractedDoc) -> Path:
    path = artifact_path(workdir, doc.sha256)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": ARTIFACT_VERSION,
        "sha256": doc.sha256,
        "ocr_lang": doc.ocr_lang,
        "expected_script": doc.expected_script,
        "pages": [asdict(p) for p in doc.pages],
    }
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)  # atomic: an interrupted run never leaves a half-written artifact
    return path


def load_artifact(workdir: Path, sha256: str) -> ExtractedDoc | None:
    path = artifact_path(workdir, sha256)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != ARTIFACT_VERSION:
        return None
    return ExtractedDoc(
        sha256=data["sha256"],
        ocr_lang=data["ocr_lang"],
        expected_script=data["expected_script"],
        pages=[PageText(p["number"], p["text"], p["method"], p["reason"]) for p in data["pages"]],
    )


def extract_to_artifact(job: tuple) -> dict[str, Any]:
    """Process-pool worker: (pdf path, subject, medium, sha256, workdir[, ocr sidecar path]) -> small
    summary. With a sidecar, the dataset's own OCR text is used instead of running OCR here.
    Never raises, so one bad PDF cannot stop a long run."""
    path, subject, medium, sha256, workdir, *rest = job
    sidecar = rest[0] if rest and rest[0] else ""
    # One OpenMP thread per Tesseract process: with several worker processes running, letting each
    # one spawn its own thread pool only oversubscribes the CPU.
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    try:
        if load_artifact(Path(workdir), sha256) is not None:
            return {"sha256": sha256, "path": path, "skipped": True}
        if sidecar:
            doc = extract_from_sidecar(Path(sidecar), subject, medium, sha256=sha256)
        else:
            doc = extract_pdf(Path(path), subject, medium, sha256=sha256)
        save_artifact(Path(workdir), doc)
        return {"sha256": sha256, "path": path, "skipped": False, **doc.stats()}
    except Exception as exc:  # noqa: BLE001 -- reported, not raised: see docstring
        return {"sha256": sha256, "path": path, "error": f"{type(exc).__name__}: {exc}"}
