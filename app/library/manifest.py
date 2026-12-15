"""Reads the curriculum corpus manifest (written by the WebSrapper project's `diksha_corpus.py`)
into typed entries, and derives the ids the retrieval layer uses.

Id conventions (same as the rest of this service, see CLAUDE.md / HANDOVER_STATUS.md):
  standard_id = "std-<N>-<board>"   e.g. "std-10-gseb"  (the schema has no separate board field)
  subject_id  = the manifest's subject slug, e.g. "mathematics", "physics"
  medium      = "gujarati" | "english" | "hindi"
The ERP's own class/subject ids differ; scripts/remap_placeholder_ids.py exists for mapping.
"""
import csv
import re
from dataclasses import dataclass
from pathlib import Path

DOC_TYPES = (
    "textbook",
    "lesson_plan",
    "lesson_plan_resource",
    "marking_scheme_rubric",
    "previous_board_exam_papers",
)


_DIGITS = "0-9૦-૯०-९"  # ASCII, Gujarati and Devanagari digits
_CHAPTER_PREFIX = re.compile(
    rf"^\s*(?:પ્રકરણ|chapter|ch\.?|unit|lesson|पाठ|अध्याय|इकाई)?\s*[{_DIGITS}]+\s*[-.:)]?\s*",
    re.IGNORECASE,
)


def clean_chapter_name(title: str) -> str:
    """Drops leading numbering such as "1- ", "Chapter 3: ", "પ્રકરણ 12. " or "પ્રકરણ ૩. "."""
    cleaned = _CHAPTER_PREFIX.sub("", title).strip()
    return cleaned or title.strip()


@dataclass(frozen=True)
class LibraryEntry:
    board: str
    medium: str
    standard: int
    stream: str
    subject: str
    textbook: str
    chapter_no: int | None
    chapter_title: str
    doc_type: str
    sha256: str
    pages: int
    has_text_layer: bool
    path: Path
    # OCR text the dataset already produced for scanned PDFs (WebSrapper `ocr_text/`), if any.
    ocr_text_path: Path | None = None

    @property
    def standard_id(self) -> str:
        return f"std-{self.standard}-{self.board}"

    @property
    def subject_id(self) -> str:
        return self.subject

    @property
    def chapter_name(self) -> str:
        """The chapter's name without its numbering ("પ્રકરણ 12. વિદ્યુત" -> "વિદ્યુત")."""
        return clean_chapter_name(self.chapter_title)

    @property
    def title(self) -> str:
        """Shown to students as the citation, so it names the book and the chapter."""
        book = re.sub(r"^\(NEW\)\s*", "", self.textbook).strip()
        return f"{book} — {self.chapter_name}" if self.chapter_name else book

    @property
    def filename(self) -> str:
        return self.path.name

    @property
    def storage_key(self) -> str:
        """Where the original PDF goes in object storage (R2): grouped like the manifest, with
        the hash prefix keeping names unique even when titles repeat."""
        return (
            f"library/pdf/{self.board}/{self.medium}/std-{self.standard:02d}/"
            f"{self.subject}/{self.sha256[:12]}-{self.path.name}"
        )


def _int(value: str | None) -> int | None:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def load_manifest(manifest_path: Path, root: Path) -> tuple[list[LibraryEntry], list[str]]:
    """Returns (entries, problems). `root` is the folder the manifest's relative local_path values
    are relative to (the WebSrapper project folder). Rows whose file is missing or whose fields
    are unusable are skipped and reported in `problems`; they never abort the load."""
    entries: list[LibraryEntry] = []
    problems: list[str] = []
    with manifest_path.open(encoding="utf-8-sig", newline="") as fh:
        for line_no, row in enumerate(csv.DictReader(fh), start=2):
            standard = _int((row.get("standard") or "").removeprefix("std-"))
            path = root / (row.get("local_path") or "").replace("\\", "/")
            if standard is None or not (1 <= standard <= 12):
                problems.append(f"line {line_no}: bad standard {row.get('standard')!r}")
                continue
            if not row.get("sha256") or not row.get("subject") or not row.get("board"):
                problems.append(f"line {line_no}: missing sha256/subject/board")
                continue
            if row.get("doc_type") not in DOC_TYPES:
                problems.append(f"line {line_no}: unknown doc_type {row.get('doc_type')!r}")
                continue
            if not path.is_file():
                problems.append(f"line {line_no}: file not found: {path}")
                continue
            ocr_rel = (row.get("ocr_text_path") or "").strip()
            ocr_path = root / ocr_rel.replace("\\", "/") if ocr_rel else None
            entries.append(
                LibraryEntry(
                    board=row["board"].lower(),
                    medium=row["medium"].lower(),
                    standard=standard,
                    stream=(row.get("stream") or "").lower(),
                    subject=row["subject"],
                    textbook=row.get("textbook") or "",
                    chapter_no=_int(row.get("chapter_no")),
                    chapter_title=row.get("chapter_title_original") or path.stem,
                    doc_type=row["doc_type"],
                    sha256=row["sha256"].lower(),
                    pages=_int(row.get("pages")) or 0,
                    has_text_layer=(row.get("has_text_layer") or "").lower() == "true",
                    path=path,
                    ocr_text_path=ocr_path if ocr_path and ocr_path.is_file() else None,
                )
            )
    return entries, problems


def parse_standards(spec: str | None) -> set[int] | None:
    """'1-10', '3,5,7' or '1-5,11' -> {numbers}. None/empty means no filter."""
    if not spec:
        return None
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        elif part:
            out.add(int(part))
    bad = {n for n in out if not 1 <= n <= 12}
    if bad:
        raise ValueError(f"standards must be between 1 and 12, got {sorted(bad)}")
    return out


def select(
    entries: list[LibraryEntry],
    *,
    boards: set[str] | None = None,
    mediums: set[str] | None = None,
    standards: set[int] | None = None,
    subjects: set[str] | None = None,
    doc_types: set[str] | None = None,
) -> list[LibraryEntry]:
    """Filters, then orders by standard, board, medium, subject, book and chapter, so a run with
    --limit or an interruption always covers the lowest standards first."""
    doc_types = doc_types if doc_types is not None else {"textbook"}
    kept = [
        e
        for e in entries
        if (boards is None or e.board in boards)
        and (mediums is None or e.medium in mediums)
        and (standards is None or e.standard in standards)
        and (subjects is None or e.subject in subjects)
        and e.doc_type in doc_types
    ]
    return sorted(
        kept,
        key=lambda e: (e.standard, e.board, e.medium, e.subject, e.textbook, e.chapter_no or 0, e.chapter_title),
    )
