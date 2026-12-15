"""Bulk-ingest scraped GCERT/GSEB textbook PDFs directly into the ai_tutor schema.

Bypasses the HTTP /ingest/file endpoint entirely (which would mean thousands of individual
authenticated multipart requests) and instead reuses the same extraction/chunking/embedding
services the API uses, writing straight to the database -- this is the bulk equivalent of
Gujarati-RAG's ocr_extract.py + build_index.py, but wired into this service's real schema so
ingested content is immediately queryable by the real /chat and /voice endpoints.

Two stages, both resumable independently (safe to Ctrl+C and rerun at any point):
  1. OCR extraction, parallelized across worker processes (OCR is CPU-bound and slow --
     mirrors Gujarati-RAG's ocr_extract.py worker-pool pattern). Results cache to
     --text-cache as JSONL; a rerun skips any relative_path already present.
  2. Chunk + embed + write to Postgres, sequentially (fast -- embeddings are the only
     network/GPU-bound step here, and DB writes need a single asyncio session anyway).
     Skips any (school_id, standard_id, subject_id, medium, source_filename) already in
     the documents table.

Usage (pilot -- Std 7, both mediums, eTextBook content only):
    python scripts/ingest_corpus.py \
        --source-root "D:/client/WebSrapper/downloads/GSEB" \
        --school-id school-demo \
        --standards 7 \
        --mediums Gujarati,English \
        --content-types eTextBook
"""
import argparse
import asyncio
import json
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slugify import slugify
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.base import AsyncSessionLocal
from app.db.models import Document, DocumentChunk
from app.providers.embeddings.factory import get_embeddings_provider
from app.providers.storage.factory import get_storage_provider
from app.services.chunking import chunk_text
from app.services.extraction import extract_text

OCR_WORKERS = 6  # leave a couple of cores free, matches Gujarati-RAG's ocr_extract.py

# Std_11/Std_12 use a stream subfolder (Science/Commerce/Arts) between class and subject --
# see the scraper's STREAM_GRADES; this mirrors its "Class_N" naming convention.
STREAM_GRADES = {"Class_11", "Class_12"}


def iter_source_pdfs(source_root: Path, standards: set[str], mediums: set[str], content_types: set[str]):
    for medium_dir in source_root.iterdir():
        if not medium_dir.is_dir() or medium_dir.name not in mediums:
            continue
        for class_dir in medium_dir.iterdir():
            if not class_dir.is_dir() or not class_dir.name.startswith("Class_"):
                continue
            grade_num = class_dir.name.removeprefix("Class_")
            if grade_num not in standards:
                continue

            # Class_11/Class_12 have an extra Stream folder; other grades go straight to Subject.
            subject_parents = (
                list(class_dir.iterdir()) if class_dir.name in STREAM_GRADES else [class_dir]
            )
            for subject_parent in subject_parents:
                if class_dir.name in STREAM_GRADES and not subject_parent.is_dir():
                    continue
                for subject_dir in subject_parent.iterdir() if subject_parent.is_dir() else []:
                    if not subject_dir.is_dir():
                        continue
                    for book_dir in subject_dir.iterdir():
                        if not book_dir.is_dir():
                            continue
                        for content_type_dir in book_dir.iterdir():
                            if not content_type_dir.is_dir() or content_type_dir.name not in content_types:
                                continue
                            for pdf_path in content_type_dir.glob("*.pdf"):
                                yield {
                                    "medium": medium_dir.name.lower(),
                                    "grade_num": grade_num,
                                    "subject": subject_dir.name,
                                    "book": book_dir.name,
                                    "content_type": content_type_dir.name,
                                    "path": pdf_path,
                                }


def _extract_worker(path_str: str, subject_id: str, medium: str) -> tuple[str, str]:
    """Runs in a worker process. Must be a module-level function to be picklable."""
    path = Path(path_str)
    text = extract_text(path.name, path.read_bytes(), medium=medium, subject_id=subject_id)
    return path_str, text


def load_text_cache(cache_path: Path) -> dict[str, str]:
    cache: dict[str, str] = {}
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    cache[row["path"]] = row["text"]
    return cache


def run_ocr_stage(items: list[dict], cache_path: Path) -> dict[str, str]:
    cache = load_text_cache(cache_path)
    todo = [item for item in items if str(item["path"]) not in cache]
    print(f"OCR stage: {len(todo)} files to extract (of {len(items)} total, {len(items) - len(todo)} already cached).", flush=True)
    if not todo:
        return cache

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as fh, ProcessPoolExecutor(max_workers=OCR_WORKERS) as pool:
        futures = {
            pool.submit(_extract_worker, str(item["path"]), slugify(item["subject"]), item["medium"]): item
            for item in todo
        }
        finished = 0
        for future in as_completed(futures):
            path_str, text = future.result()
            fh.write(json.dumps({"path": path_str, "text": text}, ensure_ascii=False) + "\n")
            fh.flush()
            cache[path_str] = text
            finished += 1
            print(f"  OCR {finished}/{len(todo)}: {len(text.strip())} chars <- {Path(path_str).name}", flush=True)
    return cache


async def already_ingested(db: AsyncSession, school_id, standard_id, subject_id, medium, source_filename) -> bool:
    stmt = select(Document.id).where(
        Document.school_id == school_id,
        Document.standard_id == standard_id,
        Document.subject_id == subject_id,
        Document.medium == medium,
        Document.source_filename == source_filename,
    )
    return (await db.execute(stmt)).scalar_one_or_none() is not None


async def ingest_one(db: AsyncSession, school_id: str, item: dict, source_root: Path, text: str, board: str = "") -> str:
    standard_id = f"std-{item['grade_num']}-{board}" if board else f"std-{item['grade_num']}"
    subject_id = slugify(item["subject"])
    medium = item["medium"]
    relative_path = str(item["path"].relative_to(source_root))
    title = f"{item['book']} - {item['path'].stem}"

    if await already_ingested(db, school_id, standard_id, subject_id, medium, relative_path):
        return "skipped (already ingested)"

    chunks = chunk_text(text)
    if not chunks:
        return "skipped (no extractable text)"

    embeddings = get_embeddings_provider()
    vectors = await embeddings.embed_documents(chunks)

    # Only actually upload when a remote provider (R2) is configured -- for local dev the
    # source PDF already lives on disk under source_root; copying it into storage_data/ too
    # would just duplicate several GB for no benefit. See app/providers/storage/.
    storage_key = None
    if settings.storage_provider.lower() != "local":
        storage_key = f"{school_id}/{standard_id}/{medium}/{subject_id}/{relative_path}"
        storage = get_storage_provider()
        await storage.upload(storage_key, item["path"].read_bytes(), content_type="application/pdf")

    document = Document(
        id=uuid.uuid4(),
        title=title,
        school_id=school_id,
        standard_id=standard_id,
        subject_id=subject_id,
        medium=medium,
        source_filename=relative_path,
        storage_key=storage_key,
    )
    db.add(document)
    await db.flush()

    for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
        db.add(
            DocumentChunk(
                id=uuid.uuid4(),
                document_id=document.id,
                school_id=school_id,
                standard_id=standard_id,
                subject_id=subject_id,
                medium=medium,
                chunk_index=index,
                content=chunk,
                embedding=vector,
            )
        )
    await db.commit()
    return f"ingested ({len(chunks)} chunks)"


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-root", required=True, help="Path to the scraped .../downloads/GSEB folder")
    parser.add_argument("--school-id", required=True, help="Placeholder tenant id until real backend-school IDs are wired in")
    parser.add_argument("--standards", required=True, help="Comma-separated grade numbers, e.g. '7' or '1,2,3'")
    parser.add_argument("--mediums", required=True, help="Comma-separated, e.g. 'Gujarati,English' (matches folder names)")
    parser.add_argument("--content-types", default="eTextBook", help="Comma-separated content-type folder names")
    parser.add_argument("--text-cache", default="scripts/.ocr_text_cache.jsonl", help="Resumable OCR output cache")
    parser.add_argument("--limit", type=int, default=0, help="Cap number of files processed (0 = no limit)")
    parser.add_argument("--board", default="", help="Suffix appended to standard_id, e.g. 'gseb' -> std-10-gseb, to keep boards from colliding")
    args = parser.parse_args()

    source_root = Path(args.source_root)
    standards = set(args.standards.split(","))
    mediums = set(args.mediums.split(","))
    content_types = set(args.content_types.split(","))

    items = list(iter_source_pdfs(source_root, standards, mediums, content_types))
    if args.limit:
        items = items[: args.limit]
    print(f"Found {len(items)} source PDFs to process.", flush=True)

    text_cache = run_ocr_stage(items, Path(args.text_cache))

    async with AsyncSessionLocal() as db:
        for i, item in enumerate(items, 1):
            text = text_cache.get(str(item["path"]), "")
            try:
                status = await ingest_one(db, args.school_id, item, source_root, text, board=args.board)
            except Exception as exc:  # noqa: BLE001 -- log and keep going, one bad file shouldn't kill the run
                status = f"ERROR: {exc}"
                await db.rollback()
            print(
                f"[{i}/{len(items)}] {item['medium']} std-{item['grade_num']} "
                f"{item['subject']} | {item['path'].name} -> {status}",
                flush=True,
            )

    print("Done.", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
