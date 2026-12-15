"""Load the curriculum library (the cleaned WebSrapper corpus) into the AI Tutor.

Four steps. Each is resumable, and safe to Ctrl+C and rerun:

  plan     what would be processed, how many pages, a rough OCR time estimate. Changes nothing.
  extract  read every PDF page by page (text layer where trustworthy, OCR where not) and save
           the text to --workdir. Slow for scanned Gujarati books; run it in the background.
  load     chunk, embed and write the extracted text to the database (and, with --upload-pdfs,
           copy the original PDFs to the configured storage, i.e. Cloudflare R2).
  status   what is in the database now.

Typical order, lowest standards first:
    python scripts/library_load.py plan    --standards 1-10
    python scripts/library_load.py extract --standards 1-10 --workers 3
    python scripts/library_load.py load    --standards 1-10 --upload-pdfs
    python scripts/library_load.py status

The library is loaded once under a shared tenant (LIBRARY_SCHOOL_ID, default "__library__") and
is visible to every school. Use --school-id to load into one school instead.

Never mix embedding models in one tenant: `load` refuses to if the stored vectors came from a
different model than the active EMBEDDINGS_PROVIDER. See CLAUDE.md on EMBEDDING_DIM.
"""
import argparse
import asyncio
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.library.extract import artifact_path, extract_to_artifact, load_artifact  # noqa: E402
from app.library.manifest import DOC_TYPES, load_manifest, parse_standards, select  # noqa: E402

DEFAULT_MANIFEST = "D:/client/WebSrapper/rag_corpus/corpus_manifest.csv"
DEFAULT_ROOT = "D:/client/WebSrapper"
# Measured 2026-10-02 on a 4-core laptop (i5-8250U), Gujarati textbook pages: one worker does about
# 7 pages/min, three to four workers about 17 pages/min in total (Tesseract scales poorly past 3).
# A server with more cores will do better; re-measure there.
OCR_PAGES_PER_MINUTE_PER_WORKER = 5.7  # at 3 workers: 17 pages/min


def _csv_set(value: str | None, lower: bool = True) -> set[str] | None:
    if not value:
        return None
    return {v.strip().lower() if lower else v.strip() for v in value.split(",") if v.strip()}


def _selected(args):
    entries, problems = load_manifest(Path(args.manifest), Path(args.root))
    doc_types = _csv_set(args.doc_types) or {"textbook"}
    unknown = doc_types - set(DOC_TYPES)
    if unknown:
        sys.exit(f"unknown --doc-types {sorted(unknown)}; choose from {', '.join(DOC_TYPES)}")
    chosen = select(
        entries,
        boards=_csv_set(args.boards),
        mediums=_csv_set(args.mediums),
        standards=parse_standards(args.standards),
        subjects=_csv_set(args.subjects),
        doc_types=doc_types,
    )
    if args.limit:
        chosen = chosen[: args.limit]
    if problems:
        print(f"note: {len(problems)} manifest rows skipped (first: {problems[0]})", flush=True)
    return chosen


# --- plan ------------------------------------------------------------------------------------


def cmd_plan(args) -> None:
    chosen = _selected(args)
    workdir = Path(args.workdir)
    todo = [e for e in chosen if not artifact_path(workdir, e.sha256).is_file()]
    pages = sum(e.pages for e in chosen)
    ocr_pages = sum(e.pages for e in todo if not e.has_text_layer and not e.ocr_text_path)
    print(f"files selected: {len(chosen)}   pages: {pages}")
    print(f"already extracted (in {workdir}): {len(chosen) - len(todo)}   still to extract: {len(todo)}")
    print(f"pages certainly needing OCR (no text layer): {ocr_pages}")
    print("  (pages with a broken text layer are only found while extracting, so this is a minimum)")
    per_minute = OCR_PAGES_PER_MINUTE_PER_WORKER * min(max(args.workers, 1), 3)
    print(f"rough OCR time at {args.workers} workers: {ocr_pages / per_minute / 60:.1f} hours "
          f"(about {per_minute:.0f} pages/min, measured on a 4-core laptop; your server will differ)")
    by = defaultdict(lambda: [0, 0])
    for e in chosen:
        key = (e.board, e.medium, f"std-{e.standard:02d}")
        by[key][0] += 1
        by[key][1] += e.pages
    print("\nboard    medium    std     files  pages")
    for (board, medium, std), (n, p) in sorted(by.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
        print(f"{board:8} {medium:9} {std}  {n:6} {p:6}")


# --- extract ---------------------------------------------------------------------------------


def cmd_extract(args) -> None:
    chosen = _selected(args)
    workdir = Path(args.workdir)
    todo = [e for e in chosen if not artifact_path(workdir, e.sha256).is_file()]

    # Scanned books the dataset has already OCR'd: reuse that text instead of running Tesseract again.
    def _sidecar(e) -> str:
        return str(e.ocr_text_path) if e.ocr_text_path and not e.has_text_layer else ""

    if args.reuse_only:
        skipped = len([e for e in todo if not _sidecar(e)])
        todo = [e for e in todo if _sidecar(e)]
        print(f"extract: --reuse-only, leaving {skipped} files that need real extraction for a later run", flush=True)
    print(f"extract: {len(todo)} files to do ({len(chosen) - len(todo)} already done or left), "
          f"{args.workers} workers, output {workdir}", flush=True)
    if not todo:
        return
    jobs = [(str(e.path), e.subject, e.medium, e.sha256, str(workdir), _sidecar(e)) for e in todo]
    reused = sum(1 for j in jobs if j[5])
    print(f"extract: {reused} of {len(jobs)} files reuse the dataset's OCR text (no Tesseract needed)", flush=True)
    errors = workdir / "extract_errors.jsonl"
    workdir.mkdir(parents=True, exist_ok=True)
    done = failed = ocr_pages = 0
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(extract_to_artifact, job): job for job in jobs}
        for future in as_completed(futures):
            result = future.result()
            done += 1
            if "error" in result:
                failed += 1
                with errors.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(result, ensure_ascii=False) + "\n")
                print(f"  FAILED {Path(result['path']).name}: {result['error']}", flush=True)
            else:
                ocr_pages += result.get("ocr_pages", 0)
            if done % 25 == 0 or done == len(jobs):
                rate = (time.monotonic() - started) / done
                remaining = rate * (len(jobs) - done)
                print(f"  {done}/{len(jobs)} files, {ocr_pages} pages OCR'd, {failed} failed, "
                      f"about {remaining / 60:.0f} min left", flush=True)
    print(f"done: {done - failed} extracted, {failed} failed"
          + (f" (see {errors})" if failed else ""), flush=True)


# --- load ------------------------------------------------------------------------------------


def _record_embedding_usage(embeddings, model: str, workdir: Path) -> None:
    """Prints what this run's embeddings cost and appends it to workdir/embedding_usage.jsonl, so the
    running total across runs (and what is left of a prepaid credit) is easy to see."""
    tokens = getattr(embeddings, "tokens_used", 0)
    if not tokens:
        return
    from app.providers.embeddings.openai_provider import PRICE_PER_M_TOKENS

    price = PRICE_PER_M_TOKENS.get(model.split(":")[1] if ":" in model else model, 0.0)
    usd = tokens / 1e6 * price
    ledger = workdir / "embedding_usage.jsonl"
    workdir.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model, "tokens": tokens, "usd": round(usd, 4)}) + "\n")
    total_tokens = total_usd = 0
    for line in ledger.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        total_tokens += rec["tokens"]
        total_usd += rec["usd"]
    print(f"embedding tokens this run: {tokens:,} (about ${usd:.3f}); all runs so far: {total_tokens:,} "
          f"(about ${total_usd:.2f}), see {ledger}", flush=True)


async def _load(args) -> None:
    from app.db.base import AsyncSessionLocal
    from app.library.loader import EmbeddingBudgetExceeded, check_embedding_consistency, load_document
    from app.providers.embeddings.factory import embedding_model_name, get_embeddings_provider
    from app.providers.storage.factory import get_storage_provider

    school_id = args.school_id or settings.library_school_id
    if not school_id:
        sys.exit("no tenant to load into: set LIBRARY_SCHOOL_ID or pass --school-id")
    chosen = _selected(args)
    workdir = Path(args.workdir)
    model = embedding_model_name()
    storage = get_storage_provider() if args.upload_pdfs else None
    print(f"load into '{school_id}' with embeddings '{model}'"
          + (f", uploading PDFs via '{settings.storage_provider}'" if storage else "")
          + f": {len(chosen)} files", flush=True)

    embeddings = get_embeddings_provider()
    counts: Counter = Counter()
    chunks_total = 0
    async with AsyncSessionLocal() as db:
        await check_embedding_consistency(db, school_id, model)
        for i, entry in enumerate(chosen, start=1):
            extracted = load_artifact(workdir, entry.sha256)
            if extracted is None:
                counts["not_extracted"] += 1
                continue
            try:
                result = await load_document(
                    db, embeddings, entry, extracted, school_id=school_id,
                    embedding_model=model, storage=storage, replace=args.replace,
                    chunker=args.chunker, title_prefix=args.title_prefix, max_embed_tokens=args.max_embed_tokens,
                )
            except EmbeddingBudgetExceeded as exc:
                print(f"  STOPPED at file {i}/{len(chosen)}: embedding token cap reached ({exc}). "
                      "Raise --max-embed-tokens and re-run: finished files are skipped.", flush=True)
                counts["stopped_by_cap"] = 1
                break
            except Exception as exc:  # noqa: BLE001 -- keep going; report at the end
                counts["failed"] += 1
                print(f"  FAILED {entry.title[:60]}: {type(exc).__name__}: {exc}", flush=True)
                continue
            counts[result["status"]] += 1
            chunks_total += result["chunks"]
            if i % 25 == 0 or i == len(chosen):
                print(f"  {i}/{len(chosen)}  {dict(counts)}  chunks written: {chunks_total}", flush=True)
    print(f"done: {dict(counts)}  chunks written: {chunks_total}", flush=True)
    _record_embedding_usage(embeddings, model, workdir)
    if counts["not_extracted"]:
        print(f"  {counts['not_extracted']} files have no extracted text yet: run `extract` first")


def cmd_load(args) -> None:
    asyncio.run(_load(args))


# --- status ----------------------------------------------------------------------------------


async def _status(args) -> None:
    from sqlalchemy import func, select as sa_select

    from app.db.base import AsyncSessionLocal
    from app.db.models import Document, DocumentChunk

    school_id = args.school_id or settings.library_school_id
    async with AsyncSessionLocal() as db:
        docs = await db.execute(
            sa_select(Document.standard_id, Document.medium, Document.doc_type, func.count())
            .where(Document.school_id == school_id)
            .group_by(Document.standard_id, Document.medium, Document.doc_type)
            .order_by(Document.standard_id, Document.medium)
        )
        chunks = await db.scalar(
            sa_select(func.count()).select_from(DocumentChunk).where(DocumentChunk.school_id == school_id)
        )
        models = await db.execute(
            sa_select(Document.embedding_model, func.count())
            .where(Document.school_id == school_id).group_by(Document.embedding_model)
        )
        print(f"tenant '{school_id}': {chunks} chunks")
        print("embedding models:", {m or "(unknown)": n for m, n in models.all()})
        print("\nstandard_id          medium     doc_type              documents")
        for standard_id, medium, doc_type, n in docs.all():
            print(f"{standard_id:20} {medium:10} {doc_type:21} {n}")


def cmd_status(args) -> None:
    asyncio.run(_status(args))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--manifest", default=DEFAULT_MANIFEST)
        p.add_argument("--root", default=DEFAULT_ROOT, help="folder the manifest's local_path values are relative to")
        p.add_argument("--workdir", default="library_work", help="where extracted text is saved")
        p.add_argument("--boards", help="e.g. gseb,cbse")
        p.add_argument("--mediums", help="e.g. gujarati,english,hindi")
        p.add_argument("--standards", help="e.g. 1-10 or 3,5,7")
        p.add_argument("--subjects", help="e.g. mathematics,science")
        p.add_argument("--doc-types", default="textbook", help=f"comma list from: {', '.join(DOC_TYPES)}")
        p.add_argument("--limit", type=int, help="only the first N files (lowest standards first)")

    p = sub.add_parser("plan"); common(p); p.add_argument("--workers", type=int, default=3); p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("extract"); common(p); p.add_argument("--workers", type=int, default=3)
    p.add_argument("--reuse-only", action="store_true", help="only files that already have dataset OCR text (seconds); skip the ones needing real extraction")
    p.set_defaults(fn=cmd_extract)
    p = sub.add_parser("load"); common(p)
    p.add_argument("--school-id", help="tenant to load into (default: LIBRARY_SCHOOL_ID)")
    p.add_argument("--upload-pdfs", action="store_true", help="also copy each original PDF to the configured storage (R2)")
    p.add_argument("--replace", action="store_true", help="reload files that are already loaded")
    p.add_argument("--max-embed-tokens", type=int, default=None,
                   help="stop cleanly once this many embedding tokens were billed in this run (OpenAI only; "
                        "text-embedding-3-small costs $0.02 per million tokens)")
    p.add_argument("--chunker", choices=["fixed", "smart"], default="smart",
                   help="smart (default) cuts at sentence/word boundaries; fixed = 800-character windows")
    p.add_argument("--title-prefix", action=argparse.BooleanOptionalAction, default=True,
                   help="embed each chunk together with its book and chapter title (default on; --no-title-prefix to disable)")
    p.set_defaults(fn=cmd_load)
    p = sub.add_parser("status"); p.add_argument("--school-id"); p.set_defaults(fn=cmd_status)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
