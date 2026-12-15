"""Interactive retrieval tester -- no LLM, no API key needed. Lets you type a question and
see exactly what content the RAG pipeline would retrieve and hand to the LLM as context.

Useful for sanity-checking ingested content quality (OCR accuracy, chunking, relevance)
before spending any LLM API credits.

Usage:
    python scripts/try_retrieval.py
    (then follow the prompts)
"""
import asyncio
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.db.base import AsyncSessionLocal
from app.services.retrieval import retrieve_chunks


async def main() -> None:
    school_id = input("school_id [school-demo]: ").strip() or "school-demo"
    standard_id = input("standard_id [std-7]: ").strip() or "std-7"
    medium = input("medium (gujarati/english) [english]: ").strip() or "english"
    subject_id = input("subject_id (blank = search whole class): ").strip() or None

    print(f"\nSearching school_id={school_id!r} standard_id={standard_id!r} "
          f"medium={medium!r} subject_id={subject_id!r}")
    print("Type a question (or 'quit' to exit). Try both Gujarati-script and English questions.\n")

    async with AsyncSessionLocal() as db:
        while True:
            question = input("Question> ").strip()
            if not question or question.lower() in ("quit", "exit"):
                break
            chunks = await retrieve_chunks(db, question, school_id, standard_id, subject_id, medium, top_k=5)
            if not chunks:
                print("  (no chunks found -- check standard_id/subject_id/medium match what was ingested)\n")
                continue
            for i, c in enumerate(chunks, 1):
                print(f"\n--- Result {i}: {c['document_title']} ---")
                print(c["content"][:500])
            print()


if __name__ == "__main__":
    asyncio.run(main())
