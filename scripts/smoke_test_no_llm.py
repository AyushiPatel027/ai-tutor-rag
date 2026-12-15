"""Validates retrieval + cache mechanics WITHOUT calling any LLM -- useful right now since no
OpenAI key is configured yet, and Ollama isn't installed on this machine either. Confirms the
plumbing (embeddings, pgvector search, cache read/write, language-script detection) works
before a live end-to-end /chat test with a real LLM provider is possible.

Run after at least a few documents have been ingested (scripts/ingest_corpus.py).
"""
import asyncio
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.db.base import AsyncSessionLocal
from app.services.cache_service import find_cached_answer, store_answer
from app.services.language import is_native_script
from app.services.retrieval import retrieve_chunks


async def main() -> None:
    print("=== language.is_native_script ===")
    cases = [
        ("gujarati text should be native", "સૂરજ પૂર્વમાં ઉગે છે", "gujarati", True),
        ("romanized gujarati should NOT be native", "suraj purva ma ugE che", "gujarati", False),
        ("english medium always native (no-op)", "why does the sun rise in the east", "english", True),
    ]
    for label, text, medium, expected in cases:
        actual = is_native_script(text, medium)
        print(f"  [{'OK' if actual == expected else 'MISMATCH'}] {label}: got {actual}, expected {expected}")

    async with AsyncSessionLocal() as db:
        print("\n=== retrieval.retrieve_chunks (std-7, english medium, subject=gujarati) ===")
        chunks = await retrieve_chunks(
            db, "ભાઈબંધી વિશે શું લખ્યું છે", "school-demo", "std-7", "gujarati", "english", top_k=3
        )
        if not chunks:
            print("  No chunks returned -- either ingestion hasn't reached this book yet, or something's wrong.")
        for c in chunks:
            print(f"  [{c['document_title']}] {c['content'][:120]}...")

        print("\n=== cache_service round-trip ===")
        await store_answer(
            db, "school-demo", "std-7", "gujarati", "english",
            "test question: what is photosynthesis",
            "Photosynthesis is how plants make food using sunlight.",
            [],
        )
        exact = await find_cached_answer(
            db, "school-demo", "std-7", "gujarati", "english", "test question: what is photosynthesis"
        )
        print(f"  exact match hit: {exact is not None} -> {exact}")

        paraphrase = await find_cached_answer(
            db, "school-demo", "std-7", "gujarati", "english", "test question: what is photosynthesis?"
        )
        print(f"  near-paraphrase hit (just added '?'): {paraphrase is not None}")

        unrelated = await find_cached_answer(
            db, "school-demo", "std-7", "gujarati", "english", "who was the first president of india"
        )
        print(f"  unrelated question hit (should be False): {unrelated is not None}")


if __name__ == "__main__":
    asyncio.run(main())
