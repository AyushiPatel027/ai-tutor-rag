"""Retrieve the top chunks for ONE question, exactly as /chat does, and print them as JSON.

Used by demo/retrieval_inspector.py ("Try a question"); handy on its own too:
    python scripts/retrieve_probe.py --question "What is Ohm's law?" --standard-id std-10-cbse --medium english --subject science
Uses the active DATABASE_URL / EMBEDDINGS_PROVIDER / EMBEDDING_DIM settings.
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402

CHAPTER_SEPARATOR = " — "


async def run(args) -> None:
    from app.db.base import AsyncSessionLocal
    from app.providers.embeddings.factory import embedding_model_name
    from app.services.retrieval import retrieve_chunks

    school_id = args.school_id or settings.library_school_id or "school-demo"
    async with AsyncSessionLocal() as db:
        chunks = await retrieve_chunks(
            db, args.question, school_id, args.standard_id, args.subject or None, args.medium,
            top_k=args.top_k, max_distance=args.max_distance if args.max_distance is not None else 1.0,
        )
    print(json.dumps({
        "model": embedding_model_name(),
        "results": [{"chapter": c["document_title"].split(CHAPTER_SEPARATOR, 1)[-1], "title": c["document_title"],
                     "distance": round(c["distance"], 4), "content": c["content"]} for c in chunks],
    }, ensure_ascii=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--question", required=True)
    p.add_argument("--standard-id", required=True, help="e.g. std-10-cbse")
    p.add_argument("--medium", required=True, help="english | gujarati | hindi")
    p.add_argument("--subject", help="e.g. science; omit to search the whole class")
    p.add_argument("--school-id")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--max-distance", type=float)
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
