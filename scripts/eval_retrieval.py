"""Does retrieval against the LOADED library find the right chapter? Use it after
`library_load.py load`, and again after any change to the embedding model or chunking.

It runs the questions in a JSONL file (default: the Std 10 Gujarati set) through the real
retrieve_chunks() -- the same code /chat uses -- and reports hit@1/3/5 and MRR, plus a
suggestion for RETRIEVAL_MAX_DISTANCE from the distances of correct vs off-topic queries.

    python scripts/eval_retrieval.py
    python scripts/eval_retrieval.py --questions my_questions.jsonl --school-id school-a

Uses the active EMBEDDINGS_PROVIDER, so with the OpenAI provider this makes a few paid embedding
calls (one per question). The cutoff is only a suggestion: review it, then set it in .env.
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.library.evaluation import load_questions, rank_of, suggest_cutoff, summarize  # noqa: E402

CHAPTER_SEPARATOR = " — "


def chapter_of(title: str) -> str:
    """Document titles are '<book> — <chapter name>' (LibraryEntry.title)."""
    return title.split(CHAPTER_SEPARATOR, 1)[-1]


async def run(args) -> None:
    from app.db.base import AsyncSessionLocal
    from app.providers.embeddings.factory import embedding_model_name
    from app.services.retrieval import retrieve_chunks

    questions, controls = load_questions(Path(args.questions))
    school_id = args.school_id or settings.library_school_id or "school-demo"
    print(f"embedding model: {embedding_model_name()}   tenant read via school '{school_id}'", flush=True)

    # Optional: one JSON line per step (start, each question, each control, summary), flushed as it happens,
    # so demo/retrieval_inspector.py can show the evaluation live and keep it for later comparison.
    details = open(args.details_out, "w", encoding="utf-8") if args.details_out else None

    def record(obj: dict) -> None:
        if details:
            details.write(json.dumps(obj, ensure_ascii=False) + "\n")
            details.flush()

    record({"type": "start", "model": embedding_model_name(), "questions_file": Path(args.questions).name,
            "board": args.board, "top_k": args.top_k, "n_questions": len(questions), "n_controls": len(controls),
            "started": time.strftime("%Y-%m-%d %H:%M:%S")})

    ranks_by_subject: dict[str, list] = {}
    relevant_top1: list[float] = []
    misses = []
    async with AsyncSessionLocal() as db:
        for index, q in enumerate(questions, start=1):
            asked = time.monotonic()
            chunks = await retrieve_chunks(
                db, q.question, school_id, f"std-{q.standard}-{args.board}", q.subject, q.medium,
                top_k=args.top_k, max_distance=1.0,
            )
            chapters = [chapter_of(c["document_title"]) for c in chunks]
            rank = rank_of(chapters, q.expect_chapter)
            record({"type": "question", "i": index, "question": q.question, "subject": q.subject,
                    "medium": q.medium, "expected": q.expect_chapter, "rank": rank,
                    "seconds": round(time.monotonic() - asked, 2),
                    "results": [{"chapter": ch, "title": c["document_title"], "distance": round(c["distance"], 4),
                                 "content": c["content"]} for ch, c in zip(chapters, chunks)]})
            ranks_by_subject.setdefault(q.subject, []).append(rank)
            if rank == 1:
                relevant_top1.append(chunks[0]["distance"])
            if rank is None or rank > 3:
                misses.append((q.question, q.expect_chapter, chapters[:3]))

        control_top1 = []
        if questions:
            first = questions[0]
            for text in controls:
                chunks = await retrieve_chunks(
                    db, text, school_id, f"std-{first.standard}-{args.board}", first.subject, first.medium,
                    top_k=1, max_distance=1.0,
                )
                if chunks:
                    control_top1.append(chunks[0]["distance"])
                    record({"type": "control", "question": text, "distance": round(chunks[0]["distance"], 4),
                            "top_title": chunks[0]["document_title"]})

    all_ranks = [r for rs in ranks_by_subject.values() for r in rs]
    print("\noverall:", summarize(all_ranks))
    for subject, ranks in sorted(ranks_by_subject.items()):
        print(f"  {subject:16}", summarize(ranks))
    print("\ncutoff check:", suggest_cutoff(relevant_top1, control_top1))
    record({"type": "summary", "overall": summarize(all_ranks),
            "by_subject": {s: summarize(r) for s, r in sorted(ranks_by_subject.items())},
            "cutoff": suggest_cutoff(relevant_top1, control_top1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    if details:
        details.close()
    if misses:
        print(f"\n{len(misses)} questions did not find the right chapter in the top 3:")
        for question, expected, got in misses:
            print(f"  Q: {question}\n     expected: {expected}\n     got:      {got}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--questions", default=str(Path(__file__).parent / "eval_questions_std10_gujarati.jsonl"))
    p.add_argument("--school-id", help="tenant to read as (default: LIBRARY_SCHOOL_ID)")
    p.add_argument("--board", default="gseb")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--details-out", help="write every question's retrieved chunks to this JSONL file as it runs")
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
