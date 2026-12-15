"""How many tokens (and dollars) will embedding the library cost? Makes NO API calls.

Chunks every already-extracted file exactly as `library_load.py load` would (smart chunker plus the
book/chapter title prefix) and counts tokens with OpenAI's tokenizer (cl100k_base, used by the
text-embedding-3 models). Files not extracted yet are extrapolated from their page count using the
tokens-per-page measured for the same board/medium.

    python scripts/estimate_embedding_cost.py --standards 10
    python scripts/estimate_embedding_cost.py --standards 1-12
"""
import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# keep the tokenizer's one-off download inside the project, not the system temp folder
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(Path(__file__).resolve().parent.parent / "library_work" / "tiktoken_cache"))

import tiktoken  # noqa: E402

from app.library.extract import load_artifact  # noqa: E402
from app.library.manifest import load_manifest, parse_standards, select  # noqa: E402
from app.services.chunking import chunk_text_smart  # noqa: E402

PRICE_PER_M = {"text-embedding-3-small": 0.02, "text-embedding-3-large": 0.13}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="D:/client/WebSrapper/rag_corpus/corpus_manifest.csv")
    p.add_argument("--root", default="D:/client/WebSrapper")
    p.add_argument("--workdir", default="library_work")
    p.add_argument("--standards", default="1-12")
    p.add_argument("--doc-types", default="textbook")
    p.add_argument("--model", default="text-embedding-3-small", choices=list(PRICE_PER_M))
    args = p.parse_args()

    entries, _ = load_manifest(Path(args.manifest), Path(args.root))
    chosen = select(entries, standards=parse_standards(args.standards), doc_types=set(args.doc_types.split(",")))
    enc = tiktoken.get_encoding("cl100k_base")
    workdir = Path(args.workdir)

    seen: set[tuple] = set()  # one copy per (file, standard, medium, subject), as the loader does
    measured = defaultdict(lambda: [0, 0, 0])  # (board, medium) -> [pages, chunks, tokens]
    pending = defaultdict(int)  # (board, medium) -> pages not extracted yet
    for e in chosen:
        key = (e.sha256, e.standard_id, e.medium, e.subject)
        if key in seen:
            continue
        seen.add(key)
        doc = load_artifact(workdir, e.sha256)
        if doc is None:
            pending[(e.board, e.medium)] += e.pages
            continue
        chunks = chunk_text_smart(doc.text)
        tokens = sum(len(enc.encode(f"{e.title}\n{c}", disallowed_special=())) for c in chunks)
        m = measured[(e.board, e.medium)]
        m[0] += e.pages; m[1] += len(chunks); m[2] += tokens

    tot_chunks = sum(m[1] for m in measured.values())
    tot_tokens = sum(m[2] for m in measured.values())
    print(f"measured (extracted): {sum(m[0] for m in measured.values()):,} pages, {tot_chunks:,} chunks, {tot_tokens:,} tokens")
    est_chunks, est_tokens = 0.0, 0.0
    for k, pages in sorted(pending.items()):
        m = measured.get(k) or [sum(x[0] for x in measured.values()), tot_chunks, tot_tokens]
        per_page_c, per_page_t = m[1] / max(m[0], 1), m[2] / max(m[0], 1)
        est_chunks += pages * per_page_c; est_tokens += pages * per_page_t
        print(f"  not extracted {k[0]}/{k[1]:9} {pages:6,} pages -> ~{pages*per_page_c:9,.0f} chunks ~{pages*per_page_t/1e6:6.1f}M tokens ({per_page_t:,.0f} tokens/page measured)")
    all_chunks, all_tokens = tot_chunks + est_chunks, tot_tokens + est_tokens
    price = PRICE_PER_M[args.model]
    print(f"TOTAL ~{all_chunks:,.0f} chunks, ~{all_tokens/1e6:,.1f}M tokens -> {args.model} at ${price}/M = ~${all_tokens/1e6*price:,.2f}")


if __name__ == "__main__":
    main()
