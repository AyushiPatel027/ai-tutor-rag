"""Which embedding model finds the right chapter best? Needs NO database and makes NO paid calls
(only local sentence-transformers models; OpenAI/Voyage embeddings are not covered by this script).

It chunks the already-extracted library text (run `library_load.py extract` first), embeds the
chunks with each candidate model in memory, then asks two kinds of query and checks whether the
expected chapter comes back:
  * hand-written student-style questions (--questions, default: the Std 10 Gujarati set)
  * the chapter's own name, a weaker but automatic check
It also embeds off-topic "control" questions to see whether a distance cutoff could separate
relevant from irrelevant results (see RETRIEVAL_MAX_DISTANCE).

    python scripts/benchmark_embeddings.py --standards 10 --mediums gujarati \
        --models sentence-transformers/all-MiniLM-L6-v2,sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

Candidate model names are Hugging Face ids for sentence-transformers. First use downloads the
model (a few hundred MB; BAAI/bge-m3 is ~2.2 GB and slow on CPU). Models whose name contains
"e5" get the "query: " / "passage: " prefixes they expect.
"""
import argparse
import sys
import time
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from app.library.evaluation import load_questions, rank_of, suggest_cutoff, summarize  # noqa: E402
from app.library.extract import load_artifact  # noqa: E402
from app.library.manifest import load_manifest, parse_standards, select  # noqa: E402
from app.services.chunking import chunk_text  # noqa: E402

DEFAULT_MODELS = (
    "sentence-transformers/all-MiniLM-L6-v2,"
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2,"
    "intfloat/multilingual-e5-small"
)


def _csv_set(value):
    return {v.strip().lower() for v in value.split(",") if v.strip()} if value else None


def build_corpus(args):
    entries, _ = load_manifest(Path(args.manifest), Path(args.root))
    chosen = select(
        entries, boards=_csv_set(args.boards), mediums=_csv_set(args.mediums),
        standards=parse_standards(args.standards), subjects=_csv_set(args.subjects),
    )
    chunks, owners, scope, names = [], [], [], {}
    for entry in chosen:
        doc = load_artifact(Path(args.workdir), entry.sha256)
        if doc is None:
            continue
        for piece in chunk_text(doc.text):
            chunks.append(piece)
            owners.append(entry.chapter_name)
            scope.append((entry.medium, entry.standard, entry.subject))
        names[entry.chapter_name] = (entry.medium, entry.standard, entry.subject)
    return chunks, owners, scope, names


def evaluate(model_name, chunks, owners, scope, names, questions, controls, args):
    from sentence_transformers import SentenceTransformer

    e5 = "e5" in model_name.lower()
    t0 = time.monotonic()
    model = SentenceTransformer(model_name)
    load_s = time.monotonic() - t0

    def enc(texts, prefix):
        return model.encode([(prefix + t) if e5 else t for t in texts], normalize_embeddings=True,
                            batch_size=32, show_progress_bar=False)

    t0 = time.monotonic()
    matrix = enc(chunks, "passage: ")
    embed_s = time.monotonic() - t0
    owners_arr = np.array(owners)
    scope_arr = np.array([f"{m}|{s}|{sub}" for m, s, sub in scope])

    def ranked_chapters(query_vec, medium, standard, subject, k=20):
        mask = scope_arr == f"{medium}|{standard}|{subject}"
        if not mask.any():
            mask = np.array([s.startswith(f"{medium}|{standard}|") for s in scope_arr])
        sims = matrix[mask] @ query_vec
        order = np.argsort(-sims)[:k]
        distances = 1.0 - sims[order]
        return list(owners_arr[mask][order]), list(distances)

    results = {}
    for label, qs in (("questions", questions), ("chapter names", None)):
        if qs is None:
            qs = [(name, m, s, sub, name) for name, (m, s, sub) in names.items()]
        else:
            qs = [(q.question, q.medium, q.standard, q.subject, q.expect_chapter) for q in qs]
        vecs = enc([q[0] for q in qs], "query: ")
        ranks, top1_relevant = [], []
        for vec, (_, medium, standard, subject, expected) in zip(vecs, qs):
            chapters, dists = ranked_chapters(vec, medium, standard, subject)
            r = rank_of(chapters, expected)
            ranks.append(r)
            if r == 1:
                top1_relevant.append(float(dists[0]))
        results[label] = (summarize(ranks), top1_relevant)

    control_top1 = []
    if controls and questions:
        q0 = questions[0]
        for vec in enc(controls, "query: "):
            _, dists = ranked_chapters(vec, q0.medium, q0.standard, q0.subject)
            control_top1.append(float(dists[0]))
    cutoff = suggest_cutoff(results["questions"][1], control_top1)

    print(f"\n=== {model_name}  (dim {matrix.shape[1]}, load {load_s:.0f}s, "
          f"{len(chunks) / max(embed_s, 1e-9):.1f} chunks/s)")
    for label, (summary, _) in results.items():
        print(f"  {label:14} {summary}")
    print(f"  cutoff check   {cutoff}")
    return {"model": model_name, "dim": int(matrix.shape[1]), "questions": results["questions"][0],
            "titles": results["chapter names"][0], "cutoff": cutoff}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default="D:/client/WebSrapper/rag_corpus/corpus_manifest.csv")
    p.add_argument("--root", default="D:/client/WebSrapper")
    p.add_argument("--workdir", default="library_work")
    p.add_argument("--boards", default="gseb")
    p.add_argument("--mediums", default="gujarati")
    p.add_argument("--standards", default="10")
    p.add_argument("--subjects", default=None)
    p.add_argument("--questions", default=str(Path(__file__).parent / "eval_questions_std10_gujarati.jsonl"))
    p.add_argument("--models", default=DEFAULT_MODELS, help="comma list of sentence-transformers model ids")
    args = p.parse_args()

    chunks, owners, scope, names = build_corpus(args)
    if not chunks:
        sys.exit("no extracted text found: run `python scripts/library_load.py extract ...` first")
    questions, controls = load_questions(Path(args.questions))
    have = {n for n in names}
    answerable = [q for q in questions if q.expect_chapter in have]
    print(f"corpus: {len(names)} chapters, {len(chunks)} chunks; "
          f"questions: {len(answerable)} answerable of {len(questions)} (chapter not extracted yet: "
          f"{len(questions) - len(answerable)}); controls: {len(controls)}")
    rows = [evaluate(m.strip(), chunks, owners, scope, names, answerable, controls, args)
            for m in args.models.split(",") if m.strip()]
    print("\nsummary (questions hit@1 / hit@5 / mrr):")
    for r in rows:
        q = r["questions"]
        print(f"  {r['model']:62} dim {r['dim']:5}  {q.get('hit@1')} / {q.get('hit@5')} / {q.get('mrr')}")


if __name__ == "__main__":
    main()
