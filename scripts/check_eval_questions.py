"""Checks that every expect_chapter in an eval JSONL file exists in the corpus manifest (a typo would
count as a retrieval miss).   python scripts/check_eval_questions.py scripts/eval_questions_*.jsonl --board cbse"""
import argparse
import json
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.library.manifest import load_manifest  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("files", nargs="+")
p.add_argument("--board", default="gseb")
p.add_argument("--manifest", default="D:/client/WebSrapper/rag_corpus/corpus_manifest.csv")
p.add_argument("--root", default="D:/client/WebSrapper")
args = p.parse_args()
entries, _ = load_manifest(Path(args.manifest), Path(args.root))
have = {(e.medium, e.standard, e.subject, e.chapter_name) for e in entries if e.board == args.board and e.doc_type == "textbook"}
bad_total = 0
for f in args.files:
    rows = [json.loads(x) for x in Path(f).read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    real = [r for r in rows if not r.get("control")]
    bad = [(r["subject"], r["expect_chapter"]) for r in real if (r["medium"], int(r["standard"]), r["subject"], r["expect_chapter"]) not in have]
    bad_total += len(bad)
    print(f"{Path(f).name}: {len(real)} questions, {len(rows) - len(real)} controls, expected chapter missing from manifest: {bad or 'none'}")
sys.exit(1 if bad_total else 0)
