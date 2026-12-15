"""Scoring helpers behind scripts/benchmark_embeddings.py and scripts/eval_retrieval.py."""
import json
from pathlib import Path

import pytest

from app.library.evaluation import (
    load_questions, percentile, rank_of, suggest_cutoff, summarize,
)
from app.library.manifest import load_manifest

QUESTIONS = Path(__file__).resolve().parent.parent / "scripts" / "eval_questions_std10_gujarati.jsonl"
MANIFEST = Path("D:/client/WebSrapper/rag_corpus/corpus_manifest.csv")


def _write(tmp_path, lines):
    path = tmp_path / "q.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_load_questions_splits_questions_and_controls(tmp_path):
    path = _write(tmp_path, [
        "# a comment",
        "",
        json.dumps({"question": "Q1?", "medium": "gujarati", "standard": 10, "subject": "science",
                    "expect_chapter": "Chem"}, ensure_ascii=False),
        json.dumps({"question": "off topic", "control": True}),
    ])
    questions, controls = load_questions(path)
    assert len(questions) == 1 and questions[0].standard == 10 and questions[0].expect_chapter == "Chem"
    assert controls == ["off topic"]


@pytest.mark.parametrize("line,message", [
    ('{"medium": "gujarati"}', "missing 'question'"),
    ('{"question": "q", "medium": "gujarati", "standard": 10, "subject": "s"}', "missing 'expect_chapter'"),
])
def test_load_questions_reports_the_line(tmp_path, line, message):
    with pytest.raises(ValueError, match=message):
        load_questions(_write(tmp_path, ["# header", line]))


def test_rank_of():
    assert rank_of(["a", "b", "c"], "a") == 1
    assert rank_of(["a", "b", "c"], "c") == 3
    assert rank_of(["a", "b", "b"], "b") == 2  # first occurrence
    assert rank_of(["a"], "z") is None and rank_of([], "z") is None


def test_summarize():
    assert summarize([]) == {"n": 0}
    out = summarize([1, 2, None, 5, 7])
    assert out == {"n": 5, "hit@1": 0.2, "hit@3": 0.4, "hit@5": 0.6, "mrr": round((1 + 0.5 + 0.2 + 1 / 7) / 5, 3)}
    assert summarize([1, 1])["hit@1"] == 1.0 and summarize([None])["mrr"] == 0.0


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 0.5) == 3
    assert percentile([1, 2, 3, 4, 5], 0) == 1 and percentile([1, 2, 3, 4, 5], 1) == 5
    assert percentile([10, 20], 0.5) == 15
    assert percentile([7], 0.9) == 7
    with pytest.raises(ValueError):
        percentile([], 0.5)


def test_cutoff_is_suggested_only_when_the_distances_separate():
    out = suggest_cutoff([0.20, 0.22, 0.25, 0.30], [0.55, 0.60, 0.65])
    assert out["status"] == "separable" and 0.3 < out["suggested_max_distance"] < 0.55
    overlap = suggest_cutoff([0.2, 0.5, 0.6], [0.45, 0.5, 0.7])
    assert overlap["status"] == "overlap" and "suggested_max_distance" not in overlap
    assert suggest_cutoff([], [0.5])["status"].startswith("need both")
    assert suggest_cutoff([0.2], [])["status"].startswith("need both")


def test_the_shipped_question_set_is_well_formed():
    questions, controls = load_questions(QUESTIONS)
    assert len(questions) >= 5 and len(controls) >= 2
    assert {q.subject for q in questions} <= {"science", "mathematics", "social-science"}
    assert all(q.medium == "gujarati" and q.standard == 10 for q in questions)
    assert len({q.question for q in questions}) == len(questions)
    # every question is distinct from every chapter name it is meant to find
    assert all(q.question != q.expect_chapter for q in questions)


@pytest.mark.skipif(not MANIFEST.is_file(), reason="needs the WebSrapper corpus manifest on this machine")
def test_every_expected_chapter_exists_in_the_manifest():
    entries, _ = load_manifest(MANIFEST, MANIFEST.parent.parent)
    known = {(e.subject, e.chapter_name) for e in entries
             if e.board == "gseb" and e.medium == "gujarati" and e.standard == 10 and e.doc_type == "textbook"}
    questions, _ = load_questions(QUESTIONS)
    missing = [(q.subject, q.expect_chapter) for q in questions if (q.subject, q.expect_chapter) not in known]
    assert not missing, f"questions expect chapters that are not in the manifest: {missing}"
