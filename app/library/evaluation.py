"""Scoring for "does retrieval find the right chapter?" -- shared by the two evaluation scripts
(scripts/benchmark_embeddings.py, which needs no database, and scripts/eval_retrieval.py, which
runs against the loaded library).

A question counts as a hit at k when a chunk from the expected chapter is among the first k
results. Distances are cosine distances (smaller = closer), the same scale retrieval uses.
"""
import json
import statistics
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Question:
    question: str
    medium: str
    standard: int
    subject: str
    expect_chapter: str  # cleaned chapter name (LibraryEntry.chapter_name), matched exactly
    kind: str = "question"  # "question" (hand-written) | "title" (the chapter's own name)


def load_questions(path: Path) -> tuple[list[Question], list[str]]:
    """JSONL file -> (questions that expect a chapter, off-topic control questions).
    Control lines have no expect_chapter; they are used to see how far away an irrelevant
    query lands."""
    questions: list[Question] = []
    controls: list[str] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        row = json.loads(line)
        if "question" not in row:
            raise ValueError(f"{path}:{line_no}: missing 'question'")
        if row.get("control"):
            controls.append(row["question"])
            continue
        for key in ("medium", "standard", "subject", "expect_chapter"):
            if key not in row:
                raise ValueError(f"{path}:{line_no}: missing '{key}'")
        questions.append(
            Question(row["question"], row["medium"], int(row["standard"]), row["subject"], row["expect_chapter"])
        )
    return questions, controls


def rank_of(ranked_chapters: list[str], expected: str) -> int | None:
    """1-based position of the first result from the expected chapter, or None."""
    for i, name in enumerate(ranked_chapters, start=1):
        if name == expected:
            return i
    return None


def summarize(ranks: list[int | None], ks: tuple[int, ...] = (1, 3, 5)) -> dict:
    n = len(ranks)
    if n == 0:
        return {"n": 0}
    out: dict = {"n": n}
    for k in ks:
        out[f"hit@{k}"] = round(sum(1 for r in ranks if r is not None and r <= k) / n, 3)
    out["mrr"] = round(sum(1 / r for r in ranks if r) / n, 3)
    return out


def percentile(values: list[float], p: float) -> float:
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p
    low, high = int(pos), min(int(pos) + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def suggest_cutoff(relevant_top1: list[float], control_top1: list[float]) -> dict:
    """Where a distance cutoff could sit: between the distances of correct first results and of
    off-topic queries. A SUGGESTION to review, not a setting to apply blindly."""
    if not relevant_top1 or not control_top1:
        return {"status": "need both relevant and control distances"}
    rel_p90 = percentile(relevant_top1, 0.90)
    ctl_p10 = percentile(control_top1, 0.10)
    info = {
        "relevant_median": round(statistics.median(relevant_top1), 3),
        "relevant_p90": round(rel_p90, 3),
        "control_median": round(statistics.median(control_top1), 3),
        "control_p10": round(ctl_p10, 3),
    }
    if rel_p90 < ctl_p10:
        return {**info, "status": "separable", "suggested_max_distance": round((rel_p90 + ctl_p10) / 2, 3)}
    return {
        **info,
        "status": "overlap",
        "note": "relevant and off-topic distances overlap, so no cutoff separates them cleanly; "
        "a different embedding model or more control questions are needed",
    }
