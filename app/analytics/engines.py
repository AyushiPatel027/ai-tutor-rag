"""Dedicated engines: plagiarism similarity and room allocation.

Plain code, no database and no model. Both work on what the caller sends (pasted submissions; a list of rooms and
sessions), so they need no school records. Their thresholds are an unreviewed BASELINE.

Similarity is a signal for a teacher to look at, never proof: shared sources, quoted definitions and short answers
all raise it.
"""
import re
from itertools import combinations

# --- plagiarism -----------------------------------------------------------------------------------------------
SHINGLE_WORDS = 5  # a "shingle" is this many words in a row
FLAG_AT = 40.0  # percent of the shorter text found in the other
HIGH_AT = 70.0
MIN_WORDS = 20  # shorter than this is too little to compare
PASSAGE_WORDS = 8  # a shared run at least this long is shown
MAX_PASSAGES = 3

_WORD = re.compile(r"\w+", re.UNICODE)


def _words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def _shingles(words: list[str]) -> set[tuple[str, ...]]:
    return {tuple(words[i:i + SHINGLE_WORDS]) for i in range(len(words) - SHINGLE_WORDS + 1)}


def _shared_passages(a: list[str], b: list[str]) -> list[str]:
    """The longest runs of words that appear in both, longest first (a greedy walk over a's words)."""
    positions: dict[tuple[str, ...], list[int]] = {}
    for j in range(len(b) - SHINGLE_WORDS + 1):
        positions.setdefault(tuple(b[j:j + SHINGLE_WORDS]), []).append(j)
    runs, i = [], 0
    while i <= len(a) - SHINGLE_WORDS:
        best = 0
        for j in positions.get(tuple(a[i:i + SHINGLE_WORDS]), []):
            n = SHINGLE_WORDS
            while i + n < len(a) and j + n < len(b) and a[i + n] == b[j + n]:
                n += 1
            best = max(best, n)
        if best >= PASSAGE_WORDS:
            runs.append(" ".join(a[i:i + best]))
            i += best
        else:
            i += 1
    return sorted(runs, key=lambda r: (-len(r.split()), r))[:MAX_PASSAGES]


def similarity_report(submissions: list[dict]) -> dict:
    """Pairwise similarity of pasted submissions. `submissions`: [{label, text}]."""
    prepared = []
    too_short = []
    for s in submissions:
        words = _words(s["text"])
        if len(words) < MIN_WORDS:
            too_short.append(s["label"])
        else:
            prepared.append((s["label"], words, _shingles(words)))
    pairs = []
    for (la, wa, sa), (lb, wb, sb) in combinations(prepared, 2):
        shared = len(sa & sb)
        similarity = 100.0 * shared / min(len(sa), len(sb))
        if similarity >= FLAG_AT:
            pairs.append({
                "a": la, "b": lb, "similarity": round(similarity, 1),
                "level": "high" if similarity >= HIGH_AT else "review",
                "shared_passages": _shared_passages(wa, wb),
            })
    pairs.sort(key=lambda p: (-p["similarity"], p["a"], p["b"]))
    return {
        "submissions": len(submissions), "compared": len(prepared), "too_short_to_compare": too_short,
        "pairs_checked": len(prepared) * (len(prepared) - 1) // 2, "flagged_pairs": len(pairs), "pairs": pairs,
        "thresholds": {"review_at": FLAG_AT, "high_at": HIGH_AT, "min_words": MIN_WORDS},
        "note": "A high score is a reason to look, not proof: shared sources and quoted definitions raise it.",
    }


# --- room allocation ---------------------------------------------------------------------------------------------


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def allocate_rooms(rooms: list[dict], sessions: list[dict]) -> dict:
    """Give every session the smallest free room that fits it. `rooms`: [{name, capacity}]; `sessions`:
    [{label, students, day, start, end}] with 24-hour "HH:MM" times. Deterministic: the biggest sessions
    choose first, so a small session cannot take the only big room."""
    order = sorted(range(len(sessions)), key=lambda i: (-sessions[i]["students"], sessions[i]["day"],
                                                         sessions[i]["start"], sessions[i]["label"]))
    booked: dict[str, list[tuple[str, int, int]]] = {r["name"]: [] for r in rooms}
    by_capacity = sorted(rooms, key=lambda r: (r["capacity"], r["name"]))
    placed: dict[int, str] = {}
    unassigned = []
    for i in order:
        s = sessions[i]
        start, end = _minutes(s["start"]), _minutes(s["end"])
        fitting = [r for r in by_capacity if r["capacity"] >= s["students"]]
        if not fitting:
            unassigned.append({"label": s["label"], "reason": f"no room holds {s['students']} students (the largest holds "
                                                              f"{max((r['capacity'] for r in rooms), default=0)})"})
            continue
        for room in fitting:
            if all(day != s["day"] or end <= b_start or start >= b_end for day, b_start, b_end in booked[room["name"]]):
                booked[room["name"]].append((s["day"], start, end))
                placed[i] = room["name"]
                break
        else:
            unassigned.append({"label": s["label"], "reason": "every room that fits is already booked at that time"})
    capacity = {r["name"]: r["capacity"] for r in rooms}
    assignments = [{"label": sessions[i]["label"], "room": placed[i], "day": sessions[i]["day"],
                    "start": sessions[i]["start"], "end": sessions[i]["end"], "students": sessions[i]["students"],
                    "room_capacity": capacity[placed[i]]} for i in sorted(placed, key=lambda i: (sessions[i]["day"], sessions[i]["start"], sessions[i]["label"]))]
    unassigned.sort(key=lambda u: u["label"])
    return {
        "sessions": len(sessions), "assigned": len(assignments), "unassigned_count": len(unassigned),
        "assignments": assignments, "unassigned": unassigned,
        "rooms_used": len({a["room"] for a in assignments}), "rooms": len(rooms),
        "method": "smallest free room that fits, biggest sessions first (a greedy plan, not a proven optimum)",
    }
