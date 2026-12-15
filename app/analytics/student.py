"""Deterministic calculations behind the student records tools.

Everything here is plain arithmetic on app.records.models types: no database, no model. The
tools compute these numbers in code and give the model only the finished JSON to explain, so
the model never calculates, ranks or changes a number ("compute with code, narrate with the LLM").

The thresholds below are a heuristic BASELINE chosen for readability, not fitted to data. They
must be reviewed against the school's real marks before the risk bands are shown to families.
"""
from collections import defaultdict
from datetime import date, datetime, timedelta

from app.records.models import Assessment, AttendanceDay, TimetableSlot

# --- weak-subject rules ---------------------------------------------------------------------
WEAK_AVERAGE_BELOW = 50.0
WEAK_LATEST_BELOW = 40.0
FALLING_LATEST_BELOW = 65.0  # a falling subject only counts as weak if it is also not strong
STRONG_AVERAGE_AT_LEAST = 75.0
TREND_STEP = 2.0  # points per exam: at or beyond this the direction is improving/declining
MIN_EXAMS_FOR_TREND = 3
RECENT_WINDOW = 3

# --- progress-risk rules (points add up; see progress_outlook) ------------------------------
MIN_EXAM_DATES_FOR_OUTLOOK = 3
ATTENDANCE_LOW = 75.0
ATTENDANCE_WATCH = 85.0
ATTENDANCE_DROP_POINTS = 10.0
OVERALL_LOW = 40.0
OVERALL_WATCH = 55.0
HIGH_AT_POINTS = 4
MEDIUM_AT_POINTS = 2


def _r(value: float | None, places: int = 1) -> float | None:
    return None if value is None else round(value, places)


def trend_slope(values: list[float]) -> float:
    """Least-squares slope of `values` against their position (percentage points per step)."""
    n = len(values)
    if n < 2:
        return 0.0
    mean_x = (n - 1) / 2
    mean_y = sum(values) / n
    denominator = sum((i - mean_x) ** 2 for i in range(n))
    return sum((i - mean_x) * (v - mean_y) for i, v in enumerate(values)) / denominator


def _direction(exams: int, slope: float) -> str:
    if exams < MIN_EXAMS_FOR_TREND:
        return "not_enough_data"
    if slope >= TREND_STEP:
        return "improving"
    if slope <= -TREND_STEP:
        return "declining"
    return "steady"


def subject_stats(assessments: list[Assessment]) -> tuple[list[dict], int]:
    """Per-subject statistics, plus how many records were unusable and ignored."""
    by_subject: dict[str, list[tuple[date, float]]] = defaultdict(list)
    ignored = 0
    for a in assessments:
        pct = a.percent
        if pct is None:
            ignored += 1
            continue
        by_subject[a.subject].append((a.on, pct))

    stats = []
    for subject, rows in by_subject.items():
        values = [pct for _, pct in sorted(rows, key=lambda r: r[0])]
        slope = trend_slope(values)
        recent = values[-RECENT_WINDOW:]
        stats.append(
            {
                "subject": subject,
                "exams": len(values),
                "average": _r(sum(values) / len(values)),
                "latest": _r(values[-1]),
                "best": _r(max(values)),
                "worst": _r(min(values)),
                "recent_average": _r(sum(recent) / len(recent)),
                "trend_per_exam": _r(slope),
                "direction": _direction(len(values), slope),
            }
        )
    return sorted(stats, key=lambda s: (s["average"], s["subject"])), ignored


def weak_reasons(stat: dict) -> list[str]:
    reasons = []
    if stat["average"] < WEAK_AVERAGE_BELOW:
        reasons.append(f"average is below {WEAK_AVERAGE_BELOW:g}%")
    if stat["latest"] < WEAK_LATEST_BELOW:
        reasons.append(f"latest result is below {WEAK_LATEST_BELOW:g}%")
    if stat["direction"] == "declining" and stat["latest"] < FALLING_LATEST_BELOW:
        reasons.append("results have been falling over recent exams")
    return reasons


def weak_subject_analysis(assessments: list[Assessment], subject: str | None = None) -> dict:
    stats, ignored = subject_stats(assessments)
    if subject:
        wanted = subject.strip().lower()
        stats = [s for s in stats if s["subject"].lower() == wanted]
    if not stats:
        return {"has_data": False}

    weak = []
    for s in stats:
        reasons = weak_reasons(s)
        if reasons:
            weak.append({**s, "reasons": reasons})
    weak_names = {w["subject"] for w in weak}
    all_values = [s["average"] for s in stats]
    return {
        "has_data": True,
        "subjects": stats,
        "weak_subjects": weak,
        "strong_subjects": [
            s["subject"]
            for s in stats
            if s["average"] >= STRONG_AVERAGE_AT_LEAST and s["subject"] not in weak_names
        ],
        "overall_average": _r(sum(all_values) / len(all_values)),
        "ignored_records": ignored,
    }


def attendance_stats(days: list[AttendanceDay], today: date) -> dict:
    if not days:
        return {"has_data": False}

    def rate(rows: list[AttendanceDay]) -> float | None:
        counted = [d for d in rows if not d.excused]  # approved leave is not an absence
        return _r(100.0 * sum(d.attended for d in counted) / len(counted)) if counted else None

    recent = [d for d in days if today - timedelta(days=29) <= d.on <= today]
    prior = [d for d in days if today - timedelta(days=59) <= d.on <= today - timedelta(days=30)]
    last_rate, prior_rate = rate(recent), rate(prior)
    return {
        "has_data": True,
        "days_recorded": len(days),
        "overall_rate": rate(days),
        "last_30_days_rate": last_rate,
        "previous_30_days_rate": prior_rate,
        "change_points": _r(last_rate - prior_rate) if None not in (last_rate, prior_rate) else None,
        "absent_days_last_30": sum(not d.attended and not d.excused for d in recent),
    }


def progress_outlook(
    assessments: list[Assessment], attendance: list[AttendanceDay], today: date
) -> dict:
    """A risk BAND (low / medium / high / insufficient_data) with the factors behind it.

    Deliberately not a percentage or a predicted mark: with a handful of exams per student a
    number would suggest precision that is not there. The band is a prompt for a conversation.
    """
    stats, ignored = subject_stats(assessments)
    if not stats:
        return {"has_data": False}

    # Overall average per exam date, oldest first, across subjects.
    per_date: dict[date, list[float]] = defaultdict(list)
    for a in assessments:
        pct = a.percent
        if pct is not None:
            per_date[a.on].append(pct)
    series = [sum(v) / len(v) for _, v in sorted(per_date.items())]
    slope = trend_slope(series)
    attendance_info = attendance_stats(attendance, today)
    metrics = {
        "exam_dates": len(series),
        "latest_overall": _r(series[-1]),
        "overall_trend_per_exam": _r(slope),
        "subjects_below_40": sum(s["latest"] < 40 for s in stats),
        "attendance": attendance_info,
        "ignored_records": ignored,
    }

    if len(series) < MIN_EXAM_DATES_FOR_OUTLOOK:
        return {
            "has_data": True,
            "band": "insufficient_data",
            "factors": [
                {
                    "factor": "history",
                    "detail": f"only {len(series)} exam date(s) recorded; at least "
                    f"{MIN_EXAM_DATES_FOR_OUTLOOK} are needed to see a trend",
                }
            ],
            "metrics": metrics,
        }

    points, factors = 0, []

    latest = series[-1]
    if latest < OVERALL_LOW:
        points += 2
        factors.append({"factor": "marks", "detail": f"latest overall result is {latest:.0f}%, below {OVERALL_LOW:g}%"})
    elif latest < OVERALL_WATCH:
        points += 1
        factors.append({"factor": "marks", "detail": f"latest overall result is {latest:.0f}%, below {OVERALL_WATCH:g}%"})

    if slope <= -3.0:
        points += 2
        factors.append({"factor": "trend", "detail": f"overall results are falling by about {abs(slope):.1f} points per exam"})
    elif slope <= -1.0:
        points += 1
        factors.append({"factor": "trend", "detail": f"overall results are slipping by about {abs(slope):.1f} points per exam"})

    if attendance_info["has_data"]:
        overall_rate = attendance_info["overall_rate"]
        if overall_rate < ATTENDANCE_LOW:
            points += 2
            factors.append({"factor": "attendance", "detail": f"attendance is {overall_rate:.0f}%, below {ATTENDANCE_LOW:g}%"})
        elif overall_rate < ATTENDANCE_WATCH:
            points += 1
            factors.append({"factor": "attendance", "detail": f"attendance is {overall_rate:.0f}%, below {ATTENDANCE_WATCH:g}%"})
        change = attendance_info["change_points"]
        if change is not None and change <= -ATTENDANCE_DROP_POINTS:
            points += 1
            factors.append({"factor": "attendance_trend", "detail": f"attendance dropped by {abs(change):.0f} points in the last 30 days"})

    if metrics["subjects_below_40"] >= 2:
        points += 1
        factors.append({"factor": "subjects", "detail": f"{metrics['subjects_below_40']} subjects are below 40% in the latest exam"})

    band = "high" if points >= HIGH_AT_POINTS else "medium" if points >= MEDIUM_AT_POINTS else "low"
    return {"has_data": True, "band": band, "factors": factors, "metrics": metrics}


def upcoming_reminders(
    slots: list[TimetableSlot], now: datetime, lead_minutes: int, days: int
) -> list[dict]:
    """Class reminders for periods that have not started yet, over the next `days` days
    (today counts as day one). `now` must be timezone-aware, in the school's time zone."""
    reminders = []
    for offset in range(days):
        day = now.date() + timedelta(days=offset)
        for slot in slots:
            if slot.weekday != day.weekday():
                continue
            start = datetime.combine(day, slot.start, tzinfo=now.tzinfo)
            if start <= now:
                continue
            remind_at = max(start - timedelta(minutes=lead_minutes), now)
            reminders.append(
                {
                    "subject": slot.subject,
                    "start": start.isoformat(timespec="minutes"),
                    "end": datetime.combine(day, slot.end, tzinfo=now.tzinfo).isoformat(timespec="minutes"),
                    "remind_at": remind_at.isoformat(timespec="minutes"),
                    "room": slot.room,
                    "teacher": slot.teacher,
                }
            )
    return sorted(reminders, key=lambda r: r["start"])
