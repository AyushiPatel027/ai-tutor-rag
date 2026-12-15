"""Deterministic calculations behind the teacher records tools: class marks and attendance, weak and
at-risk students, syllabus pace, workload, task priority and reminders.

Plain arithmetic on app.records.models types: no database, no model. The tools give a model only the
finished JSON to explain, so the model never calculates, ranks or flags anyone.

Student ids in the output are opaque. The model is told never to repeat them; the app joins names back
on its own side. The thresholds below are an unreviewed BASELINE, like those in analytics/student.py:
review them with the school (especially the pass mark, which differs by board and standard).
"""
import statistics
from collections import defaultdict
from datetime import date, datetime, timedelta

from app.analytics import student as sa
from app.records.models import (
    ClassAssessment, ClassAttendanceDay, SyllabusUnit, TeacherPeriod, TeacherTask,
)

# --- marks -------------------------------------------------------------------------------------------
PASS_MARK = 35.0  # baseline; confirm with the school (boards use 33-35%)
PASS_RISK_MARGIN = 10.0  # latest result within this many points above the pass mark = "near the line"
BANDS = ((40.0, "below_40"), (60.0, "40_to_59"), (80.0, "60_to_79"), (101.0, "80_and_above"))
TOP_BOTTOM = 3
MAX_CLASSES = 6  # when a teacher has more classes than this, only the first are analysed per call

# --- syllabus ----------------------------------------------------------------------------------------
SOON_DAYS = 14

# --- workload ----------------------------------------------------------------------------------------
MAX_PERIODS_PER_DAY = 6
MAX_PERIODS_PER_WEEK = 30
BACK_TO_BACK_RUN = 4  # this many consecutive periods with no break is flagged
BACK_TO_BACK_GAP_MINUTES = 5
OVERDUE_TASKS_FLAG = 3

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _r(value: float | None, places: int = 1) -> float | None:
    return None if value is None else round(value, places)


def _percent(a: ClassAssessment) -> float | None:
    return a.to_assessment().percent


def _by_student(assessments: list[ClassAssessment]) -> dict[str, list[ClassAssessment]]:
    out: dict[str, list[ClassAssessment]] = defaultdict(list)
    for a in assessments:
        out[a.student_id].append(a)
    for rows in out.values():
        rows.sort(key=lambda r: r.on)
    return out


def _attendance_by_student(days: list[ClassAttendanceDay]) -> dict[str, list[ClassAttendanceDay]]:
    out: dict[str, list[ClassAttendanceDay]] = defaultdict(list)
    for d in days:
        out[d.student_id].append(d)
    return out


def _student_summary(rows: list[ClassAssessment]) -> dict | None:
    values = [p for p in (_percent(r) for r in rows) if p is not None]
    if not values:
        return None
    return {"average": sum(values) / len(values), "latest": values[-1], "exams": len(values),
            "slope": sa.trend_slope(values)}


# --- class marks ---------------------------------------------------------------------------------------


def exam_stats(assessments: list[ClassAssessment]) -> list[dict]:
    """Class-wide statistics for each exam, oldest first."""
    groups: dict[tuple[date, str], list[float]] = defaultdict(list)
    for a in assessments:
        p = _percent(a)
        if p is not None:
            groups[(a.on, a.exam_name)].append(p)
    out = []
    for (on, name), values in sorted(groups.items()):
        out.append({
            "exam": name, "date": on.isoformat(), "students": len(values),
            "mean": _r(sum(values) / len(values)), "median": _r(statistics.median(values)),
            "lowest": _r(min(values)), "highest": _r(max(values)),
            "pass_rate": _r(100.0 * sum(v >= PASS_MARK for v in values) / len(values)),
        })
    return out


def _distribution(latest: list[float]) -> dict[str, int]:
    counts = {label: 0 for _, label in BANDS}
    for v in latest:
        for limit, label in BANDS:
            if v < limit:
                counts[label] += 1
                break
    return counts


def _class_attendance(days: list[ClassAttendanceDay], today: date) -> dict:
    if not days:
        return {"has_data": False}
    per = _attendance_by_student(days)
    rates = {s: sa.attendance_stats([d.to_day() for d in rows], today)["overall_rate"] for s, rows in per.items()}
    counted = [d for d in days if d.status != "leave"]  # approved leave is not an absence
    overall = _r(100.0 * sum(d.status in ("present", "late") for d in counted) / len(counted)) if counted else None
    recent = [d for d in days if today - timedelta(days=29) <= d.on <= today]
    prior = [d for d in days if today - timedelta(days=59) <= d.on <= today - timedelta(days=30)]

    def rate(rows):
        rows = [d for d in rows if d.status != "leave"]
        return _r(100.0 * sum(d.status in ("present", "late") for d in rows) / len(rows)) if rows else None

    last, before = rate(recent), rate(prior)
    return {
        "has_data": True, "overall_rate": overall, "last_30_days_rate": last, "previous_30_days_rate": before,
        "change_points": _r(last - before) if None not in (last, before) else None,
        "students_below_threshold": sum(1 for v in rates.values() if v is not None and v < sa.ATTENDANCE_LOW),
        "threshold": sa.ATTENDANCE_LOW,
    }


def class_performance(assessments: list[ClassAssessment], attendance: list[ClassAttendanceDay], today: date) -> dict:
    exams = exam_stats(assessments)
    if not exams:
        return {"has_data": False}
    per_student = {s: _student_summary(rows) for s, rows in _by_student(assessments).items()}
    per_student = {s: v for s, v in per_student.items() if v}
    latest = [v["latest"] for v in per_student.values()]
    means = [e["mean"] for e in exams]
    slope = sa.trend_slope(means)
    lowest = min(exams, key=lambda e: e["mean"])
    return {
        "has_data": True,
        "students": len(per_student),
        "exams": exams,
        "latest_exam": exams[-1],
        "trend_per_exam": _r(slope),
        "direction": sa._direction(len(exams), slope),
        "lowest_exam": {"exam": lowest["exam"], "mean": lowest["mean"]},
        "latest_distribution": _distribution(latest),
        "below_pass": sum(v < PASS_MARK for v in latest),
        "near_pass_line": sum(PASS_MARK <= v < PASS_MARK + PASS_RISK_MARGIN for v in latest),
        "pass_mark": PASS_MARK,
        "attendance": _class_attendance(attendance, today),
    }


def marks_analysis(assessments: list[ClassAssessment]) -> dict:
    exams = exam_stats(assessments)
    if not exams:
        return {"has_data": False}
    summaries = {s: _student_summary(rows) for s, rows in _by_student(assessments).items()}
    summaries = {s: v for s, v in summaries.items() if v}
    ranked = sorted(summaries.items(), key=lambda kv: (-kv[1]["average"], kv[0]))
    averages = [v["average"] for v in summaries.values()]

    def entry(item):
        s, v = item
        return {"student_id": s, "average": _r(v["average"]), "latest": _r(v["latest"]), "exams": v["exams"]}

    n = min(TOP_BOTTOM, len(ranked))
    near = [s for s, v in sorted(summaries.items()) if v["latest"] < PASS_MARK + PASS_RISK_MARGIN]
    return {
        "has_data": True,
        "exams": exams,
        "class_average": _r(sum(averages) / len(averages)),
        "spread": _r(statistics.pstdev(averages)) if len(averages) > 1 else 0.0,
        "top_students": [entry(i) for i in ranked[:n]],
        "bottom_students": [entry(i) for i in ranked[::-1][:n]],
        "pass_risk": {"threshold": PASS_MARK + PASS_RISK_MARGIN, "student_ids": near, "count": len(near)},
        "improving": sum(1 for v in summaries.values() if v["exams"] >= sa.MIN_EXAMS_FOR_TREND and v["slope"] >= sa.TREND_STEP),
        "declining": sum(1 for v in summaries.values() if v["exams"] >= sa.MIN_EXAMS_FOR_TREND and v["slope"] <= -sa.TREND_STEP),
        "pass_mark": PASS_MARK,
    }


# --- weak and at-risk students --------------------------------------------------------------------------


def _student_flags(student_id, rows, days, today) -> dict | None:
    """The signals for one student, or None when nothing is wrong."""
    assessments = [r.to_assessment() for r in rows]
    stats, _ = sa.subject_stats(assessments)
    reasons = [r for s in stats for r in sa.weak_reasons(s)]
    outlook = sa.progress_outlook(assessments, [d.to_day() for d in days], today)
    band = outlook.get("band", "insufficient_data")
    att = sa.attendance_stats([d.to_day() for d in days], today)
    low_attendance = att["has_data"] and att["overall_rate"] < sa.ATTENDANCE_LOW
    if not (reasons or band in ("high", "medium") or low_attendance):
        return None
    summary = _student_summary(rows)
    direction = stats[0]["direction"] if stats else "not_enough_data"
    if band == "high" or summary["average"] < sa.WEAK_LATEST_BELOW or (
        summary["latest"] < sa.WEAK_LATEST_BELOW and direction == "declining"
    ):
        urgency = "high"
    else:
        urgency = "medium"
    signals = list(reasons)
    if low_attendance:
        signals.append(f"attendance is {att['overall_rate']:.0f}%, below {sa.ATTENDANCE_LOW:g}%")
    signals += [f["detail"] for f in outlook.get("factors", []) if f["factor"] in ("trend", "attendance_trend")]
    return {
        "student_id": student_id, "urgency": urgency, "outlook_band": band,
        "average": _r(summary["average"]), "latest": _r(summary["latest"]), "direction": direction,
        "attendance_rate": att.get("overall_rate"), "signals": list(dict.fromkeys(signals)),
    }


def weak_students(assessments: list[ClassAssessment], attendance: list[ClassAttendanceDay], today: date) -> dict:
    grouped = _by_student(assessments)
    if not grouped:
        return {"has_data": False}
    days = _attendance_by_student(attendance)
    flagged = [f for s, rows in grouped.items() if (f := _student_flags(s, rows, days.get(s, []), today))]
    flagged.sort(key=lambda f: (f["urgency"] != "high", f["average"], f["student_id"]))
    return {
        "has_data": True,
        "students": len(grouped),
        "flagged": flagged,
        "counts": {"high": sum(f["urgency"] == "high" for f in flagged),
                   "medium": sum(f["urgency"] == "medium" for f in flagged)},
        "not_enough_history": sum(1 for rows in grouped.values() if len(rows) < sa.MIN_EXAM_DATES_FOR_OUTLOOK),
    }


def class_outlook(assessments: list[ClassAssessment], attendance: list[ClassAttendanceDay], today: date) -> dict:
    """A progress risk band for every student (see analytics/student.progress_outlook)."""
    grouped = _by_student(assessments)
    if not grouped:
        return {"has_data": False}
    days = _attendance_by_student(attendance)
    bands: dict[str, str] = {}
    detail = []
    for s, rows in sorted(grouped.items()):
        out = sa.progress_outlook([r.to_assessment() for r in rows], [d.to_day() for d in days.get(s, [])], today)
        bands[s] = out["band"]
        if out["band"] in ("high", "medium"):
            detail.append({"student_id": s, "band": out["band"], "factors": [f["detail"] for f in out["factors"]]})
    detail.sort(key=lambda d: (d["band"] != "high", d["student_id"]))
    counts = {b: sum(1 for v in bands.values() if v == b) for b in ("high", "medium", "low", "insufficient_data")}
    return {"has_data": True, "students": len(bands), "counts": counts, "watch_list": detail}


def student_outlook(student_id: str, assessments, attendance, today: date) -> dict:
    rows = [a for a in assessments if a.student_id == student_id]
    if not rows:
        return {"has_data": False}
    days = [d.to_day() for d in attendance if d.student_id == student_id]
    out = sa.progress_outlook([r.to_assessment() for r in rows], days, today)
    return {**out, "student_id": student_id} if out.get("has_data") else out


# --- syllabus ------------------------------------------------------------------------------------------


def syllabus_status(units: list[SyllabusUnit], today: date) -> dict:
    if not units:
        return {"has_data": False}
    by_subject: dict[str, list[SyllabusUnit]] = defaultdict(list)
    for u in units:
        by_subject[u.subject].append(u)
    subjects = []
    for subject, rows in sorted(by_subject.items()):
        rows.sort(key=lambda u: u.planned_on)
        done = [u for u in rows if u.completed_on is not None]
        expected = [u for u in rows if u.planned_on <= today]
        overdue = [u for u in rows if u.completed_on is None and u.planned_on < today]
        soon = [u for u in rows if u.completed_on is None and today <= u.planned_on <= today + timedelta(days=SOON_DAYS)]
        pace = "behind" if overdue else "ahead" if len(done) > len(expected) else "on_track"
        subjects.append({
            "subject": subject, "units": len(rows), "completed": len(done),
            "percent_complete": _r(100.0 * len(done) / len(rows)),
            "expected_by_now": len(expected), "pace": pace,
            "overdue": [{"unit": u.unit, "planned_on": u.planned_on.isoformat(),
                         "days_overdue": (today - u.planned_on).days} for u in overdue],
            "due_soon": [{"unit": u.unit, "planned_on": u.planned_on.isoformat(),
                          "in_days": (u.planned_on - today).days} for u in soon],
        })
    return {"has_data": True, "as_of": today.isoformat(), "subjects": subjects}


# --- workload ---------------------------------------------------------------------------------------------


def _minutes(t) -> int:
    return t.hour * 60 + t.minute


def workload(periods: list[TeacherPeriod], tasks: list[TeacherTask], today: date) -> dict:
    if not periods and not tasks:
        return {"has_data": False}
    by_day: dict[int, list[TeacherPeriod]] = defaultdict(list)
    for p in periods:
        by_day[p.weekday].append(p)
    days = []
    flags: list[dict] = []
    for weekday in sorted(by_day):
        rows = sorted(by_day[weekday], key=lambda p: p.start)
        longest = run = 1
        breaks = 0
        for prev, cur in zip(rows, rows[1:]):
            if _minutes(cur.start) - _minutes(prev.end) <= BACK_TO_BACK_GAP_MINUTES:
                run += 1
            else:
                run = 1
                breaks += 1
            longest = max(longest, run)
        days.append({"day": WEEKDAYS[weekday], "periods": len(rows), "longest_run_without_a_break": longest, "breaks": breaks})
        if len(rows) > MAX_PERIODS_PER_DAY:
            flags.append({"flag": "heavy_day", "detail": f"{WEEKDAYS[weekday]} has {len(rows)} periods (the guide limit is {MAX_PERIODS_PER_DAY})"})
        if longest >= BACK_TO_BACK_RUN:
            flags.append({"flag": "no_breaks", "detail": f"{WEEKDAYS[weekday]}: {longest} periods in a row with no break"})
    total = len(periods)
    if total > MAX_PERIODS_PER_WEEK:
        flags.append({"flag": "heavy_week", "detail": f"{total} periods a week (the guide limit is {MAX_PERIODS_PER_WEEK})"})
    open_tasks = [t for t in tasks if t.status != "done"]
    overdue = [t for t in open_tasks if t.due_on is not None and t.due_on < today]
    week_end = today + timedelta(days=6)
    due_week = [t for t in open_tasks if t.due_on is not None and today <= t.due_on <= week_end]
    if len(overdue) >= OVERDUE_TASKS_FLAG:
        flags.append({"flag": "overdue_tasks", "detail": f"{len(overdue)} tasks are overdue"})
    busiest = max(days, key=lambda d: d["periods"]) if days else None
    return {
        "has_data": True,
        "periods_per_week": total,
        "days": days,
        "busiest_day": busiest["day"] if busiest else None,
        "classes": sorted({p.class_name for p in periods}),
        "subjects": sorted({p.subject for p in periods}),
        "tasks": {"open": len(open_tasks), "overdue": len(overdue), "due_in_the_next_7_days": len(due_week),
                  "estimated_minutes_open": sum(t.estimated_minutes for t in open_tasks)},
        "limits": {"periods_per_day": MAX_PERIODS_PER_DAY, "periods_per_week": MAX_PERIODS_PER_WEEK},
        "flags": flags,
    }


# --- task priority and reminders ----------------------------------------------------------------------------

_IMPORTANCE_POINTS = {"high": 30, "normal": 10, "low": 0}


def _urgency(task: TeacherTask, today: date) -> tuple[int, str, str]:
    """(points, bucket, plain-language reason)."""
    if task.due_on is None:
        return 0, "no_date", "No due date"
    days = (task.due_on - today).days
    if days < 0:
        return 100 + min(-days, 10) * 2, "overdue", f"Overdue by {-days} day{'s' if days != -1 else ''}"
    if days == 0:
        return 80, "today", "Due today"
    if days == 1:
        return 60, "this_week", "Due tomorrow"
    if days <= 3:
        return 40, "this_week", f"Due in {days} days"
    if days <= 7:
        return 20, "this_week", f"Due in {days} days"
    return 5, "later", f"Due in {days} days"


def prioritize_tasks(tasks: list[TeacherTask], today: date) -> dict:
    open_tasks = [t for t in tasks if t.status != "done"]
    if not tasks:
        return {"has_data": False}
    ranked = []
    for t in open_tasks:
        points, bucket, reason = _urgency(t, today)
        points += _IMPORTANCE_POINTS.get(t.importance, 10)
        why = reason + (", high importance" if t.importance == "high" else ", low importance" if t.importance == "low" else "")
        ranked.append((points, t, bucket, why))
    ranked.sort(key=lambda r: (-r[0], r[1].estimated_minutes, r[1].title))
    items = [{"rank": i, "title": t.title, "due": t.due_on.isoformat() if t.due_on else "", "bucket": bucket,
              "rationale": why, "estimated_minutes": t.estimated_minutes}
             for i, (_, t, bucket, why) in enumerate(ranked, start=1)]
    return {
        "has_data": True,
        "open_tasks": len(items),
        "overdue": sum(i["bucket"] == "overdue" for i in items),
        "due_today": sum(i["bucket"] == "today" for i in items),
        "minutes_overdue_and_today": sum(i["estimated_minutes"] for i in items if i["bucket"] in ("overdue", "today")),
        "tasks": items,
    }


def teacher_reminders(periods: list[TeacherPeriod], tasks: list[TeacherTask], now: datetime,
                      lead_minutes: int, days: int) -> dict:
    """Class reminders for periods that have not started, and task reminders for what falls due, over the
    next `days` days (today counts as day one). `now` must be timezone-aware, in the school's time zone."""
    items = []
    for offset in range(days):
        day = now.date() + timedelta(days=offset)
        for p in periods:
            if p.weekday != day.weekday():
                continue
            start = datetime.combine(day, p.start, tzinfo=now.tzinfo)
            if start <= now:
                continue
            items.append({
                "kind": "class", "title": f"{p.subject} - {p.class_name}", "when": start.isoformat(timespec="minutes"),
                "remind_at": max(start - timedelta(minutes=lead_minutes), now).isoformat(timespec="minutes"),
                "detail": p.room,
            })
    horizon = now.date() + timedelta(days=days - 1)
    for t in tasks:
        if t.status == "done" or t.due_on is None or t.due_on > horizon:
            continue
        due = datetime.combine(t.due_on, datetime.min.time().replace(hour=8), tzinfo=now.tzinfo)
        items.append({
            "kind": "task", "title": t.title, "when": t.due_on.isoformat(),
            "remind_at": max(due, now).isoformat(timespec="minutes"),
            "detail": "overdue" if t.due_on < now.date() else "due today" if t.due_on == now.date() else "due soon",
        })
    items.sort(key=lambda i: (i["remind_at"], i["kind"], i["title"]))
    return {"lead_minutes": lead_minutes, "days": days, "reminders": items, "count": len(items), "delivery": "not_sent"}
