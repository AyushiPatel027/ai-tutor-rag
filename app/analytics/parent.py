"""Deterministic calculations behind the parent tools: a child's progress, marks, attendance alerts, fee /
exam / event reminders, upcoming events and behavior notes.

Plain arithmetic on app.records.models types: no database, no model. A child's marks and attendance reuse
the Student calculations (analytics/student.py), so a parent and the child's own app tell the same story.
Thresholds are the same unreviewed baseline as there; the alert thresholds below must be reviewed too.
"""
import math
from collections import Counter
from datetime import date, timedelta

from app.analytics import student as sa
from app.records.models import Assessment, AttendanceDay, CalendarItem, ChildRemark, FeeInvoice

RECENT_RESULTS = 12
CONSECUTIVE_ABSENCES_ALERT = 3
WEEKDAY_PATTERN_MIN = 3  # at least this many absences, and at least half of them on one weekday
PATTERN_WINDOW_DAYS = 56
BEHAVIOR_WINDOW_DAYS = 90
MAX_REMARKS = 8
REMARK_CHARS = 240
EVENT_DESCRIPTION_CHARS = 300
DEFAULT_HORIZON_DAYS = 14
DEFAULT_LEAD_DAYS = 2
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_LEVEL_ORDER = {"alert": 0, "watch": 1, "info": 2}


def _r(value: float | None, places: int = 1) -> float | None:
    return None if value is None else round(value, places)


# --- marks and progress ------------------------------------------------------------------------------------


def marks_overview(assessments: list[Assessment]) -> dict:
    stats, ignored = sa.subject_stats(assessments)
    if not stats:
        return {"has_data": False}
    results = sorted(
        ({"subject": a.subject, "exam": a.exam_name, "date": a.on.isoformat(), "percent": _r(a.percent)}
         for a in assessments if a.percent is not None),
        key=lambda r: (r["date"], r["subject"]),
    )
    return {
        "has_data": True,
        "subjects": stats,
        "recent_results": results[-RECENT_RESULTS:],
        "overall_average": _r(sum(s["average"] for s in stats) / len(stats)),
        "ignored_records": ignored,
    }


def child_progress(assessments: list[Assessment], attendance: list[AttendanceDay], today: date) -> dict:
    weak = sa.weak_subject_analysis(assessments)
    if not weak["has_data"]:
        return {"has_data": False}
    outlook = sa.progress_outlook(assessments, attendance, today)
    return {
        "has_data": True,
        "subjects": weak["subjects"],
        "weak_subjects": weak["weak_subjects"],
        "strong_subjects": weak["strong_subjects"],
        "overall_average": weak["overall_average"],
        "outlook": {"band": outlook["band"], "factors": outlook["factors"]},
        "attendance": outlook["metrics"]["attendance"],
    }


# --- attendance alerts ---------------------------------------------------------------------------------------


def attendance_alerts(days: list[AttendanceDay], today: date) -> dict:
    stats = sa.attendance_stats(days, today)
    if not stats["has_data"]:
        return {"has_data": False}
    alerts: list[dict] = []
    rate = stats["overall_rate"]
    if rate is not None:
        if rate < sa.ATTENDANCE_LOW:
            alerts.append({"level": "alert", "message": f"Attendance is {rate:.0f}%, below {sa.ATTENDANCE_LOW:g}%."})
        elif rate < sa.ATTENDANCE_WATCH:
            alerts.append({"level": "watch", "message": f"Attendance is {rate:.0f}%, below {sa.ATTENDANCE_WATCH:g}%."})
    change = stats["change_points"]
    if change is not None and change <= -sa.ATTENDANCE_DROP_POINTS:
        alerts.append({"level": "watch", "message": f"Attendance dropped by {abs(change):.0f} points in the last 30 days."})

    recent = sorted((d for d in days if today - timedelta(days=29) <= d.on <= today), key=lambda d: d.on)
    run = best = 0
    run_end = None
    for d in recent:
        if d.status == "absent":
            run += 1
            if run > best:
                best, run_end = run, d.on
        elif not d.excused:  # approved leave neither extends nor breaks a run of absences
            run = 0
    if best >= CONSECUTIVE_ABSENCES_ALERT:
        alerts.append({"level": "alert", "message": f"{best} school days absent in a row (ending {run_end.isoformat()})."})

    absences = [d for d in days if d.status == "absent" and today - timedelta(days=PATTERN_WINDOW_DAYS - 1) <= d.on <= today]
    if len(absences) >= WEEKDAY_PATTERN_MIN:
        weekday, count = Counter(d.on.weekday() for d in absences).most_common(1)[0]
        if count >= WEEKDAY_PATTERN_MIN and count >= math.ceil(len(absences) / 2):
            alerts.append({"level": "info", "message": f"{count} of the last {len(absences)} absences fell on a {WEEKDAYS[weekday]}."})

    if not alerts:
        alerts.append({"level": "info", "message": "No attendance concerns in the recorded days."})
    alerts.sort(key=lambda a: _LEVEL_ORDER[a["level"]])
    return {
        "has_data": True,
        "overall_rate": stats["overall_rate"],
        "last_30_days_rate": stats["last_30_days_rate"],
        "previous_30_days_rate": stats["previous_30_days_rate"],
        "change_points": stats["change_points"],
        "absent_days_last_30": stats["absent_days_last_30"],
        "days_recorded": stats["days_recorded"],
        "alerts": alerts,
    }


# --- fee / exam / event reminders and event notices ------------------------------------------------------------


def fee_exam_event_reminders(
    invoices: list[FeeInvoice], calendar: list[CalendarItem], today: date,
    horizon_days: int = DEFAULT_HORIZON_DAYS, lead_days: int = DEFAULT_LEAD_DAYS,
) -> dict:
    """What a parent should be reminded of in the next `horizon_days` days, and from which day. Overdue fees
    are reminded straight away. Reminders are only worked out here: the app sends them."""
    items: list[dict] = []
    for inv in invoices:
        if not inv.is_open:
            continue
        days_to_due = (inv.due_on - today).days
        if days_to_due < 0:
            n = -days_to_due
            items.append({"kind": "fee", "title": f"Fee invoice {inv.invoice_no}", "when": inv.due_on.isoformat(),
                          "remind_on": today.isoformat(),
                          "detail": f"Overdue by {n} day{'s' if n != 1 else ''}; balance {inv.balance:.2f}"})
        elif days_to_due <= horizon_days:
            detail = "Due today" if days_to_due == 0 else f"Due in {days_to_due} day{'s' if days_to_due != 1 else ''}"
            items.append({"kind": "fee", "title": f"Fee invoice {inv.invoice_no}", "when": inv.due_on.isoformat(),
                          "remind_on": max(today, inv.due_on - timedelta(days=lead_days)).isoformat(),
                          "detail": f"{detail}; balance {inv.balance:.2f}"})
    for c in calendar:
        if today <= c.starts_on <= today + timedelta(days=horizon_days):
            items.append({"kind": c.kind, "title": c.title, "when": c.starts_on.isoformat(),
                          "remind_on": max(today, c.starts_on - timedelta(days=lead_days)).isoformat(),
                          "detail": c.location})
    items.sort(key=lambda i: (i["remind_on"], i["when"], i["kind"], i["title"]))
    return {
        "horizon_days": horizon_days, "lead_days": lead_days, "count": len(items),
        "fees_overdue": sum(i["kind"] == "fee" and i["detail"].startswith("Overdue") for i in items),
        "fees_due_soon": sum(i["kind"] == "fee" and not i["detail"].startswith("Overdue") for i in items),
        "exams": sum(i["kind"] == "exam" for i in items), "events": sum(i["kind"] == "event" for i in items),
        "items": items, "delivery": "not_sent",
    }


def upcoming_events(calendar: list[CalendarItem], today: date, days: int = 30) -> dict:
    rows = [c for c in calendar if today <= c.starts_on <= today + timedelta(days=days)]
    if not rows:
        return {"has_data": False}
    return {
        "has_data": True, "as_of": today.isoformat(), "window_days": days,
        "events": [
            {"title": c.title, "kind": c.kind, "starts_on": c.starts_on.isoformat(),
             "ends_on": c.ends_on.isoformat() if c.ends_on else "", "location": c.location,
             "description": c.description[:EVENT_DESCRIPTION_CHARS], "in_days": (c.starts_on - today).days}
            for c in sorted(rows, key=lambda c: c.starts_on)
        ],
    }


# --- behavior notes ----------------------------------------------------------------------------------------------


def behavior_summary(remarks: list[ChildRemark], today: date) -> dict:
    """Teacher notes about conduct (topics DISCIPLINE and GENERAL) from the last 90 days. The note text is free
    text written by staff: it is trimmed, and the narrating model is told to treat it as data only."""
    start = today - timedelta(days=BEHAVIOR_WINDOW_DAYS)
    rows = sorted((r for r in remarks if r.topic in ("DISCIPLINE", "GENERAL") and start <= r.on <= today),
                  key=lambda r: r.on, reverse=True)
    if not rows:
        return {"has_data": False}
    last30 = today - timedelta(days=30)
    discipline = [r for r in rows if r.topic == "DISCIPLINE"]
    return {
        "has_data": True, "window_days": BEHAVIOR_WINDOW_DAYS,
        "discipline_notes": len(discipline),
        "other_notes": len(rows) - len(discipline),
        "discipline_last_30_days": sum(r.on >= last30 for r in discipline),
        "discipline_before_that": sum(r.on < last30 for r in discipline),
        "recent": [{"date": r.on.isoformat(), "topic": r.topic.lower(), "text": r.body[:REMARK_CHARS]}
                   for r in rows[:MAX_REMARKS]],
    }
