"""Deterministic calculations behind the admin records tools: school-wide results, weak students, staff
attendance and workload, syllabus pace, fees, admissions, participation, behaviour counts and a demand forecast.

Plain arithmetic on app.records.models types: no database, no model. Class-level marks reuse
app.analytics.teacher so a principal, a teacher and a student all see the same numbers. The thresholds are an
unreviewed BASELINE: review them with the school.

Privacy: student and staff ids are opaque and appear only where an administrator needs to follow up (the app
joins names back). Remark text is never read here, only counted.
"""
import statistics
from collections import defaultdict
from datetime import date, timedelta

from app.analytics import student as sa
from app.analytics import teacher as ta
from app.records.models import (
    AdmissionRecord, ClassAssessment, ClassAttendanceDay, EventParticipation, SchoolClass, SchoolInvoice,
    LessonRecord, SchoolRemark, StaffAssignment, StaffAttendanceDay, SyllabusUnit,
)

MAX_CLASSES = 60  # classes analysed per call
LISTED = 25  # students or staff listed by id in one answer; the counts always cover everyone
MIN_GROUP = 3  # a class-subject needs this many students to be called a focus area
FOCUS_MEAN_BELOW = 60.0  # a class-subject below this mean, with a student under the pass mark, or falling, needs attention

STAFF_ATTENDANCE_LOW = 90.0
STAFF_ABSENT_RUN = 3
STAFF_WEEKDAY_MIN_ABSENCES = 3
STAFF_WEEKDAY_SHARE = 0.6
STAFF_DROP_POINTS = 10.0

MAX_PERIODS_PER_WEEK = ta.MAX_PERIODS_PER_WEEK
MAX_CLASSES_PER_TEACHER = 6
LIGHT_LOAD_SHARE = 0.5  # under this share of the median load counts as light

PARTICIPATION_LOW = 50.0
BEHAVIOUR_WINDOW_DAYS = 90
DISCIPLINE_REPEAT = 3

FEE_COLLECTION_LOW = 80.0
LESSON_GRACE_DAYS = 3  # delivered within this many days of the planned date is on time; not delivered within it is not yet overdue
LESSON_RATE_LOW = 70.0
LESSON_OVERDUE_FLAG = 3
MIN_YEARS_FOR_FORECAST = 3

_r = ta._r


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _rate(rows, ok) -> float | None:
    return _r(100.0 * sum(1 for r in rows if ok(r)) / len(rows)) if rows else None


# --- results, school-wide ---------------------------------------------------------------------------------


def _split(assessments: list[ClassAssessment]) -> dict[str, list[ClassAssessment]]:
    out: dict[str, list[ClassAssessment]] = defaultdict(list)
    for a in assessments:
        out[a.subject].append(a)
    return out


def _subject_latest(assessments: list[ClassAssessment]) -> dict[str, dict[str, float]]:
    """{student_id: {subject: that student's latest percent in the subject}}. A student's marks are only ever
    compared within one subject: the 'latest' of a mixed list is whichever subject happened to be marked last."""
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for subject, rows in _split(assessments).items():
        for student, srows in ta._by_student(rows).items():
            p = [v for v in (ta._percent(r) for r in srows) if v is not None]
            if p:
                out[student][subject] = p[-1]
    return out


def class_overview(classes: list[tuple[SchoolClass, list[ClassAssessment], list[ClassAttendanceDay]]], today: date) -> dict:
    rows = []
    for cls, assessments, attendance in classes:
        r = ta.class_performance(assessments, attendance, today)
        if not r["has_data"]:
            continue
        latest = _subject_latest(assessments)
        below = {s for s, subs in latest.items() if any(v < ta.PASS_MARK for v in subs.values())}
        near = {s for s, subs in latest.items() if s not in below
                and any(ta.PASS_MARK <= v < ta.PASS_MARK + ta.PASS_RISK_MARGIN for v in subs.values())}
        att = r["attendance"]
        rows.append({
            "class_id": cls.class_id, "class_name": cls.class_name, "students": r["students"],
            "latest_exam": r["latest_exam"]["exam"], "latest_mean": r["latest_exam"]["mean"],
            "latest_pass_rate": r["latest_exam"]["pass_rate"], "trend_per_exam": r["trend_per_exam"],
            "direction": r["direction"], "below_pass": len(below), "near_pass_line": len(near),
            "attendance_rate": att.get("overall_rate") if att["has_data"] else None,
        })
    if not rows:
        return {"has_data": False}
    students = sum(r["students"] for r in rows)
    ranked = sorted(rows, key=lambda r: (r["latest_mean"], r["class_id"]))
    n = min(3, len(rows))

    def brief(r):
        return {"class_name": r["class_name"], "latest_mean": r["latest_mean"]}

    return {
        "has_data": True,
        "classes": rows,
        "school": {
            "classes": len(rows), "students": students, "pass_mark": ta.PASS_MARK,
            "latest_mean": _r(sum(r["latest_mean"] * r["students"] for r in rows) / students),
            "below_pass": sum(r["below_pass"] for r in rows),
            "near_pass_line": sum(r["near_pass_line"] for r in rows),
            "declining_classes": sum(r["direction"] == "declining" for r in rows),
        },
        "lowest_classes": [brief(r) for r in ranked[:n]],
        "highest_classes": [brief(r) for r in ranked[::-1][:n]],
    }


def marks_overview(classes: list[tuple[SchoolClass, list[ClassAssessment], list[ClassAttendanceDay]]]) -> dict:
    per_class = []
    everything: list[ClassAssessment] = []
    for cls, assessments, _ in classes:
        r = ta.marks_analysis(assessments)
        if not r["has_data"]:
            continue
        everything += assessments
        improving, declining, at_risk = set(), set(), set()
        for subject, rows in _split(assessments).items():
            for student, srows in ta._by_student(rows).items():
                summary = ta._student_summary(srows)
                if not summary:
                    continue
                if summary["latest"] < ta.PASS_MARK + ta.PASS_RISK_MARGIN:
                    at_risk.add(student)
                if summary["exams"] >= sa.MIN_EXAMS_FOR_TREND:
                    if summary["slope"] >= sa.TREND_STEP:
                        improving.add(student)
                    elif summary["slope"] <= -sa.TREND_STEP:
                        declining.add(student)
        per_class.append({
            "class_id": cls.class_id, "class_name": cls.class_name, "class_average": r["class_average"],
            "spread": r["spread"], "students_improving_in_a_subject": len(improving),
            "students_declining_in_a_subject": len(declining), "pass_risk_count": len(at_risk),
        })
    if not per_class:
        return {"has_data": False}
    ranked = sorted(per_class, key=lambda r: (-r["class_average"], r["class_id"]))
    widest = max(per_class, key=lambda r: (r["spread"], r["class_id"]))
    return {
        "has_data": True, "classes": per_class,
        # `students` in exam_stats counts marks; with several subjects per exam that is marks, not students
        "school_exams": [{**{k: v for k, v in e.items() if k != "students"}, "marks": e["students"]} for e in ta.exam_stats(everything)],
        "school_average": _r(_mean([r["class_average"] for r in per_class])),
        "highest_average": {"class_name": ranked[0]["class_name"], "average": ranked[0]["class_average"]},
        "lowest_average": {"class_name": ranked[-1]["class_name"], "average": ranked[-1]["class_average"]},
        "widest_spread": {"class_name": widest["class_name"], "spread": widest["spread"]},
        "pass_risk_total": sum(r["pass_risk_count"] for r in per_class),
        "pass_mark": ta.PASS_MARK,
    }


def _subject_rows(assessments: list[ClassAssessment]) -> dict[str, dict[str, list[ClassAssessment]]]:
    """{subject: {student_id: that student's marks in the subject, oldest first}}"""
    out: dict[str, dict[str, list[ClassAssessment]]] = defaultdict(lambda: defaultdict(list))
    for a in assessments:
        out[a.subject][a.student_id].append(a)
    for students in out.values():
        for rows in students.values():
            rows.sort(key=lambda r: r.on)
    return out


def _latest_percents(students: dict[str, list[ClassAssessment]]) -> list[float]:
    out = []
    for rows in students.values():
        p = [v for v in (ta._percent(r) for r in rows) if v is not None]
        if p:
            out.append(p[-1])
    return out


def subject_insights(classes: list[tuple[SchoolClass, list[ClassAssessment], list[ClassAttendanceDay]]]) -> dict:
    cells: dict[str, dict[str, list[float]]] = defaultdict(dict)
    all_rows: dict[str, list[ClassAssessment]] = defaultdict(list)
    for cls, assessments, _ in classes:
        for subject, students in _subject_rows(assessments).items():
            latest = _latest_percents(students)
            if latest:
                cells[subject][cls.class_name] = latest
            all_rows[subject] += [r for rows in students.values() for r in rows]
    if not cells:
        return {"has_data": False}
    subjects = []
    for subject, by_class in cells.items():
        everyone = [v for vals in by_class.values() for v in vals]
        exams = ta.exam_stats(all_rows[subject])
        slope = sa.trend_slope([e["mean"] for e in exams])
        means = {name: _r(_mean(vals)) for name, vals in by_class.items()}
        low, high = min(means.items(), key=lambda kv: (kv[1], kv[0])), max(means.items(), key=lambda kv: (kv[1], kv[0]))
        subjects.append({
            "subject": subject, "students": len(everyone), "school_mean": _r(_mean(everyone)),
            "pass_rate": _rate(everyone, lambda v: v >= ta.PASS_MARK),
            "trend_per_exam": _r(slope), "direction": sa._direction(len(exams), slope),
            "classes": [{"class_name": n, "mean": m, "students": len(by_class[n])} for n, m in sorted(means.items())],
            "weakest_class": {"class_name": low[0], "mean": low[1]},
            "strongest_class": {"class_name": high[0], "mean": high[1]},
            "gap_between_classes": _r(high[1] - low[1]),
        })
    subjects.sort(key=lambda s: (s["school_mean"], s["subject"]))
    return {"has_data": True, "subjects": subjects, "weakest_subjects": [s["subject"] for s in subjects[:3]],
            "pass_mark": ta.PASS_MARK}


_BAND_RANK = {"high": 3, "medium": 2, "low": 1, "insufficient_data": 0}


def weak_overview(classes, today: date) -> dict:
    """Weak and at-risk students, judged subject by subject (a student is flagged if any subject is a concern)
    and merged, so one subject's marks never hide another's."""
    rows, flagged = [], []
    for cls, assessments, attendance in classes:
        students = {a.student_id for a in assessments}
        if not students:
            continue
        merged: dict[str, dict] = {}
        enough_history = set()
        for subject, subject_rows in _split(assessments).items():
            r = ta.weak_students(subject_rows, attendance, today)
            if not r["has_data"]:
                continue
            for student, srows in ta._by_student(subject_rows).items():
                if len(srows) >= sa.MIN_EXAM_DATES_FOR_OUTLOOK:
                    enough_history.add(student)
            for f in r["flagged"]:
                m = merged.setdefault(f["student_id"], {
                    "student_id": f["student_id"], "urgency": "medium", "outlook_band": "insufficient_data",
                    "weakest_subject_average": f["average"], "attendance_rate": f["attendance_rate"],
                    "signals": [], "subjects": []})
                if f["urgency"] == "high":
                    m["urgency"] = "high"
                if _BAND_RANK[f["outlook_band"]] > _BAND_RANK[m["outlook_band"]]:
                    m["outlook_band"] = f["outlook_band"]
                m["weakest_subject_average"] = min(m["weakest_subject_average"], f["average"])
                labelled = [s if s.startswith("attendance") else f"{subject}: {s}" for s in f["signals"]]
                m["signals"] = list(dict.fromkeys(m["signals"] + labelled))
                m["subjects"].append(subject)
        counts = {"high": sum(m["urgency"] == "high" for m in merged.values()),
                  "medium": sum(m["urgency"] == "medium" for m in merged.values())}
        rows.append({"class_id": cls.class_id, "class_name": cls.class_name, "students": len(students),
                     "high": counts["high"], "medium": counts["medium"],
                     "not_enough_history": len(students - enough_history)})
        flagged += [{**m, "class_id": cls.class_id, "class_name": cls.class_name} for m in merged.values()]
    if not rows:
        return {"has_data": False}
    flagged.sort(key=lambda f: (f["urgency"] != "high", f["weakest_subject_average"], f["student_id"]))
    return {
        "has_data": True, "classes": rows,
        "school": {"students": sum(r["students"] for r in rows), "high": sum(r["high"] for r in rows),
                   "medium": sum(r["medium"] for r in rows)},
        "flagged_listed": min(LISTED, len(flagged)), "flagged": flagged[:LISTED],
    }


def outlook_overview(classes, today: date) -> dict:
    """A progress band for every student: the most concerning band across their subjects."""
    rows, watch = [], []
    for cls, assessments, attendance in classes:
        students = sorted({a.student_id for a in assessments})
        if not students:
            continue
        days = ta._attendance_by_student(attendance)
        split = _split(assessments)
        counts = {b: 0 for b in _BAND_RANK}
        for student in students:
            best, factors = "insufficient_data", []
            for subject, subject_rows in split.items():
                mine = [r.to_assessment() for r in subject_rows if r.student_id == student]
                if not mine:
                    continue
                out = sa.progress_outlook(mine, [d.to_day() for d in days.get(student, [])], today)
                if _BAND_RANK[out["band"]] > _BAND_RANK[best]:
                    best = out["band"]
                if out["band"] in ("high", "medium"):
                    factors += [f["detail"] for f in out["factors"]]
            counts[best] += 1
            if best in ("high", "medium"):
                watch.append({"student_id": student, "band": best, "class_id": cls.class_id,
                              "class_name": cls.class_name, "factors": list(dict.fromkeys(factors))})
        rows.append({"class_id": cls.class_id, "class_name": cls.class_name, "students": len(students), "counts": counts})
    if not rows:
        return {"has_data": False}
    watch.sort(key=lambda w: (w["band"] != "high", w["class_name"], w["student_id"]))
    totals = {b: sum(r["counts"][b] for r in rows) for b in _BAND_RANK}
    return {"has_data": True, "classes": rows, "school": {"students": sum(r["students"] for r in rows), "counts": totals},
            "watch_list_listed": min(LISTED, len(watch)), "watch_list": watch[:LISTED]}


def improvement_focus(classes, today: date) -> dict:
    """The weakest class-subject groups school-wide: where a class-level plan would help most."""
    areas = []
    for cls, assessments, attendance in classes:
        flags = weak_overview([(cls, assessments, attendance)], today)
        flagged = flags["school"]["high"] + flags["school"]["medium"] if flags["has_data"] else 0
        for subject, students in _subject_rows(assessments).items():
            latest = _latest_percents(students)
            if len(latest) < MIN_GROUP:
                continue
            exams = ta.exam_stats([r for rows in students.values() for r in rows])
            slope = sa.trend_slope([e["mean"] for e in exams])
            areas.append({
                "class_id": cls.class_id, "class_name": cls.class_name, "subject": subject, "students": len(latest),
                "latest_mean": _r(_mean(latest)), "below_pass": sum(v < ta.PASS_MARK for v in latest),
                "direction": sa._direction(len(exams), slope), "students_flagged_in_class": flagged,
            })
            a = areas[-1]
            a["needs_attention"] = a["latest_mean"] < FOCUS_MEAN_BELOW or a["below_pass"] > 0 or a["direction"] == "declining"
    if not areas:
        return {"has_data": False}
    areas.sort(key=lambda a: (not a["needs_attention"], a["latest_mean"], a["class_name"], a["subject"]))
    return {"has_data": True, "focus_areas": areas[:8], "groups_analysed": len(areas),
            "groups_needing_attention": sum(a["needs_attention"] for a in areas), "pass_mark": ta.PASS_MARK,
            "attention_rule": f"mean below {FOCUS_MEAN_BELOW:g}, or a student below the pass mark, or a declining trend"}


# --- syllabus ---------------------------------------------------------------------------------------------------


def syllabus_overview(per_class: list[tuple[SchoolClass, list[SyllabusUnit]]], today: date) -> dict:
    classes = []
    for cls, units in per_class:
        status = ta.syllabus_status(units, today)
        if not status["has_data"]:
            continue
        needs_attention = [s for s in status["subjects"] if s["pace"] == "behind" or s["due_soon"]]
        classes.append({
            "class_id": cls.class_id, "class_name": cls.class_name,
            "subjects_behind": sum(s["pace"] == "behind" for s in status["subjects"]),
            "subjects": needs_attention,
            "other_subjects": [{"subject": s["subject"], "pace": s["pace"], "percent_complete": s["percent_complete"]}
                               for s in status["subjects"] if s not in needs_attention],
        })
    if not classes:
        return {"has_data": False}
    classes.sort(key=lambda c: (-c["subjects_behind"], c["class_name"]))
    return {
        "has_data": True, "as_of": today.isoformat(), "classes": classes,
        "school": {"classes": len(classes), "classes_behind": sum(c["subjects_behind"] > 0 for c in classes),
                   "subjects_behind": sum(c["subjects_behind"] for c in classes)},
    }


# --- staff -----------------------------------------------------------------------------------------------------


def _longest_absent_run(rows: list[StaffAttendanceDay]) -> int:
    longest = run = 0
    for d in sorted(rows, key=lambda d: d.on):
        run = run + 1 if d.status == "absent" else 0
        longest = max(longest, run)
    return longest


def staff_attendance_pattern(days: list[StaffAttendanceDay], today: date) -> dict:
    if not days:
        return {"has_data": False}
    by_staff: dict[str, list[StaffAttendanceDay]] = defaultdict(list)
    for d in days:
        by_staff[d.staff_id].append(d)

    def rate(rows):
        counted = [d for d in rows if d.status != "leave"]  # approved leave is not an absence
        return _rate(counted, lambda d: d.status in ("present", "late"))

    staff = []
    for staff_id, rows in sorted(by_staff.items()):
        if not any(d.status != "leave" for d in rows):
            continue
        overall = rate(rows)
        last = rate([d for d in rows if today - timedelta(days=29) <= d.on <= today])
        before = rate([d for d in rows if today - timedelta(days=59) <= d.on <= today - timedelta(days=30)])
        absences = [d for d in rows if d.status == "absent"]
        run = _longest_absent_run(rows)
        flags = []
        if overall is not None and overall < STAFF_ATTENDANCE_LOW:
            flags.append({"flag": "low_attendance", "detail": f"attendance is {overall:.1f}%, below {STAFF_ATTENDANCE_LOW:g}%"})
        if None not in (last, before) and before - last >= STAFF_DROP_POINTS:
            flags.append({"flag": "recent_drop", "detail": f"attendance fell from {before:.1f}% to {last:.1f}% in the last 30 days"})
        if run >= STAFF_ABSENT_RUN:
            flags.append({"flag": "absent_run", "detail": f"{run} absences in a row"})
        if len(absences) >= STAFF_WEEKDAY_MIN_ABSENCES:
            counts: dict[int, int] = defaultdict(int)
            for d in absences:
                counts[d.on.weekday()] += 1
            weekday, n = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))
            if n >= STAFF_WEEKDAY_MIN_ABSENCES and n / len(absences) >= STAFF_WEEKDAY_SHARE:
                flags.append({"flag": "weekday_pattern", "detail": f"{n} of {len(absences)} absences fall on a {ta.WEEKDAYS[weekday]}"})
        staff.append({
            "staff_id": staff_id, "days_recorded": len(rows), "attendance_rate": overall,
            "last_30_days_rate": last, "change_points": _r(last - before) if None not in (last, before) else None,
            "absences": len(absences), "late": sum(d.status == "late" for d in rows),
            "leave_days": sum(d.status == "leave" for d in rows), "longest_absent_run": run, "flags": flags,
        })
    if not staff:
        return {"has_data": False}
    flagged = sorted((s for s in staff if s["flags"]),
                     key=lambda s: (-len(s["flags"]), s["attendance_rate"] if s["attendance_rate"] is not None else 101.0, s["staff_id"]))
    counted = [d for d in days if d.status != "leave"]
    return {
        "has_data": True, "as_of": today.isoformat(), "staff": len(staff),
        "school_rate": _rate(counted, lambda d: d.status in ("present", "late")), "threshold": STAFF_ATTENDANCE_LOW,
        "flagged_count": len(flagged), "flagged": flagged[:LISTED],
    }


def staff_workload(assignments: list[StaffAssignment]) -> dict:
    if not assignments:
        return {"has_data": False}
    by_staff: dict[str, list[StaffAssignment]] = defaultdict(list)
    for a in assignments:
        by_staff[a.staff_id].append(a)
    rows = []
    for staff_id, items in sorted(by_staff.items()):
        known = [a.periods_per_week for a in items if a.periods_per_week is not None]
        unknown = len(items) - len(known)
        classes = len({a.class_id for a in items})
        periods = sum(known) if known else None
        flags = []
        if periods is not None and periods > MAX_PERIODS_PER_WEEK:
            more = " at least" if unknown else ""
            flags.append({"flag": "heavy_week", "detail": f"{more} {periods} periods a week (the guide limit is {MAX_PERIODS_PER_WEEK})".strip()})
        if classes > MAX_CLASSES_PER_TEACHER:
            flags.append({"flag": "many_classes", "detail": f"teaches {classes} classes (the guide limit is {MAX_CLASSES_PER_TEACHER})"})
        if unknown:
            flags.append({"flag": "periods_unknown", "detail": f"{unknown} of {len(items)} assignments have no period count, so the load is not fully known"})
        rows.append({"staff_id": staff_id, "classes": classes, "subjects": len({a.subject.lower() for a in items}),
                     "assignments": len(items), "periods_per_week": periods, "assignments_without_periods": unknown,
                     "flags": flags})
    complete = [r["periods_per_week"] for r in rows if r["periods_per_week"] is not None and r["assignments_without_periods"] == 0]
    median = statistics.median(complete) if complete else None
    light = [r for r in rows if median and r["assignments_without_periods"] == 0
             and r["periods_per_week"] is not None and r["periods_per_week"] < LIGHT_LOAD_SHARE * median]
    flagged = sorted((r for r in rows if r["flags"]),
                     key=lambda r: (-(r["periods_per_week"] or 0), r["staff_id"]))
    return {
        "has_data": True, "staff": len(rows), "staff_with_known_load": len(complete),
        "mean_periods": _r(_mean(complete)), "median_periods": _r(median),
        "limits": {"periods_per_week": MAX_PERIODS_PER_WEEK, "classes_per_teacher": MAX_CLASSES_PER_TEACHER},
        "light_load_count": len(light), "flagged_count": len(flagged), "flagged": flagged[:LISTED],
    }


# --- participation and behaviour ---------------------------------------------------------------------------


def participation_overview(events: list[EventParticipation]) -> dict:
    events = [e for e in events if e.eligible > 0]
    if not events:
        return {"has_data": False}

    def pct(registered, eligible):
        return _r(100.0 * registered / eligible)

    by_event: dict[tuple[date, str], list[EventParticipation]] = defaultdict(list)
    by_class: dict[str, list[EventParticipation]] = defaultdict(list)
    for e in events:
        by_event[(e.on, e.event_title)].append(e)
        by_class[e.class_name].append(e)
    out_events = []
    for (on, title), rows in sorted(by_event.items()):
        low = [r.class_name for r in rows if 100.0 * r.registered / r.eligible < PARTICIPATION_LOW]
        out_events.append({"event": title, "date": on.isoformat(),
                           "rate": pct(sum(r.registered for r in rows), sum(r.eligible for r in rows)),
                           "classes_below_threshold": sorted(low)})
    classes = [{"class_name": name, "events": len(rows), "rate": pct(sum(r.registered for r in rows), sum(r.eligible for r in rows))}
               for name, rows in sorted(by_class.items())]
    classes.sort(key=lambda c: (c["rate"], c["class_name"]))
    return {
        "has_data": True, "events": out_events, "classes": classes,
        "overall_rate": pct(sum(e.registered for e in events), sum(e.eligible for e in events)),
        "threshold": PARTICIPATION_LOW,
        "lowest_class": {"class_name": classes[0]["class_name"], "rate": classes[0]["rate"]},
        "lowest_event": min(({"event": e["event"], "rate": e["rate"]} for e in out_events), key=lambda e: (e["rate"], e["event"])),
    }


def behaviour_overview(remarks: list[SchoolRemark], events: list[EventParticipation], today: date) -> dict:
    since = today - timedelta(days=BEHAVIOUR_WINDOW_DAYS - 1)
    recent = [r for r in remarks if since <= r.on <= today]
    participation = participation_overview(events)
    if not recent and not participation["has_data"]:
        return {"has_data": False}
    by_topic: dict[str, int] = defaultdict(int)
    per_class: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    discipline: dict[str, int] = defaultdict(int)
    for r in recent:
        by_topic[r.topic.upper()] += 1
        per_class[r.class_id][r.topic.upper()] += 1
        if r.topic.upper() == "DISCIPLINE":
            discipline[r.student_id] += 1
    repeat = sorted(s for s, n in discipline.items() if n >= DISCIPLINE_REPEAT)
    return {
        "has_data": True, "window_days": BEHAVIOUR_WINDOW_DAYS, "remarks": len(recent),
        "by_topic": dict(sorted(by_topic.items())),
        "classes_by_discipline_notes": sorted(
            ({"class_id": c, "discipline_notes": t.get("DISCIPLINE", 0), "all_notes": sum(t.values())}
             for c, t in per_class.items() if t.get("DISCIPLINE", 0)),
            key=lambda c: (-c["discipline_notes"], c["class_id"]))[:10],
        "students_with_repeated_discipline_notes": {"threshold": DISCIPLINE_REPEAT, "count": len(repeat),
                                                    "student_ids": repeat[:LISTED]},
        "participation": {k: v for k, v in participation.items() if k != "has_data"} if participation["has_data"] else None,
    }


# --- fees, admissions, KPIs ----------------------------------------------------------------------------------


def fees_overview(invoices: list[SchoolInvoice], today: date) -> dict:
    live = [i for i in invoices if i.status not in ("cancelled", "draft")]
    if not live:
        return {"has_data": False}
    billed, collected = sum(i.amount_due for i in live), sum(min(i.amount_paid, i.amount_due) for i in live)
    overdue = [i for i in live if i.is_open and (i.status == "overdue" or i.due_on < today)]
    buckets = {"1_to_30_days": 0.0, "31_to_60_days": 0.0, "over_60_days": 0.0}
    for i in overdue:
        days = (today - i.due_on).days
        key = "1_to_30_days" if days <= 30 else "31_to_60_days" if days <= 60 else "over_60_days"
        buckets[key] += i.balance
    rate = _r(100.0 * collected / billed) if billed > 0 else None
    return {
        "has_data": True, "invoices": len(live), "billed": round(billed, 2), "collected": round(collected, 2),
        "collection_rate": rate, "collection_rate_low": rate is not None and rate < FEE_COLLECTION_LOW,
        "threshold": FEE_COLLECTION_LOW, "overdue_invoices": len(overdue),
        "overdue_balance": round(sum(i.balance for i in overdue), 2),
        "students_with_overdue": len({i.student_id for i in overdue}),
        "overdue_by_age": {k: round(v, 2) for k, v in buckets.items()},
    }


def _funnel(rows: list[AdmissionRecord]) -> dict[str, int]:
    out = {s: 0 for s in ("enquiry", "applied", "admitted", "rejected", "withdrawn")}
    for r in rows:
        out[r.status] = out.get(r.status, 0) + 1
    return out


def _same_day_last_year(d: date) -> date:
    try:
        return d.replace(year=d.year - 1)
    except ValueError:  # 29 February
        return d.replace(year=d.year - 1, day=28)


def admissions_overview(admissions: list[AdmissionRecord], today: date) -> dict:
    if not admissions:
        return {"has_data": False}
    this_year = [a for a in admissions if a.on.year == today.year and a.on <= today]
    cutoff = _same_day_last_year(today)
    last_year = [a for a in admissions if a.on.year == today.year - 1 and a.on <= cutoff]
    now, before = _funnel(this_year), _funnel(last_year)
    applied_now = now["applied"] + now["admitted"] + now["rejected"] + now["withdrawn"]
    return {
        "has_data": True, "year": today.year, "this_year_to_date": now, "last_year_same_period": before,
        "enquiry_to_admitted_percent": _r(100.0 * now["admitted"] / (now["enquiry"] + applied_now)) if (now["enquiry"] + applied_now) else None,
        "admitted_change_vs_last_year": now["admitted"] - before["admitted"],
    }


def demand_forecast(admissions: list[AdmissionRecord], today: date) -> dict:
    """A simple straight-line trend of admissions per complete calendar year, with a range. Honest about how
    little it knows: three years is the minimum and the answer says how many it used."""

    def yearly(rows):
        counts: dict[int, int] = defaultdict(int)
        for a in rows:
            if a.status == "admitted" and a.on.year < today.year:
                counts[a.on.year] += 1
        return counts

    def project(counts: dict[int, int]) -> dict | None:
        years = sorted(counts)
        if len(years) < MIN_YEARS_FOR_FORECAST:
            return None
        xs, ys = [float(y) for y in years], [float(counts[y]) for y in years]
        slope, intercept = statistics.linear_regression(xs, ys)
        target = years[-1] + 1
        predicted = max(0.0, slope * target + intercept)
        residual = max(abs(y - (slope * x + intercept)) for x, y in zip(xs, ys))
        margin = max(residual, 0.05 * predicted, 1.0)
        return {"years_used": len(years), "history": [{"year": y, "admitted": counts[y]} for y in years],
                "forecast_year": target, "expected": round(predicted), "low": max(0, round(predicted - margin)),
                "high": round(predicted + margin), "change_per_year": _r(slope),
                "confidence": "low" if len(years) < 5 else "medium"}

    if not admissions:
        return {"has_data": False}
    overall = project(yearly(admissions))
    if overall is None:
        return {"has_data": False}
    by_class = {}
    for name in sorted({a.class_name for a in admissions}):
        p = project(yearly([a for a in admissions if a.class_name == name]))
        if p:
            by_class[name] = p
    so_far = sum(1 for a in admissions if a.status == "admitted" and a.on.year == today.year and a.on <= today)
    return {"has_data": True, "as_of": today.isoformat(), "school": overall,
            "classes": [{"class_name": n, **p} for n, p in by_class.items()],
            "admitted_so_far_this_year": so_far,
            "method": "straight-line trend of admissions per complete calendar year (not seat or capacity aware)"}


def school_kpis(overview: dict, attendance_days: list[ClassAttendanceDay], invoices: list[SchoolInvoice],
                admissions: list[AdmissionRecord], today: date) -> dict:
    """The sections that have data; the rest are named in `missing_sections`."""
    sections: dict[str, dict] = {}
    if overview["has_data"]:
        s = overview["school"]
        sections["results"] = {**s, "lowest_classes": overview["lowest_classes"]}
    att = ta._class_attendance(attendance_days, today)
    if att["has_data"]:
        sections["attendance"] = {k: v for k, v in att.items() if k != "has_data"}
    fees = fees_overview(invoices, today)
    if fees["has_data"]:
        sections["fees"] = {k: v for k, v in fees.items() if k != "has_data"}
    adm = admissions_overview(admissions, today)
    if adm["has_data"]:
        sections["admissions"] = {k: v for k, v in adm.items() if k != "has_data"}
    if not sections:
        return {"has_data": False}
    missing = [k for k in ("results", "attendance", "fees", "admissions") if k not in sections]
    return {"has_data": True, "as_of": today.isoformat(), **sections, "missing_sections": missing}


# --- lesson tracking -------------------------------------------------------------------------------------------


def lesson_tracking(records: list[LessonRecord], today: date) -> dict:
    """Planned lessons against delivered ones. Lessons planned for the future are not counted; one that is not
    delivered is only overdue once the grace period after its planned date has passed."""
    due = [r for r in records if r.planned_on <= today]
    if not due:
        return {"has_data": False}
    grace = timedelta(days=LESSON_GRACE_DAYS)

    def summarise(rows: list[LessonRecord]) -> dict:
        delivered = [r for r in rows if r.delivered_on is not None]
        late = [r for r in delivered if r.delivered_on > r.planned_on + grace]
        overdue = sorted((r for r in rows if r.delivered_on is None and r.planned_on + grace < today), key=lambda r: r.planned_on)
        return {"lessons_due": len(rows), "delivered": len(delivered), "delivered_late": len(late),
                "overdue": len(overdue), "delivery_rate": _r(100.0 * len(delivered) / len(rows)),
                "oldest_overdue_days": (today - overdue[0].planned_on).days if overdue else 0}

    groups: dict[tuple[str, str], list[LessonRecord]] = defaultdict(list)
    by_staff: dict[str, list[LessonRecord]] = defaultdict(list)
    for r in due:
        groups[(r.class_id, r.subject)].append(r)
        by_staff[r.staff_id].append(r)
    classes = []
    for (class_id, subject), rows in sorted(groups.items()):
        s = summarise(rows)
        classes.append({"class_id": class_id, "class_name": rows[0].class_name, "subject": subject, **s,
                        "needs_attention": s["delivery_rate"] < LESSON_RATE_LOW or s["overdue"] >= LESSON_OVERDUE_FLAG})
    classes.sort(key=lambda c: (not c["needs_attention"], c["delivery_rate"], c["class_name"], c["subject"]))
    staff = []
    for staff_id, rows in sorted(by_staff.items()):
        s = summarise(rows)
        if s["delivery_rate"] < LESSON_RATE_LOW or s["overdue"] >= LESSON_OVERDUE_FLAG:
            staff.append({"staff_id": staff_id, **s})
    staff.sort(key=lambda s: (s["delivery_rate"], s["staff_id"]))
    total = summarise(due)
    return {
        "has_data": True, "as_of": today.isoformat(), "school": total, "classes": classes[:LISTED],
        "staff_needing_follow_up": {"count": len(staff), "listed": staff[:LISTED]},
        "rules": {"grace_days": LESSON_GRACE_DAYS, "low_delivery_rate": LESSON_RATE_LOW, "overdue_flag": LESSON_OVERDUE_FLAG},
    }
