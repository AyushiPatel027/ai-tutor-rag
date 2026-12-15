"""Deterministic demo data for the teacher tools (development and tests only).

Everything is generated from small formulas so each calculation can be checked by hand.

School `school-demo`
  teacher-demo   teaches Mathematics to Class 8A (12 students) and Class 8B (8 students)
  teacher-demo-2 teaches Science to Class 8C (5 students)
Another school `school-other` reuses the class id `class-8a` with very different marks, so any query that
forgets the school boundary shows up immediately.

Class 8A (maths, out of 50, 4 exams) has, by design:
  s01 strong and steady, s02 improving, s07/s08/s10 falling and weak, s09 weak but steady,
  s11 fine marks but poor attendance, s12 new (one exam only).
Class 8A also has Science marks (taught by someone else): a teacher of Mathematics must never see them.
Syllabus: 8A is behind (3 overdue units), 8B is ahead. Timetable: 32 periods a week with two 7-period days.
"""
from datetime import date, datetime, time, timedelta

from app.records.models import (
    ClassAssessment, ClassAttendanceDay, SyllabusUnit, TeacherClass, TeacherPeriod, TeacherTask,
)

DEMO_SCHOOL = "school-demo"
OTHER_SCHOOL = "school-other"
TEACHER = "teacher-demo"
TEACHER_2 = "teacher-demo-2"
OTHER_TEACHER = "teacher-other"
CLASS_8A, CLASS_8B, CLASS_8C = "class-8a", "class-8b", "class-8c"

# student number -> (first-exam %, change per exam). Exam i (0..3) scores base + slope * i.
PROFILES_8A = {
    1: (90, 0), 2: (82, 2), 3: (76, 0), 4: (72, -2), 5: (66, 0), 6: (58, 3),
    7: (62, -6), 8: (52, -5), 9: (44, 0), 10: (38, -3), 11: (70, 0),
}
NEW_STUDENT_8A = 12  # only the last exam
ATTENDANCE_8A = {  # repeating pattern of days: p = present, a = absent
    7: "pppppppa", 8: "ppp" + "a", 10: "ppa", 11: "pppaa",
}
EXAMS = [("Unit Test 1", 12), ("Unit Test 2", 8), ("Midterm", 4), ("Unit Test 3", 1)]  # (name, weeks ago)


def sid(class_id: str, n: int) -> str:
    return f"{class_id.removeprefix('class-')}-s{n:02d}"


def _exam_rows(class_id, student, subject, base, slope, today, only_last=False):
    rows = []
    for i, (name, weeks) in enumerate(EXAMS):
        if only_last and i != len(EXAMS) - 1:
            continue
        pct = max(0, min(100, base + slope * i))
        rows.append(ClassAssessment(student, subject, name, today - timedelta(weeks=weeks), pct / 2, 50.0))
    return rows


def _school_days(today: date, count: int) -> list[date]:
    days, d = [], today
    while len(days) < count:
        if d.weekday() != 6:
            days.append(d)
        d -= timedelta(days=1)
    return list(reversed(days))


def _attendance(student: str, pattern: str, today: date, count: int = 40):
    days = _school_days(today, count)
    return [
        ClassAttendanceDay(student, d, "present" if pattern[i % len(pattern)] == "p" else "absent")
        for i, d in enumerate(days)
    ]


def _units(today: date, completed: int, finished_early_last: bool = False):
    units = []
    for i in range(10):
        planned = today - timedelta(days=98 - 12 * i)
        done = planned + timedelta(days=i % 3) if i < completed else None
        if finished_early_last and i == 9:
            done = today - timedelta(days=3)
        units.append(SyllabusUnit("Mathematics", f"Unit {i + 1}", planned, done))
    return units


def _timetable() -> list[TeacherPeriod]:
    per_day = {0: 7, 1: 5, 2: 6, 3: 7, 4: 4, 5: 3}  # Mon..Sat: 32 periods
    periods = []
    for weekday, count in per_day.items():
        for k in range(count):
            start = datetime(2026, 1, 1, 8, 0) + timedelta(minutes=45 * k)
            end = start + timedelta(minutes=45)
            class_id, name = (CLASS_8A, "Class 8A") if (k + weekday) % 2 == 0 else (CLASS_8B, "Class 8B")
            periods.append(TeacherPeriod(weekday, start.time(), end.time(), class_id, name, "Mathematics", f"R-10{k % 3}"))
    return periods


def _tasks(today: date) -> list[TeacherTask]:
    d = timedelta
    return [
        TeacherTask("Mark Class 8A UT3 notebooks", today - d(days=2), "pending", 120, "high"),
        TeacherTask("Submit Midterm marks", today, "pending", 45, "high"),
        TeacherTask("Prepare PTM notes", today + d(days=1), "pending", 60, "normal"),
        TeacherTask("Set the unit test paper", today + d(days=4), "pending", 90, "normal"),
        TeacherTask("Update lab inventory", today + d(days=10), "pending", 30, "low"),
        TeacherTask("Library duty roster", None, "pending", 20, "low"),
        TeacherTask("Send fee reminder", today - d(days=1), "done", 15, "normal"),
        TeacherTask("Review homework register", today - d(days=5), "not_done", 40, "normal"),
    ]


def seed(repo, today: date) -> None:
    S = DEMO_SCHOOL
    repo.set_teacher_classes(S, TEACHER, [
        TeacherClass(CLASS_8A, "Class 8A", "Mathematics"), TeacherClass(CLASS_8B, "Class 8B", "Mathematics")])
    repo.set_teacher_classes(S, TEACHER_2, [TeacherClass(CLASS_8C, "Class 8C", "Science")])

    # --- Class 8A ---
    marks, attendance = [], []
    for n, (base, slope) in PROFILES_8A.items():
        marks += _exam_rows(CLASS_8A, sid("class-8a", n), "Mathematics", base, slope, today)
        # Science (not this teacher's subject): everyone scores 95, so any leak is obvious.
        marks += [ClassAssessment(sid("class-8a", n), "Science", "Unit Test 3", today - timedelta(weeks=1), 47.5, 50.0)]
        attendance += _attendance(sid("class-8a", n), ATTENDANCE_8A.get(n, "p" * 20 + "a"), today)
    marks += _exam_rows(CLASS_8A, sid("class-8a", NEW_STUDENT_8A), "Mathematics", 64, 0, today, only_last=True)
    attendance += _attendance(sid("class-8a", NEW_STUDENT_8A), "p" * 20 + "a", today, count=10)
    repo.add_class_assessments(S, CLASS_8A, marks)
    repo.add_class_attendance(S, CLASS_8A, attendance)
    repo.set_syllabus(S, CLASS_8A, _units(today, completed=6))

    # --- Class 8B: steady, good attendance, ahead on the syllabus ---
    marks, attendance = [], []
    for n in range(1, 9):
        marks += _exam_rows(CLASS_8B, sid("class-8b", n), "Mathematics", 70 + 2 * n, 1 if n % 2 else 0, today)
        attendance += _attendance(sid("class-8b", n), "p" * 20 + "a", today)
    repo.add_class_assessments(S, CLASS_8B, marks)
    repo.add_class_attendance(S, CLASS_8B, attendance)
    repo.set_syllabus(S, CLASS_8B, _units(today, completed=9, finished_early_last=True))

    # --- Class 8C (the other teacher's) ---
    repo.add_class_assessments(S, CLASS_8C, [
        row for n in range(1, 6) for row in _exam_rows(CLASS_8C, sid("class-8c", n), "Science", 60 + 5 * n, 0, today)])

    # --- Teacher timetable and tasks ---
    repo.set_teacher_timetable(S, TEACHER, _timetable())
    repo.set_teacher_tasks(S, TEACHER, _tasks(today))

    # --- Another school reusing class id "class-8a" with terrible marks ---
    repo.set_teacher_classes(OTHER_SCHOOL, OTHER_TEACHER, [TeacherClass(CLASS_8A, "Class 8A", "Mathematics")])
    repo.add_class_assessments(OTHER_SCHOOL, CLASS_8A, [
        row for n in range(1, 4) for row in _exam_rows(CLASS_8A, f"other-s{n:02d}", "Mathematics", 15, 0, today)])
