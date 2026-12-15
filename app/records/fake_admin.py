"""Deterministic demo data for the admin tools (development and tests only).

Builds on the classes the teacher demo already created in `school-demo` (8A, 8B, 8C and their marks, attendance
and syllabus). Everything is formula-driven so each calculation can be checked by hand.

School `school-demo`
  Staff attendance (last 40 school days):
    teacher-demo   absent every Monday (a weekday pattern, rate below the line)
    teacher-demo-2 perfect, one late day and two approved leave days (leave is not an absence)
    teacher-demo-3 absent the last 4 school days (an absence run), two approved leave days earlier
  Assignments: teacher-demo 33 periods a week in 3 classes (heavy), teacher-demo-2 12, teacher-demo-4 4 (light),
    teacher-demo-3 has no period counts (the ERP has no real timetable: load unknown)
  Fees: 25 invoices of 10,000: 188,000 collected (75.2%), 5 overdue (50,000: 40,000 aged 31-60 days, 10,000 over 60)
  Admissions: 40, 46, 52 admitted in the three previous years (Class 1: 30, 34, 38; Class 5: 10, 12, 14) and a funnel so far this year
  Participation: Sports Day and Science Fair, with Class 8B low in one and Class 8A low in the other
  Remarks: three students of 8A with three discipline notes each in the last 90 days, and an old note that must be ignored
Another school `school-other` reuses the class id `class-8a` with its own rows, so a query that forgets the
school boundary shows up immediately.
"""
from datetime import date, timedelta

from app.records.fake_teacher import CLASS_8A, CLASS_8B, CLASS_8C, DEMO_SCHOOL, OTHER_SCHOOL, _school_days, sid
from app.records.models import (
    AdmissionRecord, EventParticipation, LessonRecord, SchoolClass, SchoolInvoice, SchoolRemark, StaffAssignment,
    StaffAttendanceDay, TeacherTask,
)

ADMIN = "admin-demo"
OTHER_ADMIN = "admin-other"
STAFF_1, STAFF_2, STAFF_3, STAFF_4 = "teacher-demo", "teacher-demo-2", "teacher-demo-3", "teacher-demo-4"
CLASSES = [SchoolClass(CLASS_8A, "Class 8A"), SchoolClass(CLASS_8B, "Class 8B"), SchoolClass(CLASS_8C, "Class 8C")]


def _staff_attendance(today: date) -> list[StaffAttendanceDay]:
    days = _school_days(today, 40)
    rows = []
    for i, d in enumerate(days):
        rows.append(StaffAttendanceDay(STAFF_1, d, "absent" if d.weekday() == 0 else "present"))
        rows.append(StaffAttendanceDay(STAFF_2, d, "late" if i == 20 else "leave" if i in (5, 6) else "present"))
        rows.append(StaffAttendanceDay(STAFF_3, d, "absent" if i >= 36 else "leave" if i in (10, 11) else "present"))
    return rows


def _assignments() -> list[StaffAssignment]:
    return [
        StaffAssignment(STAFF_1, CLASS_8A, "Class 8A", "Mathematics", 9),
        StaffAssignment(STAFF_1, CLASS_8B, "Class 8B", "Mathematics", 9),
        StaffAssignment(STAFF_1, CLASS_8C, "Class 8C", "Mathematics", 8),
        StaffAssignment(STAFF_1, CLASS_8A, "Class 8A", "Computer", 7),
        StaffAssignment(STAFF_2, CLASS_8C, "Class 8C", "Science", 6),
        StaffAssignment(STAFF_2, CLASS_8A, "Class 8A", "Science", 6),
        StaffAssignment(STAFF_3, CLASS_8A, "Class 8A", "English", None),
        StaffAssignment(STAFF_3, CLASS_8B, "Class 8B", "English", None),
        StaffAssignment(STAFF_4, CLASS_8B, "Class 8B", "Art", 4),
    ]


def _invoices(today: date) -> list[SchoolInvoice]:
    rows = []
    for n in range(1, 13):  # Class 8A
        s = sid("class-8a", n)
        if n <= 6:
            rows.append(SchoolInvoice(s, CLASS_8A, today - timedelta(days=60), 10000, 10000, "paid"))
        elif n <= 8:
            rows.append(SchoolInvoice(s, CLASS_8A, today + timedelta(days=10), 10000, 4000, "partial"))
        else:
            rows.append(SchoolInvoice(s, CLASS_8A, today - timedelta(days=45), 10000, 0, "overdue"))
    for n in range(1, 9):  # Class 8B: everyone has paid
        rows.append(SchoolInvoice(sid("class-8b", n), CLASS_8B, today - timedelta(days=60), 10000, 10000, "paid"))
    for n in range(1, 6):  # Class 8C: one is long overdue
        s = sid("class-8c", n)
        rows.append(SchoolInvoice(s, CLASS_8C, today - timedelta(days=70), 10000, 0 if n == 1 else 10000,
                                  "overdue" if n == 1 else "paid"))
    return rows


def _admissions(today: date) -> list[AdmissionRecord]:
    rows = []
    for offset, (c1, c5) in zip((3, 2, 1), ((30, 10), (34, 12), (38, 14))):
        on = date(today.year - offset, 6, 15)
        rows += [AdmissionRecord(on, "Class 1", "admitted")] * c1 + [AdmissionRecord(on, "Class 5", "admitted")] * c5
    start = date(today.year, 1, 1)

    def on(k: int) -> date:
        return min(today, start + timedelta(days=k * 3))

    rows += [AdmissionRecord(on(k), "Class 1", "enquiry") for k in range(30)]
    rows += [AdmissionRecord(on(k), "Class 1", "applied") for k in range(20)]
    rows += [AdmissionRecord(on(k), "Class 1", "admitted") for k in range(12)]
    rows += [AdmissionRecord(on(k), "Class 1", "rejected") for k in range(2)]
    return rows


def _participation(today: date) -> list[EventParticipation]:
    sports, fair = today - timedelta(days=40), today - timedelta(days=12)
    return [
        EventParticipation("Sports Day", sports, CLASS_8A, "Class 8A", 11, 12),
        EventParticipation("Sports Day", sports, CLASS_8B, "Class 8B", 3, 8),
        EventParticipation("Sports Day", sports, CLASS_8C, "Class 8C", 4, 5),
        EventParticipation("Science Fair", fair, CLASS_8A, "Class 8A", 6, 12),
        EventParticipation("Science Fair", fair, CLASS_8B, "Class 8B", 7, 8),
        EventParticipation("Science Fair", fair, CLASS_8C, "Class 8C", 5, 5),
    ]


def _remarks(today: date) -> list[SchoolRemark]:
    d = timedelta
    rows = []
    for n in (7, 8, 10):  # three discipline notes each, within 90 days
        for days in (50, 25, 5):
            rows.append(SchoolRemark(sid("class-8a", n), CLASS_8A, today - d(days=days), "DISCIPLINE"))
    rows += [SchoolRemark(sid("class-8a", n), CLASS_8A, today - d(days=20 + n), "GENERAL") for n in (1, 2, 3, 4)]
    rows.append(SchoolRemark(sid("class-8b", 2), CLASS_8B, today - d(days=30), "DISCIPLINE"))
    rows += [SchoolRemark(sid("class-8c", n), CLASS_8C, today - d(days=15), "MARKS") for n in (1, 2)]
    rows.append(SchoolRemark(sid("class-8a", 9), CLASS_8A, today - d(days=200), "DISCIPLINE"))  # too old
    return rows


def _lessons(today: date) -> list[LessonRecord]:
    d = timedelta
    rows = []
    # teacher-demo, Class 8A maths: 10 lessons due (one every 4 days, the last 4 days ago): 4 on time, 2 late, 4 not delivered
    for i in range(10):
        planned = today - d(days=40 - 4 * i + 4)
        done = planned + d(days=1) if i < 4 else planned + d(days=6) if i < 6 else None
        rows.append(LessonRecord(STAFF_1, CLASS_8A, "Class 8A", "Mathematics", f"Maths topic {i + 1}", planned, done))
    # a lesson planned for next week: not due yet, so not counted
    rows.append(LessonRecord(STAFF_1, CLASS_8A, "Class 8A", "Mathematics", "Maths topic 11", today + d(days=7), None))
    # teacher-demo-2, Class 8C science: 8 lessons, all delivered on the planned day
    for i in range(8):
        planned = today - d(days=30 - 4 * i)
        rows.append(LessonRecord(STAFF_2, CLASS_8C, "Class 8C", "Science", f"Science topic {i + 1}", planned, planned))
    # teacher-demo-3, Class 8A English: 5 due, 4 delivered on time, the last (3 days ago) not yet: inside the grace period
    for i in range(5):
        planned = today - d(days=20 - 4 * i + 1) if i < 4 else today - d(days=3)
        rows.append(LessonRecord(STAFF_3, CLASS_8A, "Class 8A", "English", f"English topic {i + 1}", planned,
                                 planned if i < 4 else None))
    return rows


def _tasks(today: date) -> list[TeacherTask]:
    d = timedelta
    return [
        TeacherTask("Approve the exam timetable", today - d(days=3), "pending", 60, "high"),
        TeacherTask("Sign the staff leave requests", today, "pending", 30, "high"),
        TeacherTask("Review the fee defaulters list", today + d(days=2), "pending", 45, "normal"),
        TeacherTask("Plan Annual Day committee", today + d(days=9), "pending", 90, "normal"),
        TeacherTask("Update the school handbook", None, "pending", 120, "low"),
        TeacherTask("Send the holiday circular", today - d(days=1), "done", 15, "normal"),
    ]


def seed(repo, today: date) -> None:
    S = DEMO_SCHOOL
    repo.set_school_rows(S, "classes", CLASSES)
    repo.set_school_rows(S, "staff_attendance", _staff_attendance(today))
    repo.set_school_rows(S, "staff_assignments", _assignments())
    repo.set_school_rows(S, "invoices", _invoices(today))
    repo.set_school_rows(S, "admissions", _admissions(today))
    repo.set_school_rows(S, "participation", _participation(today))
    repo.set_school_rows(S, "remarks", _remarks(today))
    repo.set_school_rows(S, "lessons", _lessons(today))
    repo.set_admin_tasks(S, ADMIN, _tasks(today))

    # Another school with a class of the same id: it must never appear in the demo school's answers.
    O = OTHER_SCHOOL
    repo.set_school_rows(O, "classes", [SchoolClass(CLASS_8A, "Class 8A")])
    repo.set_school_rows(O, "staff_attendance", [StaffAttendanceDay("other-staff", d, "absent") for d in _school_days(today, 10)])
    repo.set_school_rows(O, "staff_assignments", [StaffAssignment("other-staff", CLASS_8A, "Class 8A", "Mathematics", 50)])
    repo.set_school_rows(O, "invoices", [SchoolInvoice("other-s01", CLASS_8A, today - timedelta(days=100), 99999, 0, "overdue")])
    repo.set_school_rows(O, "admissions", [AdmissionRecord(date(today.year - 1, 6, 15), "Class 1", "admitted")] * 500)
    repo.set_school_rows(O, "lessons", [LessonRecord("other-staff", CLASS_8A, "Class 8A", "Mathematics", "Other topic", today - timedelta(days=30), None)])
    repo.set_admin_tasks(O, OTHER_ADMIN, [TeacherTask("Other school task", today, "pending", 10, "high")])
