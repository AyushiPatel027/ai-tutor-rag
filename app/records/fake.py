"""In-memory RecordsRepository with demo data, for development and tests.

NEVER used for real students: the default RECORDS_BACKEND is "none", and "fake" has to be
chosen explicitly (see app/records/factory.py). The SQL implementation replaces it when the ERP
team provides read-only views.
"""
from datetime import date, time, timedelta

from app.records.models import Assessment, AttendanceDay, TimetableSlot

DEMO_SCHOOL = "school-demo"
# Declining maths, low-ish attendance that has recently dropped: should be flagged.
STUDENT_STRUGGLING = "stu-demo-struggling"
# Strong and steady everywhere, excellent attendance: should be low risk.
STUDENT_STEADY = "stu-demo-steady"
# Only one exam so far: not enough history to say anything about a trend.
STUDENT_NEW = "stu-demo-new"


class InMemoryRecords:
    def __init__(self) -> None:
        self._assessments: dict[tuple[str, str], list[Assessment]] = {}
        self._attendance: dict[tuple[str, str], list[AttendanceDay]] = {}
        self._timetable: dict[tuple[str, str], list[TimetableSlot]] = {}
        # parent side
        self._children: dict[tuple[str, str], list] = {}
        self._invoices: dict[tuple[str, str], list] = {}
        self._calendar: dict[tuple[str, str], list] = {}
        self._remarks: dict[tuple[str, str], list] = {}
        # teacher side
        self._teacher_classes: dict[tuple[str, str], list] = {}
        self._class_assessments: dict[tuple[str, str], list] = {}
        self._class_attendance: dict[tuple[str, str], list] = {}
        self._syllabus: dict[tuple[str, str], list] = {}
        self._teacher_periods: dict[tuple[str, str], list] = {}
        self._teacher_tasks: dict[tuple[str, str], list] = {}
        # admin side (school-wide, keyed by school only)
        self._school: dict[tuple[str, str], list] = {}
        self._admin_tasks: dict[tuple[str, str], list] = {}

    # -- loading ------------------------------------------------------------------------
    def add_assessments(self, school_id: str, student_id: str, rows: list[Assessment]) -> None:
        self._assessments.setdefault((school_id, student_id), []).extend(rows)

    def add_attendance(self, school_id: str, student_id: str, rows: list[AttendanceDay]) -> None:
        self._attendance.setdefault((school_id, student_id), []).extend(rows)

    def set_timetable(self, school_id: str, student_id: str, rows: list[TimetableSlot]) -> None:
        self._timetable[(school_id, student_id)] = list(rows)

    # -- RecordsRepository ----------------------------------------------------------------
    async def get_assessments(self, school_id, student_id, *, since=None):
        rows = self._assessments.get((school_id, student_id), [])
        return sorted((r for r in rows if since is None or r.on >= since), key=lambda r: r.on)

    async def get_attendance(self, school_id, student_id, *, since=None):
        rows = self._attendance.get((school_id, student_id), [])
        return sorted((r for r in rows if since is None or r.on >= since), key=lambda r: r.on)

    async def get_timetable(self, school_id, student_id):
        return list(self._timetable.get((school_id, student_id), []))


    # -- teacher side: loading ----------------------------------------------------------------
    def set_teacher_classes(self, school_id, teacher_id, rows):
        self._teacher_classes[(school_id, teacher_id)] = list(rows)

    def add_class_assessments(self, school_id, class_id, rows):
        self._class_assessments.setdefault((school_id, class_id), []).extend(rows)

    def add_class_attendance(self, school_id, class_id, rows):
        self._class_attendance.setdefault((school_id, class_id), []).extend(rows)

    def set_syllabus(self, school_id, class_id, rows):
        self._syllabus[(school_id, class_id)] = list(rows)

    def set_teacher_timetable(self, school_id, teacher_id, rows):
        self._teacher_periods[(school_id, teacher_id)] = list(rows)

    def set_teacher_tasks(self, school_id, teacher_id, rows):
        self._teacher_tasks[(school_id, teacher_id)] = list(rows)

    # -- teacher side: RecordsRepository ------------------------------------------------------
    async def get_teacher_classes(self, school_id, teacher_id):
        return list(self._teacher_classes.get((school_id, teacher_id), []))

    async def get_class_assessments(self, school_id, class_id, *, since=None):
        rows = self._class_assessments.get((school_id, class_id), [])
        return sorted((r for r in rows if since is None or r.on >= since), key=lambda r: (r.on, r.student_id))

    async def get_class_attendance(self, school_id, class_id, *, since=None):
        rows = self._class_attendance.get((school_id, class_id), [])
        return sorted((r for r in rows if since is None or r.on >= since), key=lambda r: (r.on, r.student_id))

    async def get_syllabus_progress(self, school_id, class_id):
        return list(self._syllabus.get((school_id, class_id), []))

    async def get_teacher_timetable(self, school_id, teacher_id):
        return list(self._teacher_periods.get((school_id, teacher_id), []))

    async def get_teacher_tasks(self, school_id, teacher_id):
        return list(self._teacher_tasks.get((school_id, teacher_id), []))


    # -- parent side: loading -----------------------------------------------------------------
    def set_children(self, school_id, parent_id, rows):
        self._children[(school_id, parent_id)] = list(rows)

    def set_child_invoices(self, school_id, child_id, rows):
        self._invoices[(school_id, child_id)] = list(rows)

    def set_child_calendar(self, school_id, child_id, rows):
        self._calendar[(school_id, child_id)] = list(rows)

    def set_child_remarks(self, school_id, child_id, rows):
        self._remarks[(school_id, child_id)] = list(rows)

    # -- parent side: RecordsRepository -------------------------------------------------------
    async def get_children(self, school_id, parent_id):
        return list(self._children.get((school_id, parent_id), []))

    async def get_child_invoices(self, school_id, child_id):
        return sorted(self._invoices.get((school_id, child_id), []), key=lambda r: r.due_on)

    async def get_child_calendar(self, school_id, child_id, *, since=None):
        rows = self._calendar.get((school_id, child_id), [])
        return sorted((r for r in rows if since is None or r.starts_on >= since), key=lambda r: r.starts_on)

    async def get_child_remarks(self, school_id, child_id, *, since=None):
        rows = self._remarks.get((school_id, child_id), [])
        return sorted((r for r in rows if since is None or r.on >= since), key=lambda r: r.on, reverse=True)

    # -- admin side: loading ------------------------------------------------------------------
    def set_school_rows(self, school_id, kind, rows):
        """kind: classes | staff_attendance | staff_assignments | invoices | admissions | participation | remarks | lessons"""
        self._school[(school_id, kind)] = list(rows)

    def set_admin_tasks(self, school_id, admin_id, rows):
        self._admin_tasks[(school_id, admin_id)] = list(rows)

    # -- admin side: RecordsRepository --------------------------------------------------------
    def _rows(self, school_id, kind):
        return list(self._school.get((school_id, kind), []))

    async def get_school_classes(self, school_id):
        return sorted(self._rows(school_id, "classes"), key=lambda c: c.class_id)

    async def get_staff_attendance(self, school_id, *, since=None):
        return sorted((r for r in self._rows(school_id, "staff_attendance") if since is None or r.on >= since),
                      key=lambda r: (r.on, r.staff_id))

    async def get_staff_assignments(self, school_id):
        return sorted(self._rows(school_id, "staff_assignments"), key=lambda a: (a.staff_id, a.class_id, a.subject))

    async def get_admin_tasks(self, school_id, admin_id):
        return list(self._admin_tasks.get((school_id, admin_id), []))

    async def get_school_invoices(self, school_id):
        return sorted(self._rows(school_id, "invoices"), key=lambda r: (r.due_on, r.student_id))

    async def get_admissions(self, school_id, *, since=None):
        return sorted((r for r in self._rows(school_id, "admissions") if since is None or r.on >= since),
                      key=lambda r: r.on)

    async def get_event_participation(self, school_id, *, since=None):
        return sorted((r for r in self._rows(school_id, "participation") if since is None or r.on >= since),
                      key=lambda r: (r.on, r.class_id))

    async def get_lesson_records(self, school_id):
        return sorted(self._rows(school_id, "lessons"), key=lambda r: (r.planned_on, r.staff_id, r.topic))

    async def get_school_remarks(self, school_id, *, since=None):
        return sorted((r for r in self._rows(school_id, "remarks") if since is None or r.on >= since),
                      key=lambda r: (r.on, r.student_id))


def _weekdays(end: date, count: int) -> list[date]:
    """The `count` most recent Monday-Saturday dates up to and including `end`, oldest first."""
    days, d = [], end
    while len(days) < count:
        if d.weekday() != 6:
            days.append(d)
        d -= timedelta(days=1)
    return list(reversed(days))


def _attendance(end: date, pattern: list[str], count: int) -> list[AttendanceDay]:
    """`count` school days ending at `end`, statuses cycling through `pattern`."""
    return [AttendanceDay(d, pattern[i % len(pattern)]) for i, d in enumerate(_weekdays(end, count))]


_WEEK = [
    # (weekday, start, end, subject, room, teacher)
    (0, time(9, 0), time(9, 45), "Mathematics", "R-101", "Teacher A"),
    (0, time(9, 45), time(10, 30), "Science", "Lab-1", "Teacher B"),
    (0, time(11, 0), time(11, 45), "English", "R-101", "Teacher C"),
    (1, time(9, 0), time(9, 45), "Gujarati", "R-101", "Teacher D"),
    (1, time(9, 45), time(10, 30), "Mathematics", "R-101", "Teacher A"),
    (2, time(9, 0), time(9, 45), "Science", "Lab-1", "Teacher B"),
    (2, time(11, 0), time(11, 45), "Social Science", "R-102", "Teacher E"),
    (3, time(9, 0), time(9, 45), "English", "R-101", "Teacher C"),
    (3, time(9, 45), time(10, 30), "Mathematics", "R-101", "Teacher A"),
    (4, time(9, 0), time(9, 45), "Social Science", "R-102", "Teacher E"),
    (5, time(9, 0), time(9, 45), "Gujarati", "R-101", "Teacher D"),
]


def demo_records(today: date | None = None) -> InMemoryRecords:
    today = today or date.today()
    repo = InMemoryRecords()

    def at(weeks_ago: int) -> date:
        return today - timedelta(weeks=weeks_ago)

    # Struggling: maths slides 62 -> 41 over four exams; science and english hold; gujarati low-ish.
    s = STUDENT_STRUGGLING
    marks = {
        "Mathematics": [31, 27, 24, 20.5],
        "Science": [35, 36, 34, 35],
        "English": [40, 41, 39, 42],
        "Gujarati": [32, 30, 33, 31],
        "Social Science": [36, 35, 37, 36],
    }
    exams = [("Unit Test 1", 12), ("Unit Test 2", 8), ("Midterm", 4), ("Unit Test 3", 1)]
    repo.add_assessments(
        DEMO_SCHOOL,
        s,
        [
            Assessment(subject, name, at(weeks), values[i], 50.0)
            for subject, values in marks.items()
            for i, (name, weeks) in enumerate(exams)
        ],
    )
    # ~87% overall earlier, falling to ~65% in the most recent month.
    repo.add_attendance(
        DEMO_SCHOOL, s,
        _attendance(today - timedelta(days=31), ["present"] * 7 + ["absent"], 48)
        + _attendance(today, ["present", "absent", "present", "absent", "late"], 26),
    )
    repo.set_timetable(DEMO_SCHOOL, s, [TimetableSlot(*row) for row in _WEEK])

    # Steady and strong.
    t = STUDENT_STEADY
    repo.add_assessments(
        DEMO_SCHOOL,
        t,
        [
            Assessment(subject, name, at(weeks), 43 + (i % 2), 50.0)
            for subject in ("Mathematics", "Science", "English", "Gujarati", "Social Science")
            for i, (name, weeks) in enumerate(exams)
        ],
    )
    repo.add_attendance(DEMO_SCHOOL, t, _attendance(today, ["present"] * 24 + ["absent"], 74))
    repo.set_timetable(DEMO_SCHOOL, t, [TimetableSlot(*row) for row in _WEEK])

    # New student: a single exam, no attendance yet, no timetable yet.
    repo.add_assessments(
        DEMO_SCHOOL,
        STUDENT_NEW,
        [Assessment("Mathematics", "Unit Test 1", at(1), 30, 50.0)],
    )
    from app.records.fake_teacher import seed

    seed(repo, today)
    from app.records.fake_parent import seed as seed_parent

    seed_parent(repo, today)
    from app.records.fake_admin import seed as seed_admin

    seed_admin(repo, today)
    return repo
