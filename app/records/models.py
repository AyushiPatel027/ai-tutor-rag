"""Plain data types for school records the AI tools read.

These are the *contract* with the ERP: the SQL implementation (once the ERP team provides
read-only views) must return exactly these shapes. They carry no names or contact details --
only what the calculations need -- so nothing personal is sent to a model by accident.
"""
from dataclasses import dataclass
from datetime import date, time


@dataclass(frozen=True)
class Assessment:
    """One mark a student got in one subject for one exam/test."""

    subject: str
    exam_name: str
    on: date
    marks: float
    max_marks: float

    @property
    def percent(self) -> float | None:
        """0-100, or None when the record is unusable (zero/negative max, negative marks)."""
        if self.max_marks <= 0 or self.marks < 0:
            return None
        return min(100.0, self.marks / self.max_marks * 100.0)


@dataclass(frozen=True)
class AttendanceDay:
    on: date
    status: str  # "present" | "absent" | "late"  (late counts as present)

    @property
    def attended(self) -> bool:
        return self.status in ("present", "late")

    @property
    def excused(self) -> bool:
        """Approved leave: neither attended nor absent, so it is left out of attendance rates."""
        return self.status == "leave"


@dataclass(frozen=True)
class TimetableSlot:
    """One period in the student's weekly timetable."""

    weekday: int  # 0 = Monday ... 6 = Sunday
    start: time
    end: time
    subject: str
    room: str = ""
    teacher: str = ""


# --- Teacher-side records (classes the teacher teaches) -----------------------------------------------


@dataclass(frozen=True)
class TeacherClass:
    """A class (and subject) a teacher is assigned to. Everything a teacher tool reads is limited to
    these: the class AND the subject."""

    class_id: str
    class_name: str
    subject: str


@dataclass(frozen=True)
class ClassAssessment:
    """One student's mark in one exam. Student ids are opaque: names never reach the AI service."""

    student_id: str
    subject: str
    exam_name: str
    on: date
    marks: float
    max_marks: float

    def to_assessment(self) -> Assessment:
        return Assessment(self.subject, self.exam_name, self.on, self.marks, self.max_marks)


@dataclass(frozen=True)
class ClassAttendanceDay:
    student_id: str
    on: date
    status: str  # "present" | "absent" | "late"  (late counts as present)

    def to_day(self) -> AttendanceDay:
        return AttendanceDay(self.on, self.status)


@dataclass(frozen=True)
class SyllabusUnit:
    """A unit of the syllabus for a class, with when it was meant to be finished and when it was."""

    subject: str
    unit: str
    planned_on: date
    completed_on: date | None = None


@dataclass(frozen=True)
class TeacherPeriod:
    """One period in the teacher's weekly timetable."""

    weekday: int  # 0 = Monday ... 6 = Sunday
    start: time
    end: time
    class_id: str
    class_name: str
    subject: str
    room: str = ""


@dataclass(frozen=True)
class TeacherTask:
    title: str
    due_on: date | None = None
    status: str = "pending"  # "pending" | "done" | "not_done"
    estimated_minutes: int = 30
    importance: str = "normal"  # "high" | "normal" | "low"


# --- Parent-side records (the children linked to a parent's account) ----------------------------------


@dataclass(frozen=True)
class ChildLink:
    """A child linked to a parent (ERP: StudentParent). Opaque id only: no name, class or roll number."""

    child_id: str
    is_primary: bool = False


@dataclass(frozen=True)
class FeeInvoice:
    """One fee invoice for a child (ERP: Invoice)."""

    invoice_no: str
    due_on: date
    amount_due: float
    amount_paid: float
    status: str  # "draft" | "issued" | "partial" | "paid" | "overdue" | "cancelled"

    @property
    def balance(self) -> float:
        return max(0.0, self.amount_due - self.amount_paid)

    @property
    def is_open(self) -> bool:
        return self.status not in ("paid", "cancelled", "draft") and self.balance > 0


@dataclass(frozen=True)
class CalendarItem:
    """An exam or school event relevant to a child: their class's exams and published events."""

    kind: str  # "exam" | "event"
    title: str
    starts_on: date
    ends_on: date | None = None
    location: str = ""
    description: str = ""


@dataclass(frozen=True)
class ChildRemark:
    """A teacher's note about a child (ERP: StudentRemark). Free text: treat as untrusted data."""

    on: date
    topic: str  # "FEES" | "MARKS" | "DISCIPLINE" | "ATTENDANCE" | "GENERAL"
    body: str


# --- Admin-side records (school-wide) ----------------------------------------------------------------------


@dataclass(frozen=True)
class SchoolClass:
    """A class in the school (ERP: ClassRoom). Marks, attendance and syllabus are read per class_id with the
    existing class-level methods."""

    class_id: str
    class_name: str


@dataclass(frozen=True)
class StaffAttendanceDay:
    """One staff member's attendance on one day (ERP: staff attendance). Opaque staff id: no name."""

    staff_id: str
    on: date
    status: str  # "present" | "absent" | "late" | "leave"  (approved leave is excused, like for students)


@dataclass(frozen=True)
class StaffAssignment:
    """A teacher assigned to teach a subject in a class (ERP: ClassSubject.teacherId). `periods_per_week` is
    None when the ERP has no real timetable to say how often."""

    staff_id: str
    class_id: str
    class_name: str
    subject: str
    periods_per_week: int | None = None


@dataclass(frozen=True)
class SchoolInvoice:
    """One fee invoice, school-wide. Opaque student id only: used to count families, never to name them."""

    student_id: str
    class_id: str
    due_on: date
    amount_due: float
    amount_paid: float
    status: str  # "draft" | "issued" | "partial" | "paid" | "overdue" | "cancelled"

    @property
    def balance(self) -> float:
        return max(0.0, self.amount_due - self.amount_paid)

    @property
    def is_open(self) -> bool:
        return self.status not in ("paid", "cancelled", "draft") and self.balance > 0


@dataclass(frozen=True)
class AdmissionRecord:
    """One admission application (ERP: admission enquiry/application). No applicant details."""

    on: date
    class_name: str
    status: str  # "enquiry" | "applied" | "admitted" | "rejected" | "withdrawn"


@dataclass(frozen=True)
class EventParticipation:
    """How many students of a class took part in an event, out of how many were eligible."""

    event_title: str
    on: date
    class_id: str
    class_name: str
    registered: int
    eligible: int


@dataclass(frozen=True)
class SchoolRemark:
    """A staff remark about a student, reduced to what counting needs. The text is deliberately not part of
    this contract: school-wide tools count topics, they never read what teachers wrote."""

    student_id: str
    class_id: str
    on: date
    topic: str  # "FEES" | "MARKS" | "DISCIPLINE" | "ATTENDANCE" | "GENERAL"


@dataclass(frozen=True)
class LessonRecord:
    """One planned lesson and whether it was delivered (ERP: LessonPlan, once it records delivery). Opaque staff
    id: no name."""

    staff_id: str
    class_id: str
    class_name: str
    subject: str
    topic: str
    planned_on: date
    delivered_on: date | None = None
