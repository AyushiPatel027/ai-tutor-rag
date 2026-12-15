from datetime import date
from typing import Protocol

from app.records.models import (
    AdmissionRecord, Assessment, AttendanceDay, CalendarItem, ChildLink, ChildRemark, ClassAssessment,
    ClassAttendanceDay, EventParticipation, FeeInvoice, LessonRecord, SchoolClass, SchoolInvoice, SchoolRemark, StaffAssignment,
    StaffAttendanceDay, SyllabusUnit, TeacherClass, TeacherPeriod, TeacherTask, TimetableSlot,
)


class NoRecordsError(Exception):
    """Nothing is recorded for this student (or the student is not in this school)."""


class RecordsRepository(Protocol):
    """Read-only access to school records.

    Every method takes school_id first and must never return another school's rows. The caller
    passes the student id; for student-portal tools it is always the authenticated user's own
    id from the JWT, never something the request supplied.
    """

    async def get_assessments(
        self, school_id: str, student_id: str, *, since: date | None = None
    ) -> list[Assessment]: ...

    async def get_attendance(
        self, school_id: str, student_id: str, *, since: date | None = None
    ) -> list[AttendanceDay]: ...

    async def get_timetable(self, school_id: str, student_id: str) -> list[TimetableSlot]: ...

    # --- teacher side -------------------------------------------------------------------------
    # The caller passes the teacher's id (the JWT subject). Class-level reads take a class_id that the
    # tool has already checked against get_teacher_classes(); implementations must still filter by
    # school_id and must not return rows for another school.

    async def get_teacher_classes(self, school_id: str, teacher_id: str) -> list[TeacherClass]: ...

    async def get_class_assessments(
        self, school_id: str, class_id: str, *, since: date | None = None
    ) -> list[ClassAssessment]: ...

    async def get_class_attendance(
        self, school_id: str, class_id: str, *, since: date | None = None
    ) -> list[ClassAttendanceDay]: ...

    async def get_syllabus_progress(self, school_id: str, class_id: str) -> list[SyllabusUnit]: ...

    async def get_teacher_timetable(self, school_id: str, teacher_id: str) -> list[TeacherPeriod]: ...

    async def get_teacher_tasks(self, school_id: str, teacher_id: str) -> list[TeacherTask]: ...

    # --- parent side --------------------------------------------------------------------------
    # The caller passes the parent's id (the JWT subject). A child's marks and attendance are read with
    # get_assessments / get_attendance using the child's id, after the tool has checked it against
    # get_children(): a parent may only read the children linked to their own account.

    async def get_children(self, school_id: str, parent_id: str) -> list[ChildLink]: ...

    async def get_child_invoices(self, school_id: str, child_id: str) -> list[FeeInvoice]: ...

    async def get_child_calendar(
        self, school_id: str, child_id: str, *, since: date | None = None
    ) -> list[CalendarItem]: ...

    async def get_child_remarks(
        self, school_id: str, child_id: str, *, since: date | None = None
    ) -> list[ChildRemark]: ...

    # --- admin side ---------------------------------------------------------------------------
    # School-wide reads for the school's administrators. They take no user id: everything is limited by
    # school_id alone, and the endpoint only lets school administrators in. Class marks, attendance and
    # syllabus use the class-level methods above with each class id from get_school_classes().

    async def get_school_classes(self, school_id: str) -> list[SchoolClass]: ...

    async def get_staff_attendance(
        self, school_id: str, *, since: date | None = None
    ) -> list[StaffAttendanceDay]: ...

    async def get_staff_assignments(self, school_id: str) -> list[StaffAssignment]: ...

    async def get_admin_tasks(self, school_id: str, admin_id: str) -> list[TeacherTask]: ...

    async def get_school_invoices(self, school_id: str) -> list[SchoolInvoice]: ...

    async def get_admissions(self, school_id: str, *, since: date | None = None) -> list[AdmissionRecord]: ...

    async def get_event_participation(
        self, school_id: str, *, since: date | None = None
    ) -> list[EventParticipation]: ...

    async def get_school_remarks(self, school_id: str, *, since: date | None = None) -> list[SchoolRemark]: ...

    async def get_lesson_records(self, school_id: str) -> list[LessonRecord]: ...
