from dataclasses import dataclass
from datetime import date, datetime

from app.records.repository import RecordsRepository


@dataclass(frozen=True)
class ComputeContext:
    """What a tool's `compute` step may use. school_id and student_id come from the verified
    JWT (for student tools the student is always the caller), never from the request body."""

    records: RecordsRepository
    school_id: str
    student_id: str
    now: datetime  # timezone-aware, in the school's time zone

    @property
    def user_id(self) -> str:
        """The caller's id from the JWT: the student for student tools, the teacher for teacher tools."""
        return self.student_id

    @property
    def today(self) -> date:
        return self.now.date()
